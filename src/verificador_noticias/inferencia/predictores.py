"""Predictores de producción para la línea base, la Rama A y la Rama B.

Estructura de un artefacto neuronal (autocontenido, copiable entre máquinas):
    <directorio>/pesos.pt            state_dict; se carga con weights_only=True (sin pickle)
    <directorio>/configuracion.json  arquitectura, umbral y normalización de rasgos
    <directorio>/tokenizador/        tokenizer.json y metadatos.json
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import numpy.typing as npt
import torch

from verificador_noticias.modelos.rama_a import ConfiguracionRamaA, ModeloRamaA
from verificador_noticias.modelos.rama_b import ConfiguracionRamaB, ModeloRamaB
from verificador_noticias.procesamiento_texto.estilometria import extraer_matriz_caracteristicas
from verificador_noticias.procesamiento_texto.limpieza import limpiar_texto
from verificador_noticias.procesamiento_texto.tokenizacion import TokenizadorPropio

NOMBRE_PESOS = "pesos.pt"
NOMBRE_CONFIGURACION = "configuracion.json"
NOMBRE_DIRECTORIO_TOKENIZADOR = "tokenizador"
NOMBRE_MODELO_LINEA_BASE = "modelo.joblib"
DESVIACION_MINIMA = 1e-6


class PredictorNoticias(Protocol):
    umbral: float

    def predecir(self, textos: list[str]) -> npt.NDArray[np.float64]: ...


@dataclass(frozen=True)
class NormalizadorRasgos:
    media: npt.NDArray[np.float32]
    desviacion: npt.NDArray[np.float32]

    @classmethod
    def ajustar(cls, matriz: npt.NDArray[np.float32]) -> "NormalizadorRasgos":
        return cls(
            media=matriz.mean(axis=0).astype(np.float32),
            desviacion=np.maximum(matriz.std(axis=0), DESVIACION_MINIMA).astype(np.float32),
        )

    def transformar(self, matriz: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return ((matriz - self.media) / self.desviacion).astype(np.float32)

    def como_diccionario(self) -> dict[str, list[float]]:
        return {"media": self.media.tolist(), "desviacion": self.desviacion.tolist()}

    @classmethod
    def desde_diccionario(cls, datos: dict[str, list[float]]) -> "NormalizadorRasgos":
        return cls(
            media=np.asarray(datos["media"], dtype=np.float32),
            desviacion=np.asarray(datos["desviacion"], dtype=np.float32),
        )


def guardar_artefacto_neuronal(
    directorio: Path,
    modelo: torch.nn.Module,
    tokenizador: TokenizadorPropio,
    configuracion: dict[str, Any],
) -> None:
    directorio.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), directorio / NOMBRE_PESOS)
    tokenizador.guardar(directorio / NOMBRE_DIRECTORIO_TOKENIZADOR)
    (directorio / NOMBRE_CONFIGURACION).write_text(
        json.dumps(configuracion, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _leer_artefacto(
    directorio: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], TokenizadorPropio]:
    configuracion = json.loads((directorio / NOMBRE_CONFIGURACION).read_text(encoding="utf-8"))
    pesos = torch.load(directorio / NOMBRE_PESOS, map_location="cpu", weights_only=True)
    tokenizador = TokenizadorPropio.cargar(directorio / NOMBRE_DIRECTORIO_TOKENIZADOR)
    return configuracion, pesos, tokenizador


class PredictorRamaA:
    def __init__(
        self,
        modelo: ModeloRamaA,
        tokenizador: TokenizadorPropio,
        normalizador: NormalizadorRasgos,
        umbral: float,
    ) -> None:
        self.modelo = modelo.eval()
        self.tokenizador = tokenizador
        self.normalizador = normalizador
        self.umbral = umbral

    @classmethod
    def cargar(cls, directorio: Path) -> "PredictorRamaA":
        configuracion, pesos, tokenizador = _leer_artefacto(directorio)
        modelo = ModeloRamaA(ConfiguracionRamaA(**configuracion["configuracion_modelo"]))
        modelo.load_state_dict(pesos)
        normalizador = NormalizadorRasgos.desde_diccionario(
            configuracion["normalizador_estilometria"]
        )
        return cls(modelo, tokenizador, normalizador, configuracion["umbral"])

    def preparar_tensores(
        self, textos: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        limpios = [limpiar_texto(texto) for texto in textos]
        lote = self.tokenizador.codificar_lote(limpios, self.modelo.configuracion.longitud_maxima)
        rasgos = self.normalizador.transformar(extraer_matriz_caracteristicas(limpios))
        return (
            torch.from_numpy(lote.identificadores),
            torch.from_numpy(lote.mascara_atencion),
            torch.from_numpy(rasgos),
        )

    @torch.no_grad()
    def predecir(self, textos: list[str]) -> npt.NDArray[np.float64]:
        salida = self.modelo(*self.preparar_tensores(textos))
        return torch.sigmoid(salida.logits).double().numpy()


class PredictorRamaB:
    def __init__(
        self,
        modelo: ModeloRamaB,
        tokenizador: TokenizadorPropio,
        longitud_entrada: int,
        umbral: float,
    ) -> None:
        self.modelo = modelo.eval()
        self.tokenizador = tokenizador
        self.longitud_entrada = longitud_entrada
        self.umbral = umbral

    @classmethod
    def cargar(cls, directorio: Path) -> "PredictorRamaB":
        configuracion, pesos, tokenizador = _leer_artefacto(directorio)
        modelo = ModeloRamaB(ConfiguracionRamaB(**configuracion["configuracion_modelo"]))
        modelo.load_state_dict(pesos)
        return cls(modelo, tokenizador, configuracion["longitud_entrada"], configuracion["umbral"])

    @torch.no_grad()
    def predecir(self, textos: list[str]) -> npt.NDArray[np.float64]:
        # Política "titular e inicio": el texto ya empieza por el titular y se trunca.
        lote = self.tokenizador.codificar_lote(
            [limpiar_texto(texto) for texto in textos], self.longitud_entrada
        )
        logits = self.modelo(
            torch.from_numpy(lote.identificadores), torch.from_numpy(lote.mascara_atencion)
        )
        return torch.sigmoid(logits).double().numpy()


class PredictorLineaBase:
    def __init__(self, pipeline: Any, umbral: float) -> None:
        self.pipeline = pipeline
        self.umbral = umbral

    @classmethod
    def cargar(cls, directorio: Path) -> "PredictorLineaBase":
        """Artefacto propio; joblib deserializa código, nunca cargar archivos ajenos."""
        configuracion = json.loads((directorio / NOMBRE_CONFIGURACION).read_text(encoding="utf-8"))
        return cls(joblib.load(directorio / NOMBRE_MODELO_LINEA_BASE), configuracion["umbral"])

    def guardar(self, directorio: Path, configuracion: dict[str, Any]) -> None:
        directorio.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, directorio / NOMBRE_MODELO_LINEA_BASE)
        (directorio / NOMBRE_CONFIGURACION).write_text(
            json.dumps({**configuracion, "umbral": self.umbral}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    def predecir(self, textos: list[str]) -> npt.NDArray[np.float64]:
        limpios = [limpiar_texto(texto) for texto in textos]
        return np.asarray(self.pipeline.predict_proba(limpios)[:, 1], dtype=np.float64)
