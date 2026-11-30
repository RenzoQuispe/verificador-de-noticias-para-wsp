"""Entrenamiento de la Rama B: preentrenamiento bilingüe propio y ajuste del clasificador.

Etapa 1 (sin etiquetas de veracidad), por cada paso:
    - TLM: se concatenan [CLS] inglés [SEP] español [SEP] y se enmascara el 15 % de las fichas;
      para predecirlas el modelo puede apoyarse en la traducción, lo que alinea ambos idiomas.
    - Contrastiva (InfoNCE simétrica): la representación promedio de cada oración debe estar más
      cerca de su traducción que de las demás oraciones del lote.
    - MLM monolingüe sobre LIAR para adaptar el codificador al dominio de declaraciones políticas.
Etapa 2: clasificador lineal sobre la representación promedio, ajustado con LIAR (cero disparo)
o con el train en español (adaptación supervisada), manteniendo la contrastiva como regularizador.
"""

import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as funcional
from torch import nn
from torch.utils.data import TensorDataset

from verificador_noticias.dominio.puertos.registro_experimentos import RegistroExperimentos
from verificador_noticias.entrenamiento.bucle_clasificacion import (
    ConfiguracionEntrenamiento,
    ResultadoEntrenamiento,
    crear_planificador_lineal,
    entrenar_clasificador_binario,
    predecir_probabilidades,
)
from verificador_noticias.entrenamiento.evaluacion.metricas import elegir_umbral_por_f1
from verificador_noticias.entrenamiento.reproducibilidad import crear_generador
from verificador_noticias.inferencia.predictores import PredictorRamaB
from verificador_noticias.modelos.rama_b import (
    CabezaModeloLenguaje,
    CodificadorTransformerCompacto,
    ConfiguracionRamaB,
    ModeloRamaB,
)
from verificador_noticias.procesamiento_texto.tokenizacion import (
    FICHA_CLASIFICACION,
    FICHA_MASCARA,
    FICHA_SEPARACION,
    FICHAS_ESPECIALES,
    TokenizadorPropio,
)

registrador = logging.getLogger(__name__)

ETIQUETA_IGNORADA = -100


@dataclass(frozen=True)
class ConfiguracionPreentrenamiento:
    pasos: int = 3_000
    tamano_lote_pares: int = 32
    tamano_lote_monolingue: int = 32
    longitud_maxima_segmento: int = 48
    tasa_aprendizaje: float = 5e-4
    decaimiento_pesos: float = 1e-2
    fraccion_calentamiento: float = 0.06
    temperatura_contrastiva: float = 0.05
    probabilidad_enmascarado: float = 0.15
    peso_tlm: float = 1.0
    peso_contrastiva: float = 1.0
    peso_mlm: float = 0.5
    pares_reservados_evaluacion: int = 1_000
    pasos_entre_evaluaciones: int = 250

    def como_diccionario(self) -> dict[str, Any]:
        return asdict(self)


def rellenar(secuencias: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    longitud = max(1, max((len(secuencia) for secuencia in secuencias), default=1))
    identificadores = torch.zeros((len(secuencias), longitud), dtype=torch.long)
    mascara = torch.zeros((len(secuencias), longitud), dtype=torch.long)
    for fila, secuencia in enumerate(secuencias):
        identificadores[fila, : len(secuencia)] = torch.tensor(secuencia, dtype=torch.long)
        mascara[fila, : len(secuencia)] = 1
    return identificadores, mascara


def enmascarar_fichas(
    identificadores: torch.Tensor,
    mascara: torch.Tensor,
    identificadores_especiales: torch.Tensor,
    identificador_mascara: int,
    tamano_vocabulario: int,
    probabilidad: float,
    generador: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Esquema BERT: de las fichas elegidas, 80 % [MASK], 10 % aleatoria y 10 % sin cambio."""
    elegibles = (mascara == 1) & ~torch.isin(identificadores, identificadores_especiales)
    elegidas = (torch.rand(identificadores.shape, generator=generador) < probabilidad) & elegibles
    etiquetas = torch.where(
        elegidas, identificadores, torch.full_like(identificadores, ETIQUETA_IGNORADA)
    )
    sorteo = torch.rand(identificadores.shape, generator=generador)
    enmascarados = identificadores.clone()
    enmascarados[elegidas & (sorteo < 0.8)] = identificador_mascara
    reemplazo_aleatorio = elegidas & (sorteo >= 0.8) & (sorteo < 0.9)
    enmascarados[reemplazo_aleatorio] = torch.randint(
        len(FICHAS_ESPECIALES),
        tamano_vocabulario,
        (int(reemplazo_aleatorio.sum()),),
        generator=generador,
    )
    return enmascarados, etiquetas


def perdida_contrastiva(
    representacion_a: torch.Tensor, representacion_b: torch.Tensor, temperatura: float
) -> torch.Tensor:
    """InfoNCE simétrica con los demás elementos del lote como negativos."""
    normalizada_a = funcional.normalize(representacion_a, dim=-1)
    normalizada_b = funcional.normalize(representacion_b, dim=-1)
    similitudes = normalizada_a @ normalizada_b.T / temperatura
    objetivos = torch.arange(similitudes.size(0), device=similitudes.device)
    return (
        funcional.cross_entropy(similitudes, objetivos)
        + funcional.cross_entropy(similitudes.T, objetivos)
    ) / 2


class FuenteLotesParalelos:
    """Muestreo reproducible de lotes de pares; recorre el corpus barajado época tras época."""

    def __init__(
        self,
        fichas_ingles: list[list[int]],
        fichas_espanol: list[list[int]],
        identificador_clasificacion: int,
        identificador_separacion: int,
        tamano_lote: int,
        semilla: int,
    ) -> None:
        self.fichas_ingles = fichas_ingles
        self.fichas_espanol = fichas_espanol
        self.identificador_clasificacion = identificador_clasificacion
        self.identificador_separacion = identificador_separacion
        self.tamano_lote = tamano_lote
        self.generador_numpy = np.random.default_rng(semilla)
        self._orden: list[int] = []

    def _siguientes_indices(self) -> list[int]:
        if len(self._orden) < self.tamano_lote:
            self._orden.extend(self.generador_numpy.permutation(len(self.fichas_ingles)).tolist())
        indices, self._orden = self._orden[: self.tamano_lote], self._orden[self.tamano_lote :]
        return indices

    def siguiente(self) -> dict[str, torch.Tensor]:
        indices = self._siguientes_indices()
        ingles = [[self.identificador_clasificacion, *self.fichas_ingles[i]] for i in indices]
        espanol = [[self.identificador_clasificacion, *self.fichas_espanol[i]] for i in indices]
        concatenadas = [
            [
                self.identificador_clasificacion,
                *self.fichas_ingles[i],
                self.identificador_separacion,
                *self.fichas_espanol[i],
                self.identificador_separacion,
            ]
            for i in indices
        ]
        identificadores_ingles, mascara_ingles = rellenar(ingles)
        identificadores_espanol, mascara_espanol = rellenar(espanol)
        identificadores_tlm, mascara_tlm = rellenar(concatenadas)
        return {
            "identificadores_ingles": identificadores_ingles,
            "mascara_ingles": mascara_ingles,
            "identificadores_espanol": identificadores_espanol,
            "mascara_espanol": mascara_espanol,
            "identificadores_tlm": identificadores_tlm,
            "mascara_tlm": mascara_tlm,
        }


@torch.no_grad()
def evaluar_recuperacion(
    codificador: CodificadorTransformerCompacto,
    fichas_ingles: list[list[int]],
    fichas_espanol: list[list[int]],
    identificador_clasificacion: int,
    tamano_lote: int = 256,
) -> dict[str, float]:
    """Exactitud top-1 de recuperar la traducción correcta entre pares reservados."""
    codificador.eval()

    def representar(fichas: list[list[int]]) -> torch.Tensor:
        partes = []
        for inicio in range(0, len(fichas), tamano_lote):
            identificadores, mascara = rellenar(
                [[identificador_clasificacion, *f] for f in fichas[inicio : inicio + tamano_lote]]
            )
            partes.append(
                funcional.normalize(codificador.representar(identificadores, mascara), dim=-1)
            )
        return torch.cat(partes)

    similitudes = representar(fichas_ingles) @ representar(fichas_espanol).T
    objetivos = torch.arange(similitudes.size(0))
    codificador.train()
    return {
        "recuperacion_ingles_a_espanol": float(
            (similitudes.argmax(dim=1) == objetivos).float().mean()
        ),
        "recuperacion_espanol_a_ingles": float(
            (similitudes.argmax(dim=0) == objetivos).float().mean()
        ),
    }


@dataclass
class ResultadoPreentrenamiento:
    codificador: CodificadorTransformerCompacto
    historial: list[dict[str, float]]
    metricas_recuperacion: dict[str, float]
    segundos_por_paso: float


def preentrenar_codificador_bilingue(
    tokenizador: TokenizadorPropio,
    pares: pd.DataFrame,
    textos_monolingues_ingles: list[str],
    configuracion_modelo: ConfiguracionRamaB,
    configuracion: ConfiguracionPreentrenamiento,
    semilla: int,
    registro: RegistroExperimentos,
) -> ResultadoPreentrenamiento:
    torch.manual_seed(semilla)
    pares_barajados = pares.sample(frac=1.0, random_state=semilla).reset_index(drop=True)
    reservados = pares_barajados.iloc[: configuracion.pares_reservados_evaluacion]
    entrenamiento = pares_barajados.iloc[configuracion.pares_reservados_evaluacion :]
    longitud = configuracion.longitud_maxima_segmento
    identificador_clasificacion = tokenizador.identificador_de(FICHA_CLASIFICACION)
    identificador_separacion = tokenizador.identificador_de(FICHA_SEPARACION)
    identificador_mascara = tokenizador.identificador_de(FICHA_MASCARA)
    identificadores_especiales = torch.tensor(
        [tokenizador.identificador_de(f) for f in FICHAS_ESPECIALES]
    )

    fuente = FuenteLotesParalelos(
        tokenizador.codificar_fichas(entrenamiento["texto_en"].tolist(), longitud),
        tokenizador.codificar_fichas(entrenamiento["texto_es"].tolist(), longitud),
        identificador_clasificacion,
        identificador_separacion,
        configuracion.tamano_lote_pares,
        semilla,
    )
    reservados_ingles = tokenizador.codificar_fichas(reservados["texto_en"].tolist(), longitud)
    reservados_espanol = tokenizador.codificar_fichas(reservados["texto_es"].tolist(), longitud)
    fichas_monolingues = [
        [identificador_clasificacion, *fichas]
        for fichas in tokenizador.codificar_fichas(textos_monolingues_ingles, longitud)
    ]
    generador_numpy = np.random.default_rng(semilla + 1)
    generador_torch = crear_generador(semilla + 2)

    codificador = CodificadorTransformerCompacto(configuracion_modelo)
    cabeza = CabezaModeloLenguaje(codificador)
    parametros = list(nn.ModuleList([codificador, cabeza]).parameters())
    optimizador = torch.optim.AdamW(
        parametros, lr=configuracion.tasa_aprendizaje, weight_decay=configuracion.decaimiento_pesos
    )
    planificador = crear_planificador_lineal(
        optimizador, configuracion.pasos, configuracion.fraccion_calentamiento
    )
    registro.registrar_parametros(
        {
            **{f"preentrenamiento_{k}": v for k, v in configuracion.como_diccionario().items()},
            **{f"modelo_{k}": v for k, v in configuracion_modelo.como_diccionario().items()},
            "parametros_codificador": sum(p.numel() for p in codificador.parameters()),
            "pares_entrenamiento": len(entrenamiento),
        }
    )

    def perdida_enmascarada(identificadores: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
        enmascarados, etiquetas = enmascarar_fichas(
            identificadores,
            mascara,
            identificadores_especiales,
            identificador_mascara,
            configuracion_modelo.tamano_vocabulario,
            configuracion.probabilidad_enmascarado,
            generador_torch,
        )
        estados: torch.Tensor = codificador(enmascarados, mascara)
        # La proyección al vocabulario (16k clases) solo se calcula en las posiciones enmascaradas:
        # hacerlo en todas multiplica el costo del paso sin aportar señal de entrenamiento.
        posiciones = etiquetas != ETIQUETA_IGNORADA
        if not posiciones.any():
            return estados.sum() * 0.0
        perdida_lenguaje: torch.Tensor = funcional.cross_entropy(
            cabeza(estados[posiciones]), etiquetas[posiciones]
        )
        return perdida_lenguaje

    historial: list[dict[str, float]] = []
    acumulado = {"tlm": 0.0, "contrastiva": 0.0, "mlm": 0.0}
    inicio = time.perf_counter()
    codificador.train()
    for paso in range(1, configuracion.pasos + 1):
        lote = fuente.siguiente()
        perdida_tlm = perdida_enmascarada(lote["identificadores_tlm"], lote["mascara_tlm"])
        perdida_alineacion = perdida_contrastiva(
            codificador.representar(lote["identificadores_ingles"], lote["mascara_ingles"]),
            codificador.representar(lote["identificadores_espanol"], lote["mascara_espanol"]),
            configuracion.temperatura_contrastiva,
        )
        indices_monolingues = generador_numpy.integers(
            0, len(fichas_monolingues), configuracion.tamano_lote_monolingue
        )
        perdida_mlm = perdida_enmascarada(
            *rellenar([fichas_monolingues[i] for i in indices_monolingues])
        )
        perdida: torch.Tensor = (
            configuracion.peso_tlm * perdida_tlm
            + configuracion.peso_contrastiva * perdida_alineacion
            + configuracion.peso_mlm * perdida_mlm
        )
        optimizador.zero_grad(set_to_none=True)
        perdida.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(parametros, 1.0)
        optimizador.step()
        planificador.step()
        acumulado["tlm"] += float(perdida_tlm.detach())
        acumulado["contrastiva"] += float(perdida_alineacion.detach())
        acumulado["mlm"] += float(perdida_mlm.detach())

        if paso % configuracion.pasos_entre_evaluaciones == 0 or paso == configuracion.pasos:
            pasos_ventana = paso - (historial[-1]["paso"] if historial else 0)
            registro_paso = {f"perdida_{k}": v / pasos_ventana for k, v in acumulado.items()}
            registro_paso.update(
                evaluar_recuperacion(
                    codificador, reservados_ingles, reservados_espanol, identificador_clasificacion
                )
            )
            registro.registrar_metricas(registro_paso, paso=paso)
            historial.append({"paso": float(paso), **registro_paso})
            acumulado = dict.fromkeys(acumulado, 0.0)
            registrador.info(
                "Paso %d/%d: TLM %.3f, contrastiva %.3f, MLM %.3f, recuperación %.3f (%.1f s)",
                paso,
                configuracion.pasos,
                registro_paso["perdida_tlm"],
                registro_paso["perdida_contrastiva"],
                registro_paso["perdida_mlm"],
                registro_paso["recuperacion_ingles_a_espanol"],
                time.perf_counter() - inicio,
            )
    segundos_por_paso = (time.perf_counter() - inicio) / configuracion.pasos
    metricas_recuperacion = evaluar_recuperacion(
        codificador, reservados_ingles, reservados_espanol, identificador_clasificacion
    )
    codificador.eval()
    return ResultadoPreentrenamiento(
        codificador, historial, metricas_recuperacion, segundos_por_paso
    )


def construir_tensores_rama_b(
    textos: list[str], etiquetas: np.ndarray, tokenizador: TokenizadorPropio, longitud: int
) -> TensorDataset:
    lote = tokenizador.codificar_lote(textos, longitud)
    return TensorDataset(
        torch.from_numpy(lote.identificadores),
        torch.from_numpy(lote.mascara_atencion),
        torch.tensor(etiquetas, dtype=torch.float32),
    )


def calcular_logits_rama_b(modelo: nn.Module, entradas: tuple[torch.Tensor, ...]) -> torch.Tensor:
    identificadores, mascara = entradas
    logits: torch.Tensor = modelo(identificadores, mascara)
    return logits


CONFIGURACION_AJUSTE_RAMA_B = ConfiguracionEntrenamiento(
    epocas_maximas=10,
    tamano_lote=32,
    tasa_aprendizaje=2e-4,
    decaimiento_pesos=1e-2,
    paciencia=3,
    peso_perdida_auxiliar=0.2,
)
TASA_APRENDIZAJE_CLASIFICADOR = 1e-3


@dataclass
class ResultadoAjusteRamaB:
    predictor: PredictorRamaB
    entrenamiento: ResultadoEntrenamiento


def ajustar_clasificador_rama_b(
    estado_codificador: dict[str, torch.Tensor],
    configuracion_modelo: ConfiguracionRamaB,
    tokenizador: TokenizadorPropio,
    entrenamiento: pd.DataFrame,
    validacion: pd.DataFrame,
    longitud_entrenamiento: int,
    longitud_inferencia: int,
    pares: pd.DataFrame,
    semilla: int,
    registro: RegistroExperimentos,
    configuracion: ConfiguracionEntrenamiento = CONFIGURACION_AJUSTE_RAMA_B,
) -> ResultadoAjusteRamaB:
    """El umbral se fija con `validacion`, que debe estar en el idioma de entrenamiento."""
    torch.manual_seed(semilla)
    modelo = ModeloRamaB(configuracion_modelo)
    modelo.codificador.load_state_dict(estado_codificador)
    datos_entrenamiento = construir_tensores_rama_b(
        entrenamiento["texto"].tolist(),
        entrenamiento["etiqueta"].to_numpy(),
        tokenizador,
        longitud_entrenamiento,
    )
    datos_validacion = construir_tensores_rama_b(
        validacion["texto"].tolist(),
        validacion["etiqueta"].to_numpy(),
        tokenizador,
        longitud_entrenamiento,
    )
    identificador_clasificacion = tokenizador.identificador_de(FICHA_CLASIFICACION)
    fuente = FuenteLotesParalelos(
        tokenizador.codificar_fichas(pares["texto_en"].tolist(), 64),
        tokenizador.codificar_fichas(pares["texto_es"].tolist(), 64),
        identificador_clasificacion,
        tokenizador.identificador_de(FICHA_SEPARACION),
        32,
        semilla,
    )

    def perdida_alineacion() -> torch.Tensor:
        lote = fuente.siguiente()
        return perdida_contrastiva(
            modelo.codificador.representar(lote["identificadores_ingles"], lote["mascara_ingles"]),
            modelo.codificador.representar(
                lote["identificadores_espanol"], lote["mascara_espanol"]
            ),
            ConfiguracionPreentrenamiento.temperatura_contrastiva,
        )

    grupos_parametros = [
        {"params": modelo.codificador.parameters(), "lr": configuracion.tasa_aprendizaje},
        {"params": modelo.clasificador.parameters(), "lr": TASA_APRENDIZAJE_CLASIFICADOR},
    ]
    registro.registrar_parametros(
        {f"ajuste_{k}": v for k, v in configuracion.como_diccionario().items()}
        | {
            "longitud_entrenamiento": longitud_entrenamiento,
            "longitud_inferencia": longitud_inferencia,
        }
    )
    resultado = entrenar_clasificador_binario(
        modelo,
        datos_entrenamiento,
        datos_validacion,
        calcular_logits_rama_b,
        configuracion,
        semilla,
        registro,
        grupos_parametros=grupos_parametros,
        perdida_auxiliar=perdida_alineacion,
    )
    probabilidades_validacion = predecir_probabilidades(
        modelo, datos_validacion, calcular_logits_rama_b
    )
    umbral = elegir_umbral_por_f1(validacion["etiqueta"].to_numpy(), probabilidades_validacion)
    registrador.info(
        "Rama B: mejor época %d, umbral de validación %.2f", resultado.mejor_epoca, umbral
    )
    return ResultadoAjusteRamaB(
        PredictorRamaB(modelo, tokenizador, longitud_inferencia, umbral), resultado
    )


def extraer_solo_titular(datos: pd.DataFrame) -> list[str]:
    """Variante de entrada: titular, o la primera oración del cuerpo si no hay titular."""
    return [
        titular if titular else cuerpo.split(". ")[0]
        for titular, cuerpo in zip(datos["titular"], datos["cuerpo"], strict=True)
    ]


def estimar_minutos(segundos_por_paso: float, pasos: int) -> float:
    return math.ceil(segundos_por_paso * pasos / 6) / 10
