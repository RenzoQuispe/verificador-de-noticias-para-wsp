"""Adaptadores de los predictores al puerto `ClasificadorTexto` y explicaciones por términos.

Explicaciones:
    - Línea base TF-IDF: contribución exacta de cada término al logit (coeficiente × peso
      TF-IDF). Es fiel al modelo: la suma de contribuciones más el sesgo es la decisión.
    - Rama A: pesos de atención agregados por palabra. Indican dónde "miró" la red, lo que no
      equivale necesariamente a causalidad (Jain y Wallace, 2019); se presentan como apoyo.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from verificador_noticias.dominio.entidades.verificacion import TerminoInfluyente
from verificador_noticias.inferencia.gatekeeper import ClasificadorGatekeeper
from verificador_noticias.inferencia.predictores import (
    PredictorLineaBase,
    PredictorNoticias,
    PredictorRamaA,
)
from verificador_noticias.procesamiento_texto.extraccion_entidades import cargar_listas_entidades
from verificador_noticias.procesamiento_texto.limpieza import (
    MARCADORES,
    limpiar_texto,
    quitar_tildes,
)
from verificador_noticias.procesamiento_texto.tokenizacion import FICHAS_ESPECIALES

PREFIJO_INICIO_PALABRA = "▁"
NOMBRE_ARCHIVO_VALIDACION = "validacion.parquet"


def _tiene_contenido(termino: str) -> bool:
    """Descarta términos sin contenido: solo palabras vacías o marcadores ("el <numero>")."""
    palabras_vacias = cargar_listas_entidades().palabras_vacias
    return any(
        palabra not in MARCADORES
        and quitar_tildes(palabra) not in palabras_vacias
        and len(palabra) > 2
        for palabra in termino.split()
    )


class AdaptadorClasificador:
    def __init__(self, nombre: str, predictor: PredictorNoticias) -> None:
        self.nombre = nombre
        self.predictor = predictor
        self.umbral = predictor.umbral

    def predecir(self, textos: list[str]) -> list[float]:
        return [float(valor) for valor in self.predictor.predecir(textos)]


class ExplicadorLineaBase:
    nombre_modelo = "linea_base_tfidf"

    def __init__(self, predictor: PredictorLineaBase) -> None:
        self.vectorizador = predictor.pipeline.named_steps["tfidf"]
        self.coeficientes = predictor.pipeline.named_steps["clasificador"].coef_[0]
        self.vocabulario_inverso = self.vectorizador.get_feature_names_out()

    def explicar(self, texto: str, cantidad: int) -> list[TerminoInfluyente]:
        fila = self.vectorizador.transform([limpiar_texto(texto)])
        indices, valores = fila.indices, fila.data
        contribuciones = valores * self.coeficientes[indices]
        orden = np.argsort(-np.abs(contribuciones))
        terminos = []
        for posicion in orden:
            termino = str(self.vocabulario_inverso[indices[posicion]])
            if not _tiene_contenido(termino):
                continue
            contribucion = float(contribuciones[posicion])
            terminos.append(
                TerminoInfluyente(
                    termino=termino,
                    peso=abs(contribucion),
                    direccion="falsa" if contribucion > 0 else "verdadera",
                    modelo=self.nombre_modelo,
                )
            )
            if len(terminos) == cantidad:
                break
        return terminos


class ExplicadorRamaA:
    nombre_modelo = "rama_a_bigru"

    def __init__(self, predictor: PredictorRamaA) -> None:
        self.predictor = predictor

    @torch.no_grad()
    def explicar(self, texto: str, cantidad: int) -> list[TerminoInfluyente]:
        limpio = limpiar_texto(texto)
        fichas = self.predictor.tokenizador.segmentar(limpio)
        salida = self.predictor.modelo(*self.predictor.preparar_tensores([texto]))
        # La posición 0 es [CLS]; las fichas reales empiezan en la posición 1.
        pesos = salida.pesos_atencion[0, 1 : len(fichas) + 1].tolist()
        acumulado: dict[str, float] = {}
        palabra_actual, peso_actual = "", 0.0
        for ficha, peso in zip(fichas, pesos, strict=False):
            if ficha.startswith(PREFIJO_INICIO_PALABRA) or ficha in FICHAS_ESPECIALES:
                if palabra_actual:
                    acumulado[palabra_actual] = acumulado.get(palabra_actual, 0.0) + peso_actual
                palabra_actual, peso_actual = ficha.lstrip(PREFIJO_INICIO_PALABRA), peso
            else:
                palabra_actual, peso_actual = palabra_actual + ficha, peso_actual + peso
        if palabra_actual:
            acumulado[palabra_actual] = acumulado.get(palabra_actual, 0.0) + peso_actual
        candidatos = [
            (palabra, peso)
            for palabra, peso in acumulado.items()
            if palabra not in FICHAS_ESPECIALES and palabra.isalpha() and _tiene_contenido(palabra)
        ]
        candidatos.sort(key=lambda par: par[1], reverse=True)
        return [
            TerminoInfluyente(
                termino=palabra, peso=peso, direccion="atencion", modelo=self.nombre_modelo
            )
            for palabra, peso in candidatos[:cantidad]
        ]


def calcular_auc_validacion(directorio_predicciones: Path, nombre_modelo: str) -> float | None:
    """ROC-AUC del modelo en la validación española (nunca en prueba) para ponderar la fusión."""
    ruta = directorio_predicciones / nombre_modelo / NOMBRE_ARCHIVO_VALIDACION
    if not ruta.exists():
        return None
    tabla = pd.read_parquet(ruta)
    if tabla["etiqueta"].nunique() < 2:
        return None
    return float(roc_auc_score(tabla["etiqueta"], tabla["probabilidad_falsa"]))


class AdaptadorGatekeeper:
    """Expone el Gatekeeper con el puerto `ClasificadorIntencion` del dominio."""

    def __init__(self, clasificador: ClasificadorGatekeeper) -> None:
        self.clasificador = clasificador

    def clasificar_decision(self, texto: str) -> str:
        return self.clasificador.clasificar(texto).decision.value
