"""Línea base clásica del informe (TF-IDF + regresión logística) y dos modelos de control.

Los controles no buscan buen rendimiento, sino medir atajos: si un modelo que solo ve la
longitud del texto, o solo sus rasgos estilométricos, acierta mucho, el corpus contiene señales
superficiales que también podrían explicar parte del éxito de los modelos complejos.
"""

import numpy as np
import numpy.typing as npt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from verificador_noticias.procesamiento_texto.estilometria import extraer_matriz_caracteristicas


def extraer_rasgos_longitud(textos: list[str]) -> npt.NDArray[np.float64]:
    return np.asarray(
        [[np.log1p(len(texto.split())), np.log1p(len(texto))] for texto in textos], dtype=np.float64
    )


def extraer_rasgos_estilometricos(textos: list[str]) -> npt.NDArray[np.float32]:
    return extraer_matriz_caracteristicas(list(textos))


def _clasificador(regularizacion_inversa: float, semilla: int) -> LogisticRegression:
    return LogisticRegression(C=regularizacion_inversa, max_iter=5_000, random_state=semilla)


def construir_pipeline_tfidf(regularizacion_inversa: float, semilla: int) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    lowercase=True,
                    token_pattern=r"(?u)<\w+>|\b\w+\b",
                ),
            ),
            ("clasificador", _clasificador(regularizacion_inversa, semilla)),
        ]
    )


def construir_pipeline_control_longitud(regularizacion_inversa: float, semilla: int) -> Pipeline:
    return Pipeline(
        [
            ("longitud", FunctionTransformer(extraer_rasgos_longitud)),
            ("escala", StandardScaler()),
            ("clasificador", _clasificador(regularizacion_inversa, semilla)),
        ]
    )


def construir_pipeline_solo_estilometria(regularizacion_inversa: float, semilla: int) -> Pipeline:
    return Pipeline(
        [
            ("estilometria", FunctionTransformer(extraer_rasgos_estilometricos)),
            ("escala", StandardScaler()),
            ("clasificador", _clasificador(regularizacion_inversa, semilla)),
        ]
    )
