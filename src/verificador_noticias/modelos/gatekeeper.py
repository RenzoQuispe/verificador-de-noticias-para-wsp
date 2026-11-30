"""Arquitectura del Gatekeeper: clasificador lineal sobre n-gramas de caracteres y palabras.

Se elige un modelo lineal (y no una red) porque decide en microsegundos, se entrena desde cero en
segundos con pocos datos, tolera faltas ortográficas gracias a los n-gramas de caracteres y es
interpretable: los pesos indican qué fragmentos empujan hacia "verificable".
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from verificador_noticias.procesamiento_texto.limpieza import limpiar_texto

NOMBRE_PASO_CARACTERISTICAS = "caracteristicas"
NOMBRE_PASO_CLASIFICADOR = "clasificador"


def preprocesar_mensaje(texto: str) -> str:
    return limpiar_texto(texto, convertir_a_minusculas=True)


def construir_pipeline_gatekeeper(semilla: int, regularizacion_inversa: float = 1.0) -> Pipeline:
    caracteristicas = FeatureUnion(
        [
            (
                "ngramas_caracteres",
                TfidfVectorizer(
                    preprocessor=preprocesar_mensaje,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=150_000,
                ),
            ),
            (
                "ngramas_palabras",
                TfidfVectorizer(
                    preprocessor=preprocesar_mensaje,
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    token_pattern=r"(?u)<\w+>|\b\w+\b",
                ),
            ),
        ]
    )
    clasificador = LogisticRegression(
        # El balance entre clases y orígenes se controla con pesos por muestra al entrenar.
        C=regularizacion_inversa,
        max_iter=2_000,
        random_state=semilla,
    )
    return Pipeline(
        [(NOMBRE_PASO_CARACTERISTICAS, caracteristicas), (NOMBRE_PASO_CLASIFICADOR, clasificador)]
    )
