"""Representación vectorial del caché de cadenas repetidas.

Vector de n-gramas de caracteres (3 a 5) por *hashing*: no tiene vocabulario ni pesos entrenados,
de modo que no se invalida al reentrenar las ramas y reconoce expresiones nuevas. Decisiones
tomadas con un experimento sobre 1 400 noticias con perturbaciones típicas de WhatsApp
(recortes, "Reenviado", emojis, minúsculas sin tildes, palabras borradas):

- 1024 dimensiones: dentro del límite de 2000 del índice HNSW de pgvector; el vecino más
  cercano fue siempre el texto original (top-1 = 100 %).
- Umbral de candidato 0.85 (coseno): recupera el 99,3 % de las versiones perturbadas.
- Segunda etapa obligatoria (contención de secuencias de 3 palabras >= 0.5): descarta textos
  de tema parecido; las coincidencias restantes del experimento eran duplicados reales del corpus.
"""

import numpy as np
import numpy.typing as npt
from sklearn.feature_extraction.text import HashingVectorizer

from verificador_noticias.procesamiento_texto.similitud import normalizar_para_comparar

VERSION_REPRESENTACION = "hash_caracteres_3_5_1024_v1"
DIMENSION_VECTOR = 1024
UMBRAL_SIMILITUD_CANDIDATO = 0.85
UMBRAL_CONTENCION_CONFIRMACION = 0.5
LONGITUD_MAXIMA_CARACTERES = 4_000

_VECTORIZADOR = HashingVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    n_features=DIMENSION_VECTOR,
    alternate_sign=False,
    norm="l2",
    preprocessor=normalizar_para_comparar,
)


def vectorizar_para_cache(texto: str) -> npt.NDArray[np.float32]:
    matriz = _VECTORIZADOR.transform([texto[:LONGITUD_MAXIMA_CARACTERES]])
    return np.asarray(matriz.toarray()[0], dtype=np.float32)
