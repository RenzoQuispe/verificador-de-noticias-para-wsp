"""Latencia de inferencia por mensaje individual, como ocurre en el bot (lote de tamaño 1)."""

import time
from collections.abc import Callable, Sequence

import numpy as np

CANTIDAD_CALENTAMIENTO = 5


def medir_latencia(
    funcion_prediccion: Callable[[list[str]], object], textos: Sequence[str], cantidad: int = 100
) -> dict[str, float]:
    muestras = list(textos[:cantidad])
    for texto in muestras[:CANTIDAD_CALENTAMIENTO]:
        funcion_prediccion([texto])
    duraciones_ms = []
    for texto in muestras:
        inicio = time.perf_counter()
        funcion_prediccion([texto])
        duraciones_ms.append((time.perf_counter() - inicio) * 1000.0)
    return {
        "p50_ms": float(np.percentile(duraciones_ms, 50)),
        "p95_ms": float(np.percentile(duraciones_ms, 95)),
        "media_ms": float(np.mean(duraciones_ms)),
        "cantidad_mediciones": float(len(duraciones_ms)),
    }
