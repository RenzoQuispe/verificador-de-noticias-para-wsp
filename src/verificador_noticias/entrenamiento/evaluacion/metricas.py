"""Métricas comparativas comunes a todos los modelos.

Todas las funciones reciben la probabilidad de la clase "falsa" (etiqueta 1), de modo que los
modelos se comparan siempre a partir de sus archivos de predicciones y con el mismo código.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

NUMERO_INTERVALOS_ECE = 10
REPETICIONES_BOOTSTRAP = 1_000
ArregloNumerico = npt.NDArray[np.float64]


def calcular_ece(
    etiquetas: npt.ArrayLike,
    probabilidades_falsa: npt.ArrayLike,
    numero_intervalos: int = NUMERO_INTERVALOS_ECE,
) -> float:
    """Error de calibración esperado sobre la clase predicha (top-label ECE).

    ECE = Σ_m (|B_m| / N) · |exactitud(B_m) − confianza(B_m)|, con intervalos de igual ancho
    sobre la confianza max(p, 1 − p) en [0.5, 1].
    """
    etiquetas_arreglo = np.asarray(etiquetas, dtype=np.int64)
    probabilidades = np.asarray(probabilidades_falsa, dtype=np.float64)
    if etiquetas_arreglo.size == 0:
        return 0.0
    predicciones = (probabilidades >= 0.5).astype(np.int64)
    confianzas = np.maximum(probabilidades, 1.0 - probabilidades)
    aciertos = (predicciones == etiquetas_arreglo).astype(np.float64)
    limites = np.linspace(0.5, 1.0, numero_intervalos + 1)
    # El último intervalo es cerrado para incluir confianza 1.0.
    indices = np.clip(np.digitize(confianzas, limites[1:-1], right=True), 0, numero_intervalos - 1)
    ece = 0.0
    for intervalo in range(numero_intervalos):
        en_intervalo = indices == intervalo
        if en_intervalo.any():
            peso = en_intervalo.mean()
            ece += peso * abs(aciertos[en_intervalo].mean() - confianzas[en_intervalo].mean())
    return float(ece)


def calcular_curva_confiabilidad(
    etiquetas: npt.ArrayLike,
    probabilidades_falsa: npt.ArrayLike,
    numero_intervalos: int = NUMERO_INTERVALOS_ECE,
) -> list[dict[str, float]]:
    """Puntos del diagrama de confiabilidad (confianza media frente a exactitud por intervalo)."""
    etiquetas_arreglo = np.asarray(etiquetas, dtype=np.int64)
    probabilidades = np.asarray(probabilidades_falsa, dtype=np.float64)
    predicciones = (probabilidades >= 0.5).astype(np.int64)
    confianzas = np.maximum(probabilidades, 1.0 - probabilidades)
    limites = np.linspace(0.5, 1.0, numero_intervalos + 1)
    indices = np.clip(np.digitize(confianzas, limites[1:-1], right=True), 0, numero_intervalos - 1)
    puntos = []
    for intervalo in range(numero_intervalos):
        en_intervalo = indices == intervalo
        if en_intervalo.any():
            puntos.append(
                {
                    "confianza_media": float(confianzas[en_intervalo].mean()),
                    "exactitud": float(
                        (predicciones[en_intervalo] == etiquetas_arreglo[en_intervalo]).mean()
                    ),
                    "cantidad": int(en_intervalo.sum()),
                }
            )
    return puntos


def f1_macro(
    etiquetas: npt.ArrayLike, probabilidades_falsa: npt.ArrayLike, umbral: float = 0.5
) -> float:
    predicciones = (np.asarray(probabilidades_falsa) >= umbral).astype(np.int64)
    return float(f1_score(etiquetas, predicciones, average="macro", zero_division=0))


def calcular_metricas_clasificacion(
    etiquetas: npt.ArrayLike, probabilidades_falsa: npt.ArrayLike, umbral: float = 0.5
) -> dict[str, Any]:
    etiquetas_arreglo = np.asarray(etiquetas, dtype=np.int64)
    probabilidades = np.asarray(probabilidades_falsa, dtype=np.float64)
    predicciones = (probabilidades >= umbral).astype(np.int64)
    hay_dos_clases = np.unique(etiquetas_arreglo).size == 2
    matriz = confusion_matrix(etiquetas_arreglo, predicciones, labels=[0, 1])
    return {
        "cantidad": int(etiquetas_arreglo.size),
        "umbral": float(umbral),
        "exactitud": float(accuracy_score(etiquetas_arreglo, predicciones)),
        "f1_macro": float(
            f1_score(etiquetas_arreglo, predicciones, average="macro", zero_division=0)
        ),
        "f1_veridica": float(
            f1_score(etiquetas_arreglo, predicciones, pos_label=0, zero_division=0)
        ),
        "f1_falsa": float(f1_score(etiquetas_arreglo, predicciones, pos_label=1, zero_division=0)),
        "precision_falsa": float(precision_score(etiquetas_arreglo, predicciones, zero_division=0)),
        "exhaustividad_falsa": float(
            recall_score(etiquetas_arreglo, predicciones, zero_division=0)
        ),
        "precision_veridica": float(
            precision_score(etiquetas_arreglo, predicciones, pos_label=0, zero_division=0)
        ),
        "exhaustividad_veridica": float(
            recall_score(etiquetas_arreglo, predicciones, pos_label=0, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(etiquetas_arreglo, probabilidades))
        if hay_dos_clases
        else float("nan"),
        "ece": calcular_ece(etiquetas_arreglo, probabilidades),
        "brier": float(brier_score_loss(etiquetas_arreglo, probabilidades)),
        # Filas: etiqueta real (verídica, falsa); columnas: predicción (verídica, falsa).
        "matriz_confusion": matriz.tolist(),
    }


def intervalo_bootstrap(
    etiquetas: npt.ArrayLike,
    probabilidades_falsa: npt.ArrayLike,
    funcion_metrica: Callable[[ArregloNumerico, ArregloNumerico], float],
    semilla: int,
    repeticiones: int = REPETICIONES_BOOTSTRAP,
    nivel_confianza: float = 0.95,
) -> tuple[float, float]:
    """Intervalo percentil por remuestreo con reemplazo de los ejemplos de prueba."""
    etiquetas_arreglo = np.asarray(etiquetas, dtype=np.float64)
    probabilidades = np.asarray(probabilidades_falsa, dtype=np.float64)
    generador = np.random.default_rng(semilla)
    cantidad = etiquetas_arreglo.size
    valores = []
    for _ in range(repeticiones):
        indices = generador.integers(0, cantidad, size=cantidad)
        valores.append(funcion_metrica(etiquetas_arreglo[indices], probabilidades[indices]))
    alfa = (1.0 - nivel_confianza) / 2.0
    inferior, superior = np.quantile(valores, [alfa, 1.0 - alfa])
    return float(inferior), float(superior)


def elegir_umbral_por_f1(etiquetas: npt.ArrayLike, probabilidades_falsa: npt.ArrayLike) -> float:
    """Umbral que maximiza el F1 macro; debe calcularse solo con datos de validación."""
    # Rango amplio por los modelos cero disparo, cuyas probabilidades se desplazan con el cambio
    # de distribución; paso de 0.01 para no sobreajustar validaciones pequeñas.
    candidatos = np.linspace(0.01, 0.99, 99)
    puntajes = [f1_macro(etiquetas, probabilidades_falsa, umbral) for umbral in candidatos]
    return float(candidatos[int(np.argmax(puntajes))])
