"""Diagnóstico de la transferencia translingüe: ¿brecha de idioma o brecha de dominio?

1. Brecha de idioma: si el clasificador entrenado en inglés da predicciones parecidas a una
   oración y a su traducción, el espacio compartido sí transfiere sus decisiones entre idiomas.
2. Brecha de dominio: si aun así no separa las clases en el conjunto español, lo que no se
   transfiere es la señal de veracidad aprendida en el dominio de origen.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from verificador_noticias.entrenamiento.evaluacion.metricas import calcular_metricas_clasificacion
from verificador_noticias.inferencia.predictores import PredictorNoticias

CANTIDAD_PARES_DIAGNOSTICO = 1_000


def diagnosticar_transferencia(
    predictor: PredictorNoticias,
    pares: pd.DataFrame,
    origen: pd.DataFrame,
    destino: pd.DataFrame,
    semilla: int,
) -> dict[str, Any]:
    """Con la misma semilla del preentrenamiento, la muestra coincide con los pares reservados
    (nunca vistos en entrenamiento): mismo barajado y mismas primeras posiciones."""
    muestra = pares.sample(frac=1.0, random_state=semilla).iloc[:CANTIDAD_PARES_DIAGNOSTICO]
    probabilidades_ingles = predictor.predecir(muestra["texto_en"].tolist())
    probabilidades_espanol = predictor.predecir(muestra["texto_es"].tolist())
    probabilidades_origen = predictor.predecir(origen["texto"].tolist())
    probabilidades_destino = predictor.predecir(destino["texto"].tolist())
    etiquetas_destino = destino["etiqueta"].to_numpy()
    metricas_destino = calcular_metricas_clasificacion(
        etiquetas_destino, probabilidades_destino, predictor.umbral
    )
    return {
        "brecha_idioma": {
            "pares_evaluados": len(muestra),
            "correlacion_pearson": float(
                pearsonr(probabilidades_ingles, probabilidades_espanol)[0]
            ),
            "correlacion_spearman": float(
                spearmanr(probabilidades_ingles, probabilidades_espanol)[0]
            ),
            "misma_decision": float(
                np.mean(
                    (probabilidades_ingles >= predictor.umbral)
                    == (probabilidades_espanol >= predictor.umbral)
                )
            ),
            "diferencia_absoluta_media": float(
                np.mean(np.abs(probabilidades_ingles - probabilidades_espanol))
            ),
        },
        "brecha_dominio": {
            "probabilidad_media_origen": float(probabilidades_origen.mean()),
            "desviacion_origen": float(probabilidades_origen.std()),
            "probabilidad_media_destino": float(probabilidades_destino.mean()),
            "desviacion_destino": float(probabilidades_destino.std()),
            "probabilidad_media_destino_veridicas": float(
                probabilidades_destino[etiquetas_destino == 0].mean()
            ),
            "probabilidad_media_destino_falsas": float(
                probabilidades_destino[etiquetas_destino == 1].mean()
            ),
            "fraccion_destino_predicha_falsa": float(
                np.mean(probabilidades_destino >= predictor.umbral)
            ),
            "roc_auc_destino": metricas_destino["roc_auc"],
        },
    }
