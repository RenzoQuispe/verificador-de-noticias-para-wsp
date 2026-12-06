"""Tabla comparativa entre modelos y brechas de transferencia translingüe."""

from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from verificador_noticias.entrenamiento.evaluacion.metricas import (
    calcular_metricas_clasificacion,
    f1_macro,
    intervalo_bootstrap,
)
from verificador_noticias.entrenamiento.evaluacion.predicciones import cargar_modelo_evaluado

# Pares (adaptación supervisada en español, transferencia cero disparo) por familia de modelos.
PARES_TRANSFERENCIA = {
    "rama_b": ("rama_b_espanol", "rama_b_cero_disparo"),
    "xlmr": ("xlmr_espanol", "xlmr_cero_disparo"),
}


def construir_tabla_comparativa(directorio_predicciones: Path, semilla: int) -> pd.DataFrame:
    filas: list[dict[str, Any]] = []
    for directorio_modelo in sorted(
        ruta for ruta in directorio_predicciones.iterdir() if ruta.is_dir()
    ):
        metadatos, predicciones = cargar_modelo_evaluado(directorio_modelo)
        for conjunto, tabla in predicciones.items():
            etiquetas = tabla["etiqueta"].to_numpy()
            probabilidades = tabla["probabilidad_falsa"].to_numpy()
            metricas = calcular_metricas_clasificacion(etiquetas, probabilidades, metadatos.umbral)
            inferior, superior = intervalo_bootstrap(
                etiquetas,
                probabilidades,
                partial(f1_macro, umbral=metadatos.umbral),
                semilla=semilla,
            )
            filas.append(
                {
                    "modelo": metadatos.nombre,
                    "familia": metadatos.familia,
                    "idioma_entrenamiento": metadatos.idioma_entrenamiento,
                    "conjunto": conjunto,
                    **metricas,
                    "f1_macro_ic95_inferior": inferior,
                    "f1_macro_ic95_superior": superior,
                    "latencia_p50_ms": metadatos.latencia.get("p50_ms", float("nan")),
                    "latencia_p95_ms": metadatos.latencia.get("p95_ms", float("nan")),
                }
            )
    return pd.DataFrame(filas)


def calcular_brechas_transferencia(tabla: pd.DataFrame) -> pd.DataFrame:
    """Δ = F1 macro (adaptación supervisada en español) − F1 macro (cero disparo desde inglés)."""
    filas = []
    for familia, (modelo_espanol, modelo_cero_disparo) in PARES_TRANSFERENCIA.items():
        # Solo conjuntos de prueba en español: la validación interviene en la selección de modelos.
        for conjunto in sorted(c for c in tabla["conjunto"].unique() if c.startswith("prueba_")):
            seleccion = tabla[tabla["conjunto"] == conjunto].set_index("modelo")
            if modelo_espanol in seleccion.index and modelo_cero_disparo in seleccion.index:
                f1_espanol = float(seleccion.loc[modelo_espanol, "f1_macro"])
                f1_cero_disparo = float(seleccion.loc[modelo_cero_disparo, "f1_macro"])
                filas.append(
                    {
                        "familia": familia,
                        "conjunto": conjunto,
                        "f1_adaptacion_espanol": f1_espanol,
                        "f1_cero_disparo": f1_cero_disparo,
                        "brecha_transferencia": f1_espanol - f1_cero_disparo,
                    }
                )
    return pd.DataFrame(filas)
