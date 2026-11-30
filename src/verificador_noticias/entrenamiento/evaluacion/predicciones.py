"""Formato común de predicciones: cada modelo se evalúa a partir de sus archivos.

    artefactos/predicciones/<modelo>/metadatos.json
    artefactos/predicciones/<modelo>/<conjunto>.parquet
        columnas: id_registro, etiqueta, probabilidad_falsa

Así los modelos entrenados en Colab (XLM-R) y los locales pasan por el mismo código de métricas.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

NOMBRE_METADATOS = "metadatos.json"
COLUMNAS_PREDICCIONES = ("id_registro", "etiqueta", "probabilidad_falsa")


@dataclass
class MetadatosModelo:
    nombre: str
    familia: str
    idioma_entrenamiento: str
    # Umbral fijado con la validación del idioma de entrenamiento, nunca con datos de prueba.
    umbral: float
    descripcion: str = ""
    latencia: dict[str, float] = field(default_factory=dict)
    parametros: dict[str, Any] = field(default_factory=dict)


def guardar_predicciones(
    directorio_modelo: Path,
    conjunto: str,
    identificadores: list[str],
    etiquetas: npt.ArrayLike,
    probabilidades_falsa: npt.ArrayLike,
) -> None:
    directorio_modelo.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id_registro": identificadores,
            "etiqueta": np.asarray(etiquetas, dtype=np.int64),
            "probabilidad_falsa": np.asarray(probabilidades_falsa, dtype=np.float64),
        }
    ).to_parquet(directorio_modelo / f"{conjunto}.parquet", index=False)


def guardar_metadatos_modelo(directorio_modelo: Path, metadatos: MetadatosModelo) -> None:
    directorio_modelo.mkdir(parents=True, exist_ok=True)
    (directorio_modelo / NOMBRE_METADATOS).write_text(
        json.dumps(asdict(metadatos), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def cargar_modelo_evaluado(
    directorio_modelo: Path,
) -> tuple[MetadatosModelo, dict[str, pd.DataFrame]]:
    metadatos = MetadatosModelo(
        **json.loads((directorio_modelo / NOMBRE_METADATOS).read_text(encoding="utf-8"))
    )
    predicciones = {}
    for ruta in sorted(directorio_modelo.glob("*.parquet")):
        tabla = pd.read_parquet(ruta)
        faltantes = set(COLUMNAS_PREDICCIONES) - set(tabla.columns)
        if faltantes:
            raise ValueError(f"{ruta} no tiene las columnas {sorted(faltantes)}")
        predicciones[ruta.stem] = tabla
    return metadatos, predicciones
