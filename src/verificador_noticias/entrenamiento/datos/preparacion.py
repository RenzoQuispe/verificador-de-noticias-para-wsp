"""Construcción de los conjuntos procesados a partir de los datos crudos.

Salida en `datos/procesados/`:
    espanol/entrenamiento|validacion|prueba_interna|prueba_fakedes[|prueba_peru].parquet
    liar/entrenamiento|validacion|prueba.parquet
    paralelo/news_commentary.parquet
    resumen_preparacion.json   recuentos, balance de clases y huellas de cada archivo
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from verificador_noticias.entrenamiento.datos.cargadores import (
    cargar_casos_peru,
    cargar_corpus_espanol,
    cargar_corpus_paralelo,
    cargar_liar,
    contar_palabras,
)
from verificador_noticias.entrenamiento.datos.fuentes import calcular_sha256
from verificador_noticias.entrenamiento.datos.particiones import (
    dividir_estratificado_por_grupos,
    filtrar_coincidencias_con_referencia,
)
from verificador_noticias.procesamiento_texto.similitud import calcular_huella_texto

registrador = logging.getLogger(__name__)

NOMBRE_RESUMEN = "resumen_preparacion.json"
NOMBRE_ARCHIVO_CASOS_PERU = "casos_peru.csv"


def _eliminar_duplicados_exactos(datos: pd.DataFrame, nombre: str) -> pd.DataFrame:
    huellas = datos["texto"].map(calcular_huella_texto)
    # Un mismo texto con etiquetas distintas es ruido de anotación: se descartan todas sus copias.
    etiquetas_por_huella = datos.groupby(huellas)["etiqueta"].nunique()
    contradictorios = huellas.isin(etiquetas_por_huella[etiquetas_por_huella > 1].index)
    depurado = datos.loc[~contradictorios].assign(huella=huellas[~contradictorios])
    depurado = depurado.drop_duplicates(subset="huella").drop(columns="huella")
    eliminados = len(datos) - len(depurado)
    if eliminados:
        registrador.info(
            "%s: %d duplicados eliminados (%d con etiquetas contradictorias)",
            nombre,
            eliminados,
            int(contradictorios.sum()),
        )
    return depurado.reset_index(drop=True)


def _describir(datos: pd.DataFrame) -> dict[str, Any]:
    palabras = contar_palabras(datos["texto"])
    return {
        "registros": len(datos),
        "falsas": int((datos["etiqueta"] == 1).sum()),
        "veridicas": int((datos["etiqueta"] == 0).sum()),
        "mediana_palabras": float(palabras.median()) if len(datos) else 0.0,
    }


def _guardar(datos: pd.DataFrame, ruta: Path, resumen: dict[str, Any]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos.to_parquet(ruta, index=False)
    resumen[str(ruta.relative_to(ruta.parents[1]))] = {
        **(_describir(datos) if "etiqueta" in datos else {"registros": len(datos)}),
        "sha256": calcular_sha256(ruta),
    }


def preparar_conjuntos(
    directorio_crudos: Path, directorio_procesados: Path, semilla: int
) -> dict[str, Any]:
    resumen: dict[str, Any] = {"semilla": semilla}

    corpus = cargar_corpus_espanol(directorio_crudos / "corpus_espanol")
    desarrollo = _eliminar_duplicados_exactos(corpus["desarrollo"], "corpus español")
    particion = dividir_estratificado_por_grupos(desarrollo, semilla=semilla)
    referencia_entrenamiento = particion.entrenamiento
    validacion = filtrar_coincidencias_con_referencia(
        particion.validacion, referencia_entrenamiento
    )
    prueba_interna = filtrar_coincidencias_con_referencia(
        particion.prueba_interna, referencia_entrenamiento
    )
    todo_desarrollo = pd.concat([referencia_entrenamiento, validacion, prueba_interna])
    prueba_fakedes = filtrar_coincidencias_con_referencia(
        _eliminar_duplicados_exactos(corpus["prueba_fakedes"], "FakeDeS test"), todo_desarrollo
    )

    directorio_espanol = directorio_procesados / "espanol"
    _guardar(
        referencia_entrenamiento.drop(columns="grupo"),
        directorio_espanol / "entrenamiento.parquet",
        resumen,
    )
    _guardar(validacion.drop(columns="grupo"), directorio_espanol / "validacion.parquet", resumen)
    _guardar(
        prueba_interna.drop(columns="grupo"), directorio_espanol / "prueba_interna.parquet", resumen
    )
    _guardar(prueba_fakedes, directorio_espanol / "prueba_fakedes.parquet", resumen)

    ruta_casos_peru = directorio_crudos / "casos_peru" / NOMBRE_ARCHIVO_CASOS_PERU
    if ruta_casos_peru.exists():
        casos_peru = filtrar_coincidencias_con_referencia(
            _eliminar_duplicados_exactos(cargar_casos_peru(ruta_casos_peru), "casos Perú"),
            todo_desarrollo,
        )
        _guardar(casos_peru, directorio_espanol / "prueba_peru.parquet", resumen)
    else:
        registrador.warning("No se encontró %s; se omite la prueba de casos Perú", ruta_casos_peru)

    liar = cargar_liar(directorio_crudos / "liar")
    liar_entrenamiento = _eliminar_duplicados_exactos(liar["entrenamiento"], "LIAR entrenamiento")
    for nombre_split in ("validacion", "prueba"):
        liar[nombre_split] = filtrar_coincidencias_con_referencia(
            _eliminar_duplicados_exactos(liar[nombre_split], f"LIAR {nombre_split}"),
            liar_entrenamiento,
        )
    directorio_liar = directorio_procesados / "liar"
    _guardar(liar_entrenamiento, directorio_liar / "entrenamiento.parquet", resumen)
    _guardar(liar["validacion"], directorio_liar / "validacion.parquet", resumen)
    _guardar(liar["prueba"], directorio_liar / "prueba.parquet", resumen)

    paralelo = cargar_corpus_paralelo(
        directorio_crudos / "news_commentary" / "news_commentary.en",
        directorio_crudos / "news_commentary" / "news_commentary.es",
    )
    _guardar(paralelo, directorio_procesados / "paralelo" / "news_commentary.parquet", resumen)

    (directorio_procesados / NOMBRE_RESUMEN).write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return resumen
