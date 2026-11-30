"""Deduplicación y partición estratificada por grupos, sin fugas entre conjuntos.

Antes de dividir se agrupan los textos casi duplicados (misma noticia republicada o con cambios
menores) para que nunca queden versiones de un mismo texto en entrenamiento y en prueba.
"""

import hashlib
import logging
import re
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from verificador_noticias.procesamiento_texto.limpieza import quitar_tildes

registrador = logging.getLogger(__name__)

UMBRAL_SIMILITUD_CASI_DUPLICADOS = 0.85
CARACTERES_COMPARADOS = 600


def calcular_huella_texto(texto: str) -> str:
    """SHA-256 del texto sin tildes, mayúsculas ni signos: detecta duplicados exactos."""
    normalizado = re.sub(r"\W+", " ", quitar_tildes(texto).lower()).strip()
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()


class _UnionPorRangos:
    def __init__(self, cantidad: int) -> None:
        self.padres = list(range(cantidad))

    def raiz(self, elemento: int) -> int:
        while self.padres[elemento] != elemento:
            self.padres[elemento] = self.padres[self.padres[elemento]]
            elemento = self.padres[elemento]
        return elemento

    def unir(self, primero: int, segundo: int) -> None:
        raiz_primero, raiz_segundo = self.raiz(primero), self.raiz(segundo)
        if raiz_primero != raiz_segundo:
            self.padres[max(raiz_primero, raiz_segundo)] = min(raiz_primero, raiz_segundo)


def _crear_vectorizador_caracteres() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=1)


def agrupar_casi_duplicados(
    textos: list[str], umbral: float = UMBRAL_SIMILITUD_CASI_DUPLICADOS
) -> npt.NDArray[np.int64]:
    """Identificador de grupo por texto según la similitud coseno de n-gramas de caracteres."""
    if not textos:
        return np.zeros(0, dtype=np.int64)
    fragmentos = [texto[:CARACTERES_COMPARADOS] for texto in textos]
    matriz = _crear_vectorizador_caracteres().fit_transform(fragmentos)
    similitudes = (matriz @ matriz.T).tocoo()
    union = _UnionPorRangos(len(textos))
    for fila, columna, valor in zip(
        similitudes.row, similitudes.col, similitudes.data, strict=True
    ):
        if fila < columna and valor >= umbral:
            union.unir(int(fila), int(columna))
    return np.asarray([union.raiz(indice) for indice in range(len(textos))], dtype=np.int64)


def filtrar_coincidencias_con_referencia(
    evaluacion: pd.DataFrame,
    referencia: pd.DataFrame,
    umbral: float = UMBRAL_SIMILITUD_CASI_DUPLICADOS,
) -> pd.DataFrame:
    """Elimina de `evaluacion` los textos idénticos o casi idénticos a alguno de `referencia`."""
    if evaluacion.empty or referencia.empty:
        return evaluacion
    huellas_referencia = set(referencia["texto"].map(calcular_huella_texto))
    exactos = evaluacion["texto"].map(calcular_huella_texto).isin(huellas_referencia)

    fragmentos_referencia = [texto[:CARACTERES_COMPARADOS] for texto in referencia["texto"]]
    fragmentos_evaluacion = [texto[:CARACTERES_COMPARADOS] for texto in evaluacion["texto"]]
    vectorizador = _crear_vectorizador_caracteres().fit(fragmentos_referencia)
    similitud_maxima = (
        (
            vectorizador.transform(fragmentos_evaluacion)
            @ vectorizador.transform(fragmentos_referencia).T
        )
        .max(axis=1)
        .toarray()
        .ravel()
    )
    descartar = exactos.to_numpy() | (similitud_maxima >= umbral)
    if descartar.any():
        registrador.warning(
            "Se eliminan %d textos de evaluación que coinciden con el conjunto de referencia",
            int(descartar.sum()),
        )
    filtrado: pd.DataFrame = evaluacion.loc[~descartar].reset_index(drop=True)
    return filtrado


@dataclass(frozen=True)
class ParticionDatos:
    entrenamiento: pd.DataFrame
    validacion: pd.DataFrame
    prueba_interna: pd.DataFrame


def _separar_un_pliegue(
    datos: pd.DataFrame, fraccion: float, columnas_estrato: tuple[str, ...], semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa aproximadamente `fraccion` de los datos respetando grupos y estratos."""
    numero_pliegues = max(2, round(1 / fraccion))
    estratos = datos[list(columnas_estrato)].astype(str).agg("|".join, axis=1)
    divisor = StratifiedGroupKFold(n_splits=numero_pliegues, shuffle=True, random_state=semilla)
    indices_resto, indices_pliegue = next(divisor.split(datos, estratos, groups=datos["grupo"]))
    return datos.iloc[indices_resto], datos.iloc[indices_pliegue]


def dividir_estratificado_por_grupos(
    datos: pd.DataFrame,
    fraccion_validacion: float = 0.15,
    fraccion_prueba: float = 0.15,
    columnas_estrato: tuple[str, ...] = ("etiqueta", "tema"),
    semilla: int = 42,
) -> ParticionDatos:
    """Partición 70/15/15 (aproximada por pliegues) sin separar textos del mismo grupo.

    Los estratos con menos ejemplos que pliegues reciben la etiqueta como único estrato, para que
    temas muy pequeños no impidan la división.
    """
    datos = datos.copy()
    datos["grupo"] = agrupar_casi_duplicados(datos["texto"].tolist())
    datos["estrato_tema"] = datos["tema"]
    conteo_temas = datos["tema"].value_counts()
    temas_pequenos = conteo_temas[
        conteo_temas < round(1 / min(fraccion_validacion, fraccion_prueba))
    ].index
    datos.loc[datos["tema"].isin(temas_pequenos), "estrato_tema"] = "otros"
    estratos = tuple(
        "estrato_tema" if columna == "tema" else columna for columna in columnas_estrato
    )

    resto, prueba = _separar_un_pliegue(datos, fraccion_prueba, estratos, semilla)
    fraccion_validacion_relativa = fraccion_validacion / (1 - fraccion_prueba)
    entrenamiento, validacion = _separar_un_pliegue(
        resto, fraccion_validacion_relativa, estratos, semilla
    )
    columnas = [columna for columna in datos.columns if columna != "estrato_tema"]
    particion = ParticionDatos(
        entrenamiento=entrenamiento[columnas].reset_index(drop=True),
        validacion=validacion[columnas].reset_index(drop=True),
        prueba_interna=prueba[columnas].reset_index(drop=True),
    )
    grupos_entrenamiento = set(particion.entrenamiento["grupo"])
    if not (
        grupos_entrenamiento.isdisjoint(particion.validacion["grupo"])
        and grupos_entrenamiento.isdisjoint(particion.prueba_interna["grupo"])
    ):
        raise RuntimeError("La partición mezcló textos del mismo grupo entre conjuntos.")
    return particion
