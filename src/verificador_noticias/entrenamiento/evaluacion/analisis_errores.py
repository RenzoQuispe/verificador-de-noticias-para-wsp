"""Selección reproducible de casos de error para el análisis cualitativo del informe.

Se priorizan los errores "difíciles": los que comparten más modelos entrenados en español y, a
igualdad, los cometidos con más seguridad (probabilidad lejos del umbral). Se equilibran falsos
positivos y falsos negativos y se limita la cantidad por tema para no concentrar el análisis en un
solo asunto. El resultado no incluye el texto: los extractos se guardan aparte, fuera del
repositorio, porque los datasets no se redistribuyen.
"""

import pandas as pd

MODELOS_ANALIZADOS = ("linea_base_tfidf", "rama_a_bigru", "rama_b_espanol", "xlmr_espanol")
CONJUNTOS_ANALIZADOS = ("prueba_interna", "prueba_fakedes")
FALSO_POSITIVO = "falso_positivo"
FALSO_NEGATIVO = "falso_negativo"
LONGITUD_EXTRACTO = 300


def seleccionar_casos_error(
    predicciones: dict[str, tuple[float, pd.DataFrame]],
    datos: pd.DataFrame,
    casos_por_tipo: int,
    maximo_por_tema: int,
) -> pd.DataFrame:
    """`predicciones`: modelo -> (umbral, tabla con id_registro y probabilidad_falsa).

    `datos`: id_registro, etiqueta, tema, fuente y texto del conjunto evaluado.
    """
    tabla = datos[["id_registro", "etiqueta", "tema", "fuente", "texto"]].copy()
    tabla["etiqueta"] = tabla["etiqueta"].astype(int)
    tabla["palabras"] = tabla["texto"].map(lambda texto: len(str(texto).split()))
    columnas_error: list[str] = []
    columnas_margen: list[str] = []
    for nombre, (umbral, prediccion) in predicciones.items():
        columna = f"probabilidad_{nombre}"
        tabla = tabla.merge(
            prediccion[["id_registro", "probabilidad_falsa"]].rename(
                columns={"probabilidad_falsa": columna}
            ),
            on="id_registro",
            how="inner",
        )
        predicha_falsa = tabla[columna] >= umbral
        tabla[f"error_{nombre}"] = predicha_falsa != tabla["etiqueta"].astype(bool)
        # Distancia al umbral solo cuando el modelo se equivoca: mide la seguridad del error.
        tabla[f"margen_{nombre}"] = (
            (tabla[columna] - umbral).abs().where(tabla[f"error_{nombre}"], 0.0)
        )
        columnas_error.append(f"error_{nombre}")
        columnas_margen.append(f"margen_{nombre}")
    tabla["modelos_con_error"] = tabla[columnas_error].sum(axis=1).astype(int)
    tabla["seguridad_error"] = tabla[columnas_margen].sum(axis=1) / tabla["modelos_con_error"].clip(
        lower=1
    )
    tabla["tipo_error"] = tabla["etiqueta"].map({0: FALSO_POSITIVO, 1: FALSO_NEGATIVO})
    errores = tabla[tabla["modelos_con_error"] > 0].sort_values(
        ["modelos_con_error", "seguridad_error", "id_registro"],
        ascending=[False, False, True],
    )
    elegidos: list[pd.DataFrame] = []
    for tipo in (FALSO_POSITIVO, FALSO_NEGATIVO):
        candidatos = errores[errores["tipo_error"] == tipo]
        por_tema = candidatos.groupby("tema", sort=False).cumcount()
        elegidos.append(candidatos[por_tema < maximo_por_tema].head(casos_por_tipo))
    resultado = pd.concat(elegidos, ignore_index=True)
    return resultado.drop(columns=columnas_error + columnas_margen + ["texto"]).round(3)


def extraer_textos(casos: pd.DataFrame, datos: pd.DataFrame) -> pd.DataFrame:
    """Titular y comienzo del cuerpo de cada caso, para el análisis local del equipo."""
    textos = datos[["id_registro", "titular", "cuerpo"]].copy()
    textos["extracto_cuerpo"] = textos["cuerpo"].str.slice(0, LONGITUD_EXTRACTO)
    return casos.merge(
        textos[["id_registro", "titular", "extracto_cuerpo"]], on="id_registro", how="left"
    )
