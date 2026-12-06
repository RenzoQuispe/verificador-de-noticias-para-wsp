import pandas as pd

from verificador_noticias.entrenamiento.evaluacion.analisis_errores import (
    FALSO_NEGATIVO,
    FALSO_POSITIVO,
    extraer_textos,
    seleccionar_casos_error,
)

DATOS = pd.DataFrame(
    {
        "id_registro": ["a", "b", "c", "d", "e"],
        "etiqueta": ["0", "0", "1", "1", "0"],
        "tema": ["salud", "salud", "politica", "salud", "salud"],
        "fuente": ["x"] * 5,
        "titular": ["t"] * 5,
        "cuerpo": ["cuerpo " * 100] * 5,
        "texto": ["uno dos tres"] * 5,
    }
)


def prediccion(probabilidades: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"id_registro": list("abcde"), "probabilidad_falsa": probabilidades})


def test_prioriza_errores_compartidos_y_seguros_con_limite_por_tema() -> None:
    predicciones = {
        "modelo_1": (0.5, prediccion([0.9, 0.6, 0.1, 0.2, 0.95])),
        "modelo_2": (0.5, prediccion([0.8, 0.4, 0.3, 0.9, 0.97])),
    }

    casos = seleccionar_casos_error(predicciones, DATOS, casos_por_tipo=5, maximo_por_tema=1)

    # "e" y "a" fallan en ambos modelos, pero solo cabe un caso de salud: gana el más seguro.
    assert casos["id_registro"].tolist() == ["e", "c", "d"]
    assert casos.set_index("id_registro").loc["e", "modelos_con_error"] == 2
    assert set(casos["tipo_error"]) == {FALSO_POSITIVO, FALSO_NEGATIVO}
    assert "texto" not in casos.columns


def test_extractos_se_agregan_aparte_y_acotados() -> None:
    casos = pd.DataFrame({"id_registro": ["a"], "tipo_error": [FALSO_POSITIVO]})

    con_texto = extraer_textos(casos, DATOS)

    assert len(con_texto.loc[0, "extracto_cuerpo"]) == 300 and con_texto.loc[0, "titular"] == "t"
