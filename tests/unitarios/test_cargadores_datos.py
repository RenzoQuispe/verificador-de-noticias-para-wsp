from pathlib import Path

import pandas as pd
import pytest

from verificador_noticias.entrenamiento.datos.cargadores import (
    cargar_casos_peru,
    cargar_corpus_espanol,
    cargar_corpus_paralelo,
    cargar_liar,
)


def crear_corpus_espanol_ficticio(directorio: Path) -> None:
    """Reproduce los dos formatos reales: train/dev con "Fake"/"True" y test con booleanos."""
    columnas_desarrollo = ["Id", "Category", "Topic", "Source", "Headline", "Text", "Link"]
    pd.DataFrame(
        [
            [
                1,
                "Fake",
                "Politics",
                "El Dizque",
                "TITULAR FALSO",
                "TITULAR FALSO\nmurieron *NUMBER*",
                "x",
            ],
            [2, "True", "Science", "El País", "Titular cierto", "Titular cierto\nUn estudio", "y"],
        ],
        columns=columnas_desarrollo,
    ).to_excel(directorio / "train.xlsx", index=False)
    pd.DataFrame(
        [[3, "True", "Health", "Forbes", "Otro titular", "Otro titular\nTexto", "z"]],
        columns=columnas_desarrollo,
    ).to_excel(directorio / "development.xlsx", index=False)
    pd.DataFrame(
        [
            [
                1,
                True,
                "Covid-19",
                "BBC",
                "Vacuna aprobada",
                "Se aprobó la vacuna con 27 votos",
                "a",
            ],
            [2, False, "Política", "Facebook", None, "Cadena falsa compartida", "b"],
        ],
        columns=["ID", "CATEGORY", "TOPICS", "SOURCE", "HEADLINE", "TEXT", "LINK"],
    ).to_excel(directorio / "test.xlsx", index=False)


def test_corpus_espanol_unifica_etiquetas_temas_y_marcadores(tmp_path: Path) -> None:
    crear_corpus_espanol_ficticio(tmp_path)

    corpus = cargar_corpus_espanol(tmp_path)
    desarrollo, prueba = corpus["desarrollo"], corpus["prueba_fakedes"]

    assert desarrollo["etiqueta"].tolist() == [1, 0, 0]
    assert desarrollo["tema"].tolist() == ["politica", "ciencia", "salud"]
    assert desarrollo.loc[0, "cuerpo"] == "murieron <numero>"
    assert desarrollo.loc[0, "texto"] == "TITULAR FALSO\nmurieron <numero>"
    # En el test, True significa verídica (0) y False significa falsa (1).
    assert prueba["etiqueta"].tolist() == [0, 1]
    assert prueba["tema"].tolist() == ["covid19", "politica"]
    assert prueba.loc[0, "cuerpo"] == "Se aprobó la vacuna con <numero> votos"
    assert prueba.loc[1, "titular"] == ""
    assert desarrollo["id_registro"].is_unique


def test_corpus_espanol_rechaza_etiquetas_desconocidas(tmp_path: Path) -> None:
    crear_corpus_espanol_ficticio(tmp_path)
    datos = pd.read_excel(tmp_path / "train.xlsx")
    datos.loc[0, "Category"] = "Dudosa"
    datos.to_excel(tmp_path / "train.xlsx", index=False)

    with pytest.raises(ValueError, match="Etiqueta desconocida"):
        cargar_corpus_espanol(tmp_path)


def escribir_liar(directorio: Path) -> None:
    filas = [
        [
            "1.json",
            "pants-fire",
            "Obama was born in Kenya.",
            "politics",
            "x",
            "",
            "",
            "",
            "0",
            "0",
            "0",
            "0",
            "0",
            "",
        ],
        [
            "2.json",
            "half-true",
            "Taxes rose 3 percent.",
            "taxes",
            "y",
            "",
            "",
            "",
            "0",
            "0",
            "0",
            "0",
            "0",
            "",
        ],
        [
            "3.json",
            "true",
            "Unemployment fell last year.",
            "economy",
            "z",
            "",
            "",
            "",
            "0",
            "0",
            "0",
            "0",
            "0",
            "",
        ],
    ]
    for nombre in ("train.tsv", "valid.tsv", "test.tsv"):
        (directorio / nombre).write_text(
            "\n".join("\t".join(fila) for fila in filas) + "\n", encoding="utf-8"
        )


def test_liar_mapea_a_binario_y_excluye_medio_verdadero(tmp_path: Path) -> None:
    escribir_liar(tmp_path)

    liar = cargar_liar(tmp_path)

    assert liar["entrenamiento"]["etiqueta"].tolist() == [1, 0]
    assert liar["entrenamiento"]["idioma"].unique().tolist() == ["en"]
    assert len(cargar_liar(tmp_path, excluir_medio_verdadero=False)["prueba"]) == 3


def test_casos_peru_valida_formato(tmp_path: Path) -> None:
    ruta = tmp_path / "casos_peru.csv"
    pd.DataFrame(
        [
            {
                "id": "p1",
                "titular": "Bono falso",
                "texto": "El MTC regala 600 soles",
                "etiqueta": "falsa",
                "fuente_verificacion": "OjoPúblico",
                "tema": "sociedad",
            }
        ]
    ).to_csv(ruta, index=False)

    casos = cargar_casos_peru(ruta)

    assert casos.loc[0, "etiqueta"] == 1
    assert casos.loc[0, "texto"] == "Bono falso\nEl MTC regala <numero> soles"

    pd.read_csv(ruta).assign(etiqueta="tal vez").to_csv(ruta, index=False)
    with pytest.raises(ValueError, match="Etiquetas no válidas"):
        cargar_casos_peru(ruta)


def test_corpus_paralelo_filtra_longitudes_y_desalineaciones(tmp_path: Path) -> None:
    ingles = [
        "The economy grew strongly this year.",
        "Hi.",
        "This sentence is fine and long enough.",
        "Short one here today.",
    ]
    espanol = [
        "La economía creció fuertemente este año.",
        "Hola.",
        "Esta es una traducción completamente desalineada que tiene muchísimas más palabras "
        "que el original en inglés.",
        "Una corta aquí hoy.",
    ]
    (tmp_path / "c.en").write_text("\n".join(ingles), encoding="utf-8")
    (tmp_path / "c.es").write_text("\n".join(espanol), encoding="utf-8")

    pares = cargar_corpus_paralelo(tmp_path / "c.en", tmp_path / "c.es")

    assert pares["texto_en"].tolist() == [ingles[0], ingles[3]]


def test_corpus_paralelo_exige_mismo_numero_de_lineas(tmp_path: Path) -> None:
    (tmp_path / "c.en").write_text("a\nb", encoding="utf-8")
    (tmp_path / "c.es").write_text("a", encoding="utf-8")

    with pytest.raises(ValueError, match="mismo número de líneas"):
        cargar_corpus_paralelo(tmp_path / "c.en", tmp_path / "c.es")
