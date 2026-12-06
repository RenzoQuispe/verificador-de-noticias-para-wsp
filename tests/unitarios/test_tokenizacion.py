from pathlib import Path

import pytest

from verificador_noticias.entrenamiento.tokenizadores import (
    entrenar_tokenizador_bpe,
    entrenar_tokenizador_unigram_compartido,
    intercalar_por_idioma,
)
from verificador_noticias.procesamiento_texto.limpieza import MARCADORES, limpiar_texto
from verificador_noticias.procesamiento_texto.tokenizacion import TokenizadorPropio

CORPUS_ESPANOL = [
    limpiar_texto(texto)
    for texto in [
        "El gobierno anunció 300 nuevas medidas económicas para la población.",
        "La economía peruana creció durante el último trimestre del año.",
        "El ministerio de salud confirmó nuevos casos en Arequipa y Lima.",
        "Compártelo antes de que lo borren, visita https://ejemplo.pe",
    ]
    * 30
]
CORPUS_INGLES = [
    "The government announced 300 new economic measures for the population.",
    "The health ministry confirmed new cases in Arequipa and Lima.",
] * 30


@pytest.fixture(scope="module")
def tokenizador_bpe() -> TokenizadorPropio:
    return entrenar_tokenizador_bpe(CORPUS_ESPANOL, tamano_vocabulario=300)


@pytest.fixture(scope="module")
def tokenizador_unigram() -> TokenizadorPropio:
    return entrenar_tokenizador_unigram_compartido(
        {"es": CORPUS_ESPANOL, "en": CORPUS_INGLES}, tamano_vocabulario=250
    )


@pytest.mark.parametrize("nombre_fixture", ["tokenizador_bpe", "tokenizador_unigram"])
def test_relleno_es_cero_y_marcadores_son_atomicos(
    nombre_fixture: str, request: pytest.FixtureRequest
) -> None:
    tokenizador: TokenizadorPropio = request.getfixturevalue(nombre_fixture)

    assert tokenizador.identificador_relleno == tokenizador.identificador_de("[PAD]") == 0
    for marcador in MARCADORES:
        assert marcador in tokenizador.segmentar(f"texto {marcador} texto")


def test_codificar_lote_trunca_rellena_y_agrega_cls(tokenizador_bpe: TokenizadorPropio) -> None:
    lote = tokenizador_bpe.codificar_lote(["el gobierno anunció medidas " * 20, "hola"], 16)

    assert lote.identificadores.shape == (2, 16)
    assert lote.mascara_atencion[0].sum() == 16
    assert lote.identificadores[1, 0] == tokenizador_bpe.identificador_de("[CLS]")
    assert (lote.identificadores[1][lote.mascara_atencion[1] == 0] == 0).all()


def test_guardar_y_cargar_conserva_segmentacion_y_metadatos(
    tokenizador_unigram: TokenizadorPropio, tmp_path: Path
) -> None:
    tokenizador_unigram.guardar(tmp_path / "rama_b")
    recargado = TokenizadorPropio.cargar(tmp_path / "rama_b")
    texto = "The government confirmó <numero> casos"

    assert recargado.segmentar(texto) == tokenizador_unigram.segmentar(texto)
    assert (
        recargado.metadatos["huella_corpus_sha256"]
        == tokenizador_unigram.metadatos["huella_corpus_sha256"]
    )
    assert recargado.metadatos["numero_textos_por_idioma"] == {"es": 120, "en": 60}


def test_entrenamiento_es_determinista() -> None:
    primero = entrenar_tokenizador_bpe(CORPUS_ESPANOL, tamano_vocabulario=300)
    segundo = entrenar_tokenizador_bpe(CORPUS_ESPANOL, tamano_vocabulario=300)

    assert primero.segmentar(CORPUS_ESPANOL[0]) == segundo.segmentar(CORPUS_ESPANOL[0])


def test_alfabeto_inicial_evita_desconocidos_en_caracteres_raros(
    tokenizador_bpe: TokenizadorPropio,
) -> None:
    assert "[UNK]" not in tokenizador_bpe.segmentar("¿pingüino? «ñandú»")


def test_intercalar_alterna_idiomas_y_conserva_todos_los_textos() -> None:
    intercalado = list(intercalar_por_idioma({"es": ["a", "b", "c"], "en": ["x"]}, semilla=1))

    assert sorted(intercalado) == ["a", "b", "c", "x"]
    assert intercalado[0] == "x" or intercalado[1] == "x"
