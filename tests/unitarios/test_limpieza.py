import pytest

from verificador_noticias.procesamiento_texto.limpieza import (
    componer_texto_entrada,
    eliminar_firma_de_agencia,
    limpiar_texto,
    quitar_tildes,
    separar_titular_y_cuerpo,
)


@pytest.mark.parametrize(
    ("texto_original", "esperado"),
    [
        ("Hay 1.500 casos y 3,5 % más", "Hay <numero> casos y <numero> % más"),
        ("Visita https://ejemplo.pe/nota?id=3 ya", "Visita <url> ya"),
        ("Escribe a prensa@minsa.gob.pe", "Escribe a <correo>"),
        ("Llama al 987 654 321 hoy", "Llama al <telefono> hoy"),
        ("Según @minsa_peru", "Según <mencion>"),
        ("En el año 2026", "En el año <numero>"),
    ],
)
def test_reemplaza_entidades_por_marcadores(texto_original: str, esperado: str) -> None:
    assert limpiar_texto(texto_original) == esperado


def test_unifica_marcadores_del_corpus_original_con_digitos_reales() -> None:
    """El train trae *NUMBER* y el test trae dígitos: ambos deben producir el mismo texto."""
    assert limpiar_texto("murieron *NUMBER* personas") == limpiar_texto("murieron 27 personas")


def test_limpieza_es_idempotente() -> None:
    texto = "URGENTE!!! <b>El MINSA</b> confirma 1.500 casos: https://bit.ly/x &amp; más"
    una_vez = limpiar_texto(texto)

    assert limpiar_texto(una_vez) == una_vez
    assert "<b>" not in una_vez and "&amp;" not in una_vez


def test_elimina_caracteres_invisibles_y_normaliza_espacios() -> None:
    assert limpiar_texto("hola​   mundo \r\n\r\n\r\n\r\nfin") == "hola mundo\n\nfin"


def test_conserva_mayusculas_salvo_que_se_pida_minusculas() -> None:
    assert limpiar_texto("URGENTE Atención") == "URGENTE Atención"
    assert limpiar_texto("URGENTE Atención", convertir_a_minusculas=True) == "urgente atención"


@pytest.mark.parametrize("vacio", [None, "", "   "])
def test_texto_vacio_devuelve_cadena_vacia(vacio: str | None) -> None:
    assert limpiar_texto(vacio) == ""


def test_separa_titular_repetido_en_la_primera_linea() -> None:
    titular, cuerpo = separar_titular_y_cuerpo(
        "UNAM capacitará a maestros", "UNAM capacitará a maestros\nLa máxima casa de estudios..."
    )

    assert titular == "UNAM capacitará a maestros"
    assert cuerpo == "La máxima casa de estudios..."


def test_no_altera_cuerpo_cuando_el_titular_no_se_repite() -> None:
    _, cuerpo = separar_titular_y_cuerpo("Titular distinto", "El cuerpo empieza aquí")

    assert cuerpo == "El cuerpo empieza aquí"


@pytest.mark.parametrize(
    "cuerpo", ["MADRID (EFE).- El gobierno anunció", "(Reuters) - El gobierno anunció"]
)
def test_elimina_firma_de_agencia_al_inicio(cuerpo: str) -> None:
    assert eliminar_firma_de_agencia(cuerpo) == "El gobierno anunció"


def test_componer_texto_omite_partes_vacias() -> None:
    assert componer_texto_entrada("", "solo cuerpo") == "solo cuerpo"
    assert componer_texto_entrada("titular", "cuerpo") == "titular\ncuerpo"


def test_quitar_tildes() -> None:
    assert quitar_tildes("Atención, pingüino y ñandú") == "Atencion, pinguino y nandu"


@pytest.mark.parametrize(
    "fragmento",
    [
        "<p>Hola <b>mundo</b></p>",
        "&lt;p&gt;Hola mundo&lt;/p&gt;",
        "&amp;lt;p&amp;gt;Hola mundo&amp;lt;/p&amp;gt;",
    ],
)
def test_elimina_html_escapado_y_sin_escapar(fragmento: str) -> None:
    assert limpiar_texto(fragmento) == "Hola mundo"
