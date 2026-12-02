from datetime import date

import pytest

from verificador_noticias.dominio.servicios.validacion_enlaces import (
    CatalogoFuentes,
    analizar_enlace,
    distancia_edicion,
)

CATALOGO = CatalogoFuentes(
    confiabilidad_por_dominio={
        "elcomercio.pe": 1.0,
        "rpp.pe": 1.0,
        "larepublica.pe": 0.9,
        "elcomercio.com": 0.8,
    },
    verificadores=frozenset({"ojo-publico.com"}),
    no_confiables={"elruinaversal.com": "sitio satírico"},
    acortadores=frozenset({"bit.ly"}),
)
HOY = date(2026, 12, 2)


@pytest.mark.parametrize(
    ("url", "imitado"),
    [
        ("https://elcomercio-pe.com/nota", "elcomercio.pe"),
        ("https://e1comercio.pe/nota", "elcomercio.pe"),
        ("https://elcomercio.pe.noticias-hoy.com/nota", "elcomercio.pe"),
        ("https://rpp-noticias.net", "rpp.pe"),
        ("https://larepubIica.pe/nota", "larepublica.pe"),
    ],
)
def test_detecta_suplantacion(url: str, imitado: str) -> None:
    analisis = analizar_enlace(url, CATALOGO, None, None, HOY)

    assert analisis.suplanta_a == imitado
    assert not analisis.es_confiable


@pytest.mark.parametrize("url", ["https://elcomercio.pe/politica", "https://www.elcomercio.com/x"])
def test_dominios_confiables_no_generan_alertas(url: str) -> None:
    analisis = analizar_enlace(url, CATALOGO, None, None, HOY)

    assert analisis.es_confiable and analisis.suplanta_a is None and analisis.alertas == ()


def test_alertas_de_acortador_ip_satira_y_dominio_reciente() -> None:
    assert "acortado" in analizar_enlace("https://bit.ly/x", CATALOGO, None, None, HOY).alertas[0]
    alertas_ip = analizar_enlace("http://203.0.113.5/a", CATALOGO, None, None, HOY).alertas
    assert any("dirección IP" in a for a in alertas_ip) and any("http" in a for a in alertas_ip)
    satira = analizar_enlace("https://elruinaversal.com/a", CATALOGO, None, None, HOY)
    assert satira.es_satirico_o_no_confiable
    reciente = analizar_enlace(
        "https://noticias-del-dia.com", CATALOGO, date(2026, 11, 20), "rdap", HOY
    )
    assert reciente.antiguedad_dias == 12 and any("reciente" in a for a in reciente.alertas)
    assert any(
        "internacionales" in a
        for a in analizar_enlace("https://xn--rpp-xxa.pe", CATALOGO, None, None, HOY).alertas
    )


def test_distancia_de_edicion() -> None:
    assert distancia_edicion("elcomercio", "e1comercio") == 1
    assert distancia_edicion("", "abc") == 3
    assert distancia_edicion("rpp", "rpp") == 0
