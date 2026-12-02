import asyncio
import json
import socket
from datetime import UTC, date, datetime

import httpx
import pytest

from verificador_noticias.dominio.entidades.verificacion import OrigenResultado
from verificador_noticias.infraestructura.busqueda_web import duckduckgo
from verificador_noticias.infraestructura.busqueda_web.antiguedad_dominios import (
    ConsultorAntiguedadEncadenado,
)
from verificador_noticias.infraestructura.busqueda_web.catalogo import (
    cargar_catalogo_fuentes,
    cargar_fuentes_rss,
)
from verificador_noticias.infraestructura.busqueda_web.extractor import ExtractorTrafilatura
from verificador_noticias.infraestructura.busqueda_web.rss import LectorRssMedios, interpretar_rss
from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import (
    ClienteHttpSeguro,
    ErrorDestinoNoPermitido,
    validar_destino,
)

RSS_EJEMPLO = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Andina</title>
<item><title>MINSA descarta toque de queda</title><link>https://andina.pe/1</link>
<description>&lt;p&gt;El ministerio <b>desmiente</b> la cadena.&lt;/p&gt;</description>
<pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""


def resolver_a(direccion: str):
    async def falso_getaddrinfo(anfitrion, puerto, **_):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (direccion, puerto))]

    return falso_getaddrinfo


@pytest.mark.parametrize(
    ("url", "mensaje"),
    [
        ("file:///etc/passwd", "esquema"),
        ("ftp://ejemplo.pe/x", "esquema"),
        ("https://ejemplo.pe:8443/x", "puerto"),
        ("http:///sin-host", "host"),
    ],
)
async def test_rechaza_esquemas_puertos_y_urls_invalidas(url: str, mensaje: str) -> None:
    with pytest.raises(ErrorDestinoNoPermitido, match=mensaje):
        await validar_destino(url)


@pytest.mark.parametrize(
    "direccion", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"]
)
async def test_rechaza_resoluciones_a_redes_internas(
    monkeypatch: pytest.MonkeyPatch, direccion: str
) -> None:
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolver_a(direccion))

    with pytest.raises(ErrorDestinoNoPermitido, match="no públicas"):
        await validar_destino("https://parece-publico.pe/")


async def test_redireccion_hacia_red_interna_es_bloqueada(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolver(anfitrion, puerto, **_):
        direccion = "10.0.0.1" if anfitrion == "interno.pe" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (direccion, puerto))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolver)
    transporte = httpx.MockTransport(
        lambda solicitud: httpx.Response(302, headers={"location": "https://interno.pe/secreto"})
    )
    cliente = ClienteHttpSeguro(transporte=transporte)

    with pytest.raises(ErrorDestinoNoPermitido, match="no públicas"):
        await cliente.obtener("https://publico.pe/")
    await cliente.cerrar()


async def test_respuesta_demasiado_grande_se_corta() -> None:
    cliente = ClienteHttpSeguro(
        transporte=httpx.MockTransport(lambda _: httpx.Response(200, content=b"x" * 5000)),
        maximo_bytes=1000,
        validar=False,
    )

    with pytest.raises(ErrorDestinoNoPermitido, match="tamaño"):
        await cliente.obtener("https://ejemplo.pe/")
    await cliente.cerrar()


def test_interpretar_rss_limpia_html_y_fecha() -> None:
    entradas = interpretar_rss(RSS_EJEMPLO, "Andina")

    assert len(entradas) == 1
    assert entradas[0].fragmento == "El ministerio desmiente la cadena."
    assert entradas[0].fecha_publicacion == datetime(2026, 12, 1, 10, tzinfo=UTC)
    assert entradas[0].origen is OrigenResultado.RSS


async def test_lector_rss_usa_cache_y_tolera_fuentes_caidas() -> None:
    llamadas = []

    def responder(solicitud: httpx.Request) -> httpx.Response:
        llamadas.append(str(solicitud.url))
        if "caida" in str(solicitud.url):
            return httpx.Response(500)
        return httpx.Response(200, content=RSS_EJEMPLO)

    from verificador_noticias.infraestructura.busqueda_web.catalogo import FuenteRss

    cliente = ClienteHttpSeguro(transporte=httpx.MockTransport(responder), validar=False)
    lector = LectorRssMedios(
        [FuenteRss("Andina", "https://andina.pe/rss"), FuenteRss("Caída", "https://caida.pe/rss")],
        cliente,
    )

    primera = await lector.obtener_entradas()
    segunda = await lector.obtener_entradas()

    assert len(primera) == 1 and segunda == primera
    assert len(llamadas) == 2
    await cliente.cerrar()


async def test_buscador_devuelve_lista_vacia_si_ddgs_falla(monkeypatch: pytest.MonkeyPatch) -> None:
    class DdgsQueFalla:
        def __init__(self, **_: object) -> None: ...

        def news(self, *_: object, **__: object) -> list[dict[str, str]]:
            raise duckduckgo.DDGSException("No results found.")

        def text(self, *_: object, **__: object) -> list[dict[str, str]]:
            raise duckduckgo.DDGSException("Ratelimit")

    monkeypatch.setattr(duckduckgo, "DDGS", DdgsQueFalla)

    assert await duckduckgo.BuscadorDuckDuckGo().buscar("consulta", 5) == []


async def test_buscador_combina_noticias_y_web(monkeypatch: pytest.MonkeyPatch) -> None:
    class DdgsSimulado:
        def __init__(self, **_: object) -> None: ...

        def news(self, *_: object, **__: object) -> list[dict[str, str]]:
            return [
                {
                    "title": "Nota",
                    "url": "https://rpp.pe/1",
                    "body": "c",
                    "source": "RPP",
                    "date": "2026-12-01T05:00:00+00:00",
                }
            ]

        def text(self, *_: object, **__: object) -> list[dict[str, str]]:
            return [{"title": "Verificación", "href": "https://chequeado.com/2", "body": "falso"}]

    monkeypatch.setattr(duckduckgo, "DDGS", DdgsSimulado)

    resultados = await duckduckgo.BuscadorDuckDuckGo().buscar("consulta", 5)

    assert [r.url for r in resultados] == ["https://rpp.pe/1", "https://chequeado.com/2"]
    assert resultados[0].fecha_publicacion is not None


async def test_extractor_solo_procesa_html() -> None:
    html = (
        "<html><body><article><p>"
        + "Texto principal de la noticia. " * 20
        + "</p></article></body></html>"
    )

    def responder(solicitud: httpx.Request) -> httpx.Response:
        if solicitud.url.path.endswith(".pdf"):
            return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
        return httpx.Response(200, text=html, headers={"content-type": "text/html; charset=utf-8"})

    cliente = ClienteHttpSeguro(transporte=httpx.MockTransport(responder), validar=False)
    extractor = ExtractorTrafilatura(cliente)

    assert "Texto principal" in (await extractor.extraer_texto("https://rpp.pe/nota") or "")
    assert await extractor.extraer_texto("https://rpp.pe/archivo.pdf") is None
    await cliente.cerrar()


async def test_antiguedad_usa_rdap_y_luego_wayback_con_cache() -> None:
    llamadas = []

    def responder(solicitud: httpx.Request) -> httpx.Response:
        url = str(solicitud.url)
        llamadas.append(url)
        if url.endswith("dns.json"):
            return httpx.Response(200, json={"services": [[["com"], ["https://rdap.ejemplo/"]]]})
        if "rdap.ejemplo" in url:
            return httpx.Response(
                200,
                json={
                    "events": [{"eventAction": "registration", "eventDate": "1996-01-11T05:00:00Z"}]
                },
            )
        return httpx.Response(200, content=json.dumps([["timestamp"], ["20090204125706"]]).encode())

    cliente = ClienteHttpSeguro(transporte=httpx.MockTransport(responder), validar=False)
    consultor = ConsultorAntiguedadEncadenado(cliente)

    assert await consultor.consultar("rpp.com") == (date(1996, 1, 11), "rdap")
    assert await consultor.consultar("elcomercio.pe") == (date(2009, 2, 4), "wayback")
    cantidad = len(llamadas)
    await consultor.consultar("elcomercio.pe")
    assert len(llamadas) == cantidad
    await cliente.cerrar()


def test_catalogo_real_es_coherente() -> None:
    catalogo = cargar_catalogo_fuentes()

    assert catalogo.verificadores <= set(catalogo.confiabilidad_por_dominio)
    assert not set(catalogo.no_confiables) & set(catalogo.confiabilidad_por_dominio)
    assert all(fuente.url.startswith("https://") for fuente in cargar_fuentes_rss())


async def test_conexion_se_fija_a_la_ip_validada_con_host_y_sni(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolver_a("93.184.216.34"))
    capturadas: list[httpx.Request] = []

    def responder(solicitud: httpx.Request) -> httpx.Response:
        capturadas.append(solicitud)
        return httpx.Response(200, content=b"ok")

    cliente = ClienteHttpSeguro(transporte=httpx.MockTransport(responder))
    respuesta = await cliente.obtener("https://medio.pe/nota")

    assert capturadas[0].url.host == "93.184.216.34"
    assert capturadas[0].headers["host"] == "medio.pe"
    assert capturadas[0].extensions["sni_hostname"] == "medio.pe"
    assert respuesta.url_final == "https://medio.pe/nota"
    await cliente.cerrar()
