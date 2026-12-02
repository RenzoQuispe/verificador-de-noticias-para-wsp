import json

import httpx
import pytest

from verificador_noticias.configuracion.ajustes import AjustesWhatsapp
from verificador_noticias.infraestructura.whatsapp.cloud_api import ClienteCloudApi

AJUSTES = AjustesWhatsapp(
    cloud_api_token_acceso="token-secreto",
    cloud_api_id_numero_telefono="123",
    cloud_api_version_graph="v23.0",
)


async def test_envia_texto_y_botones_con_formato_de_meta() -> None:
    solicitudes: list[httpx.Request] = []

    def responder(solicitud: httpx.Request) -> httpx.Response:
        solicitudes.append(solicitud)
        return httpx.Response(200, json={"messages": [{"id": "wamid.ABC"}]})

    cliente = ClienteCloudApi(AJUSTES, transporte=httpx.MockTransport(responder))
    assert await cliente.enviar_texto("519", "hola") == "wamid.ABC"
    await cliente.enviar_botones(
        "519",
        "¿Útil?",
        [("a", "Un título demasiado largo para WhatsApp"), ("b", "B"), ("c", "C"), ("d", "D")],
    )

    assert str(solicitudes[0].url) == "https://graph.facebook.com/v23.0/123/messages"
    assert solicitudes[0].headers["authorization"] == "Bearer token-secreto"
    botones = json.loads(solicitudes[1].content)["interactive"]["action"]["buttons"]
    assert len(botones) == 3 and len(botones[0]["reply"]["title"]) == 20
    await cliente.cerrar()


async def test_errores_4xx_devuelven_none_y_5xx_se_propagan() -> None:
    cliente_4xx = ClienteCloudApi(
        AJUSTES,
        transporte=httpx.MockTransport(
            lambda _: httpx.Response(
                400, json={"error": {"code": 131030, "message": "no permitido"}}
            )
        ),
    )
    assert await cliente_4xx.enviar_texto("519", "hola") is None
    cliente_5xx = ClienteCloudApi(
        AJUSTES, transporte=httpx.MockTransport(lambda _: httpx.Response(503))
    )
    with pytest.raises(httpx.HTTPStatusError):
        await cliente_5xx.enviar_texto("519", "hola")
    await cliente_4xx.cerrar()
    await cliente_5xx.cerrar()


async def test_descarga_de_imagen_en_dos_pasos_con_limite() -> None:
    def responder(solicitud: httpx.Request) -> httpx.Response:
        if solicitud.url.path.endswith("/media-1"):
            return httpx.Response(
                200, json={"url": "https://lookaside.fbsbx.com/archivo", "file_size": 10}
            )
        if solicitud.url.path.endswith("/media-grande"):
            return httpx.Response(
                200, json={"url": "https://lookaside.fbsbx.com/x", "file_size": 50_000_000}
            )
        return httpx.Response(200, content=b"bytes-de-imagen")

    cliente = ClienteCloudApi(AJUSTES, transporte=httpx.MockTransport(responder))
    assert await cliente.descargar_imagen("media-1") == b"bytes-de-imagen"
    assert await cliente.descargar_imagen("media-grande") is None
    await cliente.cerrar()


@pytest.mark.parametrize(
    ("url", "permitida"),
    [
        ("https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=1", True),
        ("http://lookaside.fbsbx.com/x", False),
        ("https://fbsbx.com.atacante.pe/x", False),
        ("https://atacante.pe/lookaside.fbsbx.com", False),
    ],
)
def test_solo_urls_de_meta_reciben_el_token(url: str, permitida: bool) -> None:
    from verificador_noticias.infraestructura.whatsapp.cloud_api import es_url_de_meta

    assert es_url_de_meta(url) is permitida


async def test_imagen_con_url_ajena_no_se_descarga() -> None:
    solicitudes: list[str] = []

    def responder(solicitud: httpx.Request) -> httpx.Response:
        solicitudes.append(str(solicitud.url))
        return httpx.Response(200, json={"url": "https://atacante.pe/robar-token", "file_size": 10})

    cliente = ClienteCloudApi(AJUSTES, transporte=httpx.MockTransport(responder))
    assert await cliente.descargar_imagen("media-1") is None
    assert not any("atacante" in url for url in solicitudes)
    await cliente.cerrar()
