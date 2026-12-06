import hashlib
import hmac
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from verificador_noticias.configuracion.ajustes import Ajustes, AjustesWhatsapp
from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante, TipoMensaje
from verificador_noticias.dominio.servicios.seudonimizacion import (
    seudonimizar_identificador_mensaje,
    seudonimizar_telefono,
)
from verificador_noticias.infraestructura.whatsapp.cliente_waha import (
    IDENTIFICADOR_SIN_DATO,
    ClienteWaha,
    ErrorTransitorioWaha,
)
from verificador_noticias.infraestructura.whatsapp.webhook_waha import (
    interpretar_evento_waha,
    ruta_archivo_valida,
    verificar_firma_waha,
)
from verificador_noticias.puntos_entrada.api.aplicacion import crear_aplicacion

SECRETO_WEBHOOK = "secreto-hmac-de-waha"
SECRETO_SEUDONIMO = "s" * 40
AHORA = datetime(2026, 12, 5, 12, tzinfo=UTC)
UN_DIA = timedelta(days=1)
CHAT = "51987654321@c.us"
AJUSTES = AjustesWhatsapp(
    proveedor="waha",
    waha_url_base="http://waha:3000/",
    waha_clave_api="clave-api-waha",
    waha_secreto_webhook=SECRETO_WEBHOOK,
)


def evento(**cambios_carga: object) -> dict:
    carga: dict[str, object] = {
        "id": f"false_{CHAT}_3EB0C767D26A1D8A",
        "timestamp": int(AHORA.timestamp()) - 5,
        "from": CHAT,
        "fromMe": False,
        "to": "51911111111@c.us",
        "body": "El MINSA confirma toque de queda en Lima desde el lunes",
        "hasMedia": False,
        "media": None,
        "_data": {},
    }
    carga.update(cambios_carga)
    return {
        "id": "evt_01jnkx",
        "timestamp": int(AHORA.timestamp() * 1000),
        "event": "message",
        "session": "default",
        "engine": "GOWS",
        "payload": carga,
    }


def interpretar(carga: dict) -> list[tuple[MensajeEntrante, str]]:
    return interpretar_evento_waha(carga, SECRETO_SEUDONIMO, "default", AHORA, UN_DIA)


def firmar(cuerpo: bytes) -> str:
    return hmac.new(SECRETO_WEBHOOK.encode(), cuerpo, hashlib.sha512).hexdigest()


def test_firma_coincide_con_el_vector_de_la_documentacion_de_waha() -> None:
    cuerpo = b'{"event":"message","session":"default","engine":"WEBJS"}'
    firma = (
        "208f8a55dde9e05519e898b10b89bf0d0b3b0fdf11fdbf09b6b90476301b98d8"
        "097c462b2b17a6ce93b6b47a136cf2e78a33a63f6752c2c1631777076153fa89"
    )

    assert verificar_firma_waha(cuerpo, firma, "sha512", "my-secret-key")
    assert verificar_firma_waha(cuerpo, firma.upper(), None, "my-secret-key")
    assert not verificar_firma_waha(cuerpo + b" ", firma, "sha512", "my-secret-key")
    assert not verificar_firma_waha(cuerpo, firma, "sha256", "my-secret-key")
    assert not verificar_firma_waha(cuerpo, None, "sha512", "my-secret-key")
    assert not verificar_firma_waha(cuerpo, "ñ" * 128, "sha512", "my-secret-key")


def test_texto_directo_se_interpreta_con_identificadores_seudonimizados() -> None:
    [(mensaje, chat)] = interpretar(evento())

    assert chat == CHAT and mensaje.tipo is TipoMensaje.TEXTO
    assert mensaje.seudonimo_usuario == seudonimizar_telefono("51987654321", SECRETO_SEUDONIMO)
    assert mensaje.id_mensaje == seudonimizar_identificador_mensaje(
        f"false_{CHAT}_3EB0C767D26A1D8A", SECRETO_SEUDONIMO
    )
    assert "987654321" not in mensaje.id_mensaje + mensaje.seudonimo_usuario
    assert mensaje.recibido_en == AHORA - timedelta(seconds=5)


def test_remitente_lid_y_marca_de_tiempo_en_milisegundos() -> None:
    [(mensaje, chat)] = interpretar(
        evento(**{"from": "123456789012345@lid", "timestamp": int(AHORA.timestamp() * 1000)})
    )

    assert chat == "123456789012345@lid" and mensaje.recibido_en == AHORA


@pytest.mark.parametrize(
    "cambios",
    [
        {"from": "120363025246125486@g.us"},
        {"from": "status@broadcast"},
        {"from": "120363204918561245@newsletter"},
        {"fromMe": True},
        {"timestamp": int((AHORA - timedelta(days=2)).timestamp())},
        {"timestamp": int((AHORA + timedelta(hours=1)).timestamp())},
        {"timestamp": 10**30},
        {"id": None},
    ],
)
def test_grupos_estados_canales_propios_antiguos_o_invalidos_se_descartan(cambios: dict) -> None:
    assert interpretar(evento(**cambios)) == []


def test_otros_eventos_sesiones_o_estructuras_se_descartan() -> None:
    assert interpretar({**evento(), "event": "message.any"}) == []
    assert interpretar({**evento(), "session": "otra"}) == []
    assert interpretar({**evento(), "payload": None}) == []
    assert interpretar(["no", "es", "un", "objeto"]) == []  # type: ignore[arg-type]


def test_imagen_conserva_solo_la_ruta_valida_y_otros_medios_no_se_soportan() -> None:
    ruta = f"/api/files/default/false_{CHAT}_3EB0.jpeg"
    [(imagen, _)] = interpretar(
        evento(
            body="mira esto",
            hasMedia=True,
            media={"url": f"http://otro-servidor:9999{ruta}", "mimetype": "image/jpeg"},
        )
    )
    [(salto, _)] = interpretar(
        evento(
            hasMedia=True,
            media={"url": "http://waha:3000/api/files/../../etc/passwd", "mimetype": "image/png"},
        )
    )
    [(audio, _)] = interpretar(
        evento(body="", hasMedia=True, media={"url": None, "mimetype": "audio/ogg"})
    )
    [(vacio, _)] = interpretar(evento(body=None))

    assert imagen.tipo is TipoMensaje.IMAGEN and imagen.id_imagen == ruta
    assert imagen.texto == "mira esto"
    assert salto.tipo is TipoMensaje.IMAGEN and salto.id_imagen is None
    assert audio.tipo is TipoMensaje.NO_SOPORTADO and vacio.tipo is TipoMensaje.NO_SOPORTADO
    assert not ruta_archivo_valida("/api/sessions/default") and ruta_archivo_valida(ruta)


def test_reenvio_se_detecta_en_los_datos_del_motor_sin_contar_mensajes_citados() -> None:
    [(simple, _)] = interpretar(evento(_data={"Info": {"IsForwarded": True}}))
    [(muchas, _)] = interpretar(
        evento(_data={"message": {"extendedTextMessage": {"contextInfo": {"forwardingScore": 6}}}})
    )
    [(citado, _)] = interpretar(
        evento(_data={"contextInfo": {"quotedMessage": {"contextInfo": {"forwardingScore": 9}}}})
    )

    assert simple.es_reenviado and not simple.reenviado_muchas_veces
    assert muchas.es_reenviado and muchas.reenviado_muchas_veces
    assert not citado.es_reenviado


def crear_cliente(responder) -> tuple[ClienteWaha, list[httpx.Request]]:
    solicitudes: list[httpx.Request] = []

    def registrar(solicitud: httpx.Request) -> httpx.Response:
        solicitudes.append(solicitud)
        return responder(solicitud)

    return ClienteWaha(AJUSTES, transporte=httpx.MockTransport(registrar)), solicitudes


async def test_envio_de_texto_y_pregunta_sin_botones() -> None:
    cliente, solicitudes = crear_cliente(
        lambda _: httpx.Response(201, json={"id": "true_51987654321@c.us_ABC"})
    )

    assert await cliente.enviar_texto(CHAT, "x" * 5000) == "true_51987654321@c.us_ABC"
    await cliente.enviar_botones(CHAT, "¿Fue correcto? Responde 1, 2 o 3", [("retro:a", "A")])

    assert str(solicitudes[0].url) == "http://waha:3000/api/sendText"
    assert solicitudes[0].headers["x-api-key"] == "clave-api-waha"
    cuerpo = json.loads(solicitudes[0].content)
    assert cuerpo["session"] == "default" and cuerpo["chatId"] == CHAT
    assert len(cuerpo["text"]) == 4096 and cuerpo["linkPreview"] is False
    assert json.loads(solicitudes[1].content)["text"] == "¿Fue correcto? Responde 1, 2 o 3"
    await cliente.cerrar()


@pytest.mark.parametrize(
    ("respuesta", "esperado"),
    [
        ({"id": {"_serialized": "true_x_1", "fromMe": True}}, "true_x_1"),
        ({"key": {"id": "3EB0"}}, "3EB0"),
        ({"otro": 1}, IDENTIFICADOR_SIN_DATO),
        (["lista"], IDENTIFICADOR_SIN_DATO),
    ],
)
async def test_identificador_del_envio_segun_el_motor(respuesta: object, esperado: str) -> None:
    cliente, _ = crear_cliente(lambda _: httpx.Response(201, json=respuesta))

    assert await cliente.enviar_texto(CHAT, "hola") == esperado
    await cliente.cerrar()


async def test_errores_definitivos_devuelven_none_y_transitorios_se_propagan() -> None:
    definitivo, _ = crear_cliente(lambda _: httpx.Response(400, json={"message": "chatId"}))
    assert await definitivo.enviar_texto(CHAT, "hola") is None
    redireccion, _ = crear_cliente(
        lambda _: httpx.Response(302, headers={"Location": "http://otro/"})
    )
    assert await redireccion.enviar_texto(CHAT, "hola") is None
    await redireccion.cerrar()
    for codigo in (422, 429, 503):
        transitorio, _ = crear_cliente(lambda _, codigo=codigo: httpx.Response(codigo))
        with pytest.raises(httpx.HTTPStatusError):
            await transitorio.enviar_texto(CHAT, "hola")
        await transitorio.cerrar()
    await definitivo.cerrar()


async def test_descarga_de_imagen_solo_desde_la_base_configurada_y_con_limite() -> None:
    ruta = "/api/files/default/foto.jpeg"

    def responder(solicitud: httpx.Request) -> httpx.Response:
        if solicitud.url.path == ruta:
            return httpx.Response(200, content=b"imagen")
        if solicitud.url.path.endswith("grande.jpeg"):
            return httpx.Response(200, content=b"x" * (5 * 1024 * 1024 + 1))
        if solicitud.url.path.endswith("ocupado.jpeg"):
            return httpx.Response(503)
        if solicitud.url.path.endswith("caido.jpeg"):
            raise httpx.ConnectError("sin conexión")
        return httpx.Response(404)

    cliente, solicitudes = crear_cliente(responder)

    assert await cliente.descargar_imagen(ruta) == b"imagen"
    assert str(solicitudes[0].url) == f"http://waha:3000{ruta}"
    assert solicitudes[0].headers["x-api-key"] == "clave-api-waha"
    assert await cliente.descargar_imagen("/api/files/default/grande.jpeg") is None
    assert await cliente.descargar_imagen("/api/files/default/borrada.jpeg") is None
    for transitoria in ("ocupado.jpeg", "caido.jpeg"):
        with pytest.raises(ErrorTransitorioWaha):
            await cliente.descargar_imagen(f"/api/files/default/{transitoria}")
    enviadas = len(solicitudes)
    for invalida in ("http://atacante/api/files/x.jpeg", "/api/files/../sessions", "/api/sendText"):
        assert await cliente.descargar_imagen(invalida) is None
    assert len(solicitudes) == enviadas
    await cliente.cerrar()


class ColaEnMemoria:
    def __init__(self) -> None:
        self.publicados: list[tuple[MensajeEntrante, str]] = []

    async def publicar(self, mensaje: MensajeEntrante, telefono: str) -> bool:
        if any(m.id_mensaje == mensaje.id_mensaje for m, _ in self.publicados):
            return False
        self.publicados.append((mensaje, telefono))
        return True


@pytest.fixture
def cliente_api_waha(entorno_limpio: pytest.MonkeyPatch):
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__PROVEEDOR", "waha")
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__WAHA_SECRETO_WEBHOOK", SECRETO_WEBHOOK)
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__WAHA_CLAVE_API", "clave-api-waha")
    entorno_limpio.setenv("VERIFICADOR_PRIVACIDAD__SECRETO_SEUDONIMIZACION", SECRETO_SEUDONIMO)
    cola = ColaEnMemoria()
    aplicacion = crear_aplicacion(
        Ajustes(_env_file=None),  # type: ignore[call-arg]
        cola=cola,
        reloj=lambda: AHORA,
    )
    with TestClient(aplicacion) as cliente:
        yield cliente, cola


def test_webhook_waha_firmado_encola_una_vez_y_rechaza_firmas_invalidas(cliente_api_waha) -> None:
    cliente, cola = cliente_api_waha
    cuerpo = json.dumps(evento()).encode()
    cabeceras = {"X-Webhook-Hmac": firmar(cuerpo), "X-Webhook-Hmac-Algorithm": "sha512"}

    primera = cliente.post("/webhook/waha", content=cuerpo, headers=cabeceras)
    repetida = cliente.post("/webhook/waha", content=cuerpo, headers=cabeceras)
    sin_firma = cliente.post("/webhook/waha", content=cuerpo)
    alterada = cliente.post("/webhook/waha", content=cuerpo + b" ", headers=cabeceras)

    assert primera.json() == {"encolados": 1} and repetida.json() == {"encolados": 0}
    assert sin_firma.status_code == 401 and alterada.status_code == 401
    assert cola.publicados[0][1] == CHAT
    # Con WAHA no se exponen las rutas de Meta.
    assert cliente.post("/webhook/whatsapp", content=cuerpo).status_code in (404, 405)


def test_api_waha_exige_su_secreto_de_webhook(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__PROVEEDOR", "waha")

    with pytest.raises(RuntimeError, match="waha_secreto_webhook"):
        crear_aplicacion(Ajustes(_env_file=None), cola=ColaEnMemoria())  # type: ignore[call-arg]


def test_credenciales_faltantes_dependen_del_proveedor() -> None:
    assert AjustesWhatsapp(proveedor="waha").credenciales_faltantes() == [
        "waha_clave_api",
        "waha_secreto_webhook",
    ]
    assert AJUSTES.credenciales_faltantes() == []
    assert "waha_clave_api" not in AjustesWhatsapp().credenciales_faltantes()
