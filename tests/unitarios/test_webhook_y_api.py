import hashlib
import hmac
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from verificador_noticias.configuracion.ajustes import Ajustes
from verificador_noticias.dominio.entidades.mensajeria import (
    MensajeEntrante,
    TipoMensaje,
    TipoRetroalimentacion,
    construir_id_boton,
    interpretar_id_boton,
)
from verificador_noticias.dominio.servicios.seudonimizacion import (
    seudonimizar_identificador_mensaje,
    seudonimizar_telefono,
)
from verificador_noticias.infraestructura.whatsapp.webhook import (
    interpretar_webhook,
    verificar_firma,
)
from verificador_noticias.puntos_entrada.api.aplicacion import crear_aplicacion

SECRETO_APP = "secreto-de-la-app-de-meta"
SECRETO_SEUDONIMO = "s" * 40


def evento(*mensajes: dict) -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {"field": "messages", "value": {"messages": list(mensajes), "statuses": []}}
                ]
            }
        ],
    }


def mensaje_texto(texto: str, id_mensaje: str = "wamid.1", **extra: object) -> dict:
    return {
        "from": "51987654321",
        "id": id_mensaje,
        "timestamp": "1764700000",
        "type": "text",
        "text": {"body": texto},
        **extra,
    }


def firmar(cuerpo: bytes) -> str:
    return "sha256=" + hmac.new(SECRETO_APP.encode(), cuerpo, hashlib.sha256).hexdigest()


def test_id_de_boton_ida_y_vuelta_y_rechazo_de_formatos_invalidos() -> None:
    identificador = str(uuid.uuid4())
    boton = construir_id_boton(TipoRetroalimentacion.ERROR_ANALISIS, identificador)

    assert interpretar_id_boton(boton) == (TipoRetroalimentacion.ERROR_ANALISIS, identificador)
    for invalido in ("retro:otro:" + identificador, "retro:acerto:no-es-uuid", "", "acerto"):
        assert interpretar_id_boton(invalido) is None


def test_seudonimo_estable_por_numero_y_dependiente_del_secreto() -> None:
    assert seudonimizar_telefono("+51 987 654 321", SECRETO_SEUDONIMO) == seudonimizar_telefono(
        "51987654321", SECRETO_SEUDONIMO
    )
    assert seudonimizar_telefono("51987654321", SECRETO_SEUDONIMO) != seudonimizar_telefono(
        "51987654321", "o" * 40
    )
    assert "987" not in seudonimizar_telefono("51987654321", SECRETO_SEUDONIMO)


def test_firma_valida_invalida_o_ausente() -> None:
    cuerpo = b'{"a": 1}'

    assert verificar_firma(cuerpo, firmar(cuerpo), SECRETO_APP)
    assert not verificar_firma(cuerpo + b" ", firmar(cuerpo), SECRETO_APP)
    assert not verificar_firma(cuerpo, None, SECRETO_APP)
    assert not verificar_firma(cuerpo, "md5=abc", SECRETO_APP)
    assert not verificar_firma(cuerpo, "sha256=ñandú", SECRETO_APP)


def test_interpreta_texto_reenviado_imagen_boton_y_no_soportado() -> None:
    carga = evento(
        mensaje_texto("cadena", context={"forwarded": True, "frequently_forwarded": True}),
        {
            "from": "51987654321",
            "id": "wamid.2",
            "timestamp": "1764700000",
            "type": "image",
            "image": {"id": "m1", "caption": "mira"},
        },
        {
            "from": "51987654321",
            "id": "wamid.3",
            "timestamp": "1764700000",
            "type": "interactive",
            "interactive": {
                "type": "button_reply",
                "button_reply": {"id": "retro:acerto:x", "title": "Acertó"},
            },
        },
        {"from": "51987654321", "id": "wamid.4", "timestamp": "1764700000", "type": "sticker"},
    )

    mensajes = interpretar_webhook(carga, SECRETO_SEUDONIMO)

    assert [m.tipo for m, _ in mensajes] == [
        TipoMensaje.TEXTO,
        TipoMensaje.IMAGEN,
        TipoMensaje.RESPUESTA_BOTON,
        TipoMensaje.NO_SOPORTADO,
    ]
    assert mensajes[0][0].reenviado_muchas_veces and mensajes[0][1] == "51987654321"
    assert mensajes[1][0].id_imagen == "m1" and mensajes[1][0].texto == "mira"
    assert mensajes[2][0].id_boton == "retro:acerto:x"
    assert all("51987654321" not in m.seudonimo_usuario for m, _ in mensajes)
    # El wamid lleva el teléfono codificado: solo se conserva su seudónimo.
    assert mensajes[0][0].id_mensaje == seudonimizar_identificador_mensaje(
        "wamid.1", SECRETO_SEUDONIMO
    )
    assert all("wamid" not in m.id_mensaje for m, _ in mensajes)


def test_eventos_de_estado_o_estructura_invalida_no_producen_mensajes() -> None:
    assert interpretar_webhook(evento(), SECRETO_SEUDONIMO) == []
    assert interpretar_webhook({"entry": "no es una lista"}, SECRETO_SEUDONIMO) == []


class ColaEnMemoria:
    def __init__(self) -> None:
        self.recibidos: set[str] = set()
        self.publicados: list[tuple[MensajeEntrante, str]] = []

    async def publicar(self, mensaje: MensajeEntrante, telefono: str) -> bool:
        if mensaje.id_mensaje in self.recibidos:
            return False
        self.recibidos.add(mensaje.id_mensaje)
        self.publicados.append((mensaje, telefono))
        return True


@pytest.fixture
def cliente_api(entorno_limpio: pytest.MonkeyPatch) -> tuple[TestClient, ColaEnMemoria]:
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__CLOUD_API_SECRETO_APLICACION", SECRETO_APP)
    entorno_limpio.setenv(
        "VERIFICADOR_WHATSAPP__CLOUD_API_TOKEN_VERIFICACION", "token-verificacion"
    )
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__TAMANO_MAXIMO_CARGA_BYTES", "2048")
    entorno_limpio.setenv("VERIFICADOR_PRIVACIDAD__SECRETO_SEUDONIMIZACION", SECRETO_SEUDONIMO)
    cola = ColaEnMemoria()
    aplicacion = crear_aplicacion(Ajustes(_env_file=None), cola=cola)  # type: ignore[call-arg]
    with TestClient(aplicacion) as cliente:
        yield cliente, cola


def test_verificacion_del_webhook(cliente_api) -> None:
    cliente, _ = cliente_api
    parametros = {
        "hub.mode": "subscribe",
        "hub.verify_token": "token-verificacion",
        "hub.challenge": "1234",
    }

    assert cliente.get("/webhook/whatsapp", params=parametros).text == "1234"
    assert (
        cliente.get(
            "/webhook/whatsapp", params={**parametros, "hub.verify_token": "otro"}
        ).status_code
        == 403
    )


def test_webhook_rechaza_firma_tamano_y_json_invalidos(cliente_api) -> None:
    cliente, cola = cliente_api
    cuerpo = json.dumps(evento(mensaje_texto("hola"))).encode()

    assert (
        cliente.post(
            "/webhook/whatsapp", content=cuerpo, headers={"X-Hub-Signature-256": "sha256=00"}
        ).status_code
        == 401
    )
    grande = b"x" * 4096
    assert (
        cliente.post(
            "/webhook/whatsapp", content=grande, headers={"X-Hub-Signature-256": firmar(grande)}
        ).status_code
        == 413
    )
    roto = b"{no es json"
    assert (
        cliente.post(
            "/webhook/whatsapp", content=roto, headers={"X-Hub-Signature-256": firmar(roto)}
        ).status_code
        == 400
    )
    assert cola.publicados == []


def test_webhook_valido_encola_una_sola_vez(cliente_api) -> None:
    cliente, cola = cliente_api
    cuerpo = json.dumps(evento(mensaje_texto("El MINSA confirma toque de queda"))).encode()
    cabeceras = {"X-Hub-Signature-256": firmar(cuerpo), "Content-Type": "application/json"}

    primera = cliente.post("/webhook/whatsapp", content=cuerpo, headers=cabeceras)
    repetida = cliente.post("/webhook/whatsapp", content=cuerpo, headers=cabeceras)

    assert primera.json() == {"encolados": 1} and repetida.json() == {"encolados": 0}
    assert cola.publicados[0][1] == "51987654321"
    assert cliente.get("/salud").json() == {"estado": "ok"}


def test_api_no_arranca_sin_credenciales(entorno_limpio: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="cloud_api_secreto_aplicacion"):
        crear_aplicacion(Ajustes(_env_file=None), cola=ColaEnMemoria())  # type: ignore[call-arg]


def test_cuerpo_sin_longitud_declarada_tambien_se_limita(cliente_api) -> None:
    cliente, cola = cliente_api

    def fragmentos():
        for _ in range(10):
            yield b"x" * 1024

    respuesta = cliente.post(
        "/webhook/whatsapp", content=fragmentos(), headers={"X-Hub-Signature-256": "sha256=00"}
    )

    assert respuesta.status_code == 413 and cola.publicados == []
