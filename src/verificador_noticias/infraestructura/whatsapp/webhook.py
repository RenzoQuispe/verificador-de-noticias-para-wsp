"""Interpretación y autenticación de los webhooks de WhatsApp Cloud API.

Estructura del evento: entry[].changes[].value.messages[]. Los eventos de estado (entregado,
leído) llegan en value.statuses y se ignoran. Cada mensaje se convierte en una entidad del
dominio con el teléfono y el identificador del mensaje ya seudonimizados (el "wamid" lleva el
teléfono codificado); el número real se devuelve aparte solo para responder.
"""

import hashlib
import hmac
import logging
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante, TipoMensaje
from verificador_noticias.dominio.servicios.seudonimizacion import (
    seudonimizar_identificador_mensaje,
    seudonimizar_telefono,
)

registrador = logging.getLogger(__name__)
PREFIJO_FIRMA = "sha256="


def verificar_firma(cuerpo: bytes, cabecera_firma: str | None, secreto_aplicacion: str) -> bool:
    """HMAC-SHA256 del cuerpo crudo con el secreto de la app, comparado en tiempo constante."""
    if (
        not cabecera_firma
        or not cabecera_firma.isascii()
        or not cabecera_firma.startswith(PREFIJO_FIRMA)
    ):
        return False
    esperada = hmac.new(secreto_aplicacion.encode("utf-8"), cuerpo, hashlib.sha256).hexdigest()
    return hmac.compare_digest(esperada, cabecera_firma.removeprefix(PREFIJO_FIRMA))


class _Modelo(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class _Texto(_Modelo):
    body: str = ""


class _Imagen(_Modelo):
    id: str
    caption: str = ""


class _RespuestaBoton(_Modelo):
    id: str
    title: str = ""


class _Interactivo(_Modelo):
    type: str
    button_reply: _RespuestaBoton | None = None


class _Contexto(_Modelo):
    forwarded: bool = False
    frequently_forwarded: bool = False


class _Mensaje(_Modelo):
    remitente: str = Field(alias="from")
    id: str
    timestamp: str
    type: str
    text: _Texto | None = None
    image: _Imagen | None = None
    interactive: _Interactivo | None = None
    context: _Contexto | None = None


class _Valor(_Modelo):
    messages: list[_Mensaje] = []


class _Cambio(_Modelo):
    field: str = ""
    value: _Valor


class _Entrada(_Modelo):
    changes: list[_Cambio] = []


class EventoWebhook(_Modelo):
    object: str = ""
    entry: list[_Entrada] = []


def _fecha(marca_tiempo: str) -> datetime:
    try:
        return datetime.fromtimestamp(int(marca_tiempo), tz=UTC)
    except ValueError:
        return datetime.now(UTC)


def _convertir(mensaje: _Mensaje, secreto_seudonimo: str) -> MensajeEntrante:
    contexto = mensaje.context or _Contexto()

    def crear(
        tipo: TipoMensaje,
        texto: str = "",
        id_imagen: str | None = None,
        id_boton: str | None = None,
    ) -> MensajeEntrante:
        return MensajeEntrante(
            id_mensaje=seudonimizar_identificador_mensaje(mensaje.id, secreto_seudonimo),
            seudonimo_usuario=seudonimizar_telefono(mensaje.remitente, secreto_seudonimo),
            tipo=tipo,
            recibido_en=_fecha(mensaje.timestamp),
            texto=texto,
            id_imagen=id_imagen,
            es_reenviado=contexto.forwarded or contexto.frequently_forwarded,
            reenviado_muchas_veces=contexto.frequently_forwarded,
            id_boton=id_boton,
        )

    if mensaje.type == "text" and mensaje.text is not None:
        return crear(TipoMensaje.TEXTO, texto=mensaje.text.body)
    if mensaje.type == "image" and mensaje.image is not None:
        return crear(TipoMensaje.IMAGEN, texto=mensaje.image.caption, id_imagen=mensaje.image.id)
    interactivo = mensaje.interactive
    if mensaje.type == "interactive" and interactivo and interactivo.button_reply:
        return crear(TipoMensaje.RESPUESTA_BOTON, id_boton=interactivo.button_reply.id)
    return crear(TipoMensaje.NO_SOPORTADO)


def interpretar_webhook(
    carga: dict[str, object], secreto_seudonimo: str
) -> list[tuple[MensajeEntrante, str]]:
    """Mensajes del evento con el teléfono del remitente (solo para responder)."""
    try:
        evento = EventoWebhook.model_validate(carga)
    except ValidationError as error:
        registrador.warning("Webhook con estructura no reconocida: %d errores", error.error_count())
        return []
    return [
        (_convertir(mensaje, secreto_seudonimo), mensaje.remitente)
        for entrada in evento.entry
        for cambio in entrada.changes
        for mensaje in cambio.value.messages
    ]
