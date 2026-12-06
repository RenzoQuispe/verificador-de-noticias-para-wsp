"""Interpretación y autenticación de los webhooks de WAHA (WhatsApp HTTP API, no oficial).

WAHA se vincula a un número como un dispositivo más de WhatsApp Web y reenvía cada mensaje como
un evento "message" firmado con HMAC-SHA512 (cabecera X-Webhook-Hmac, en hexadecimal) sobre el
cuerpo crudo. Solo se procesan chats directos: grupos, estados, canales y difusiones se descartan
para no leer conversaciones ajenas al bot. El chat del remitente ("51987654321@c.us" o "…@lid")
se devuelve aparte, solo para responder; la entidad lleva el seudónimo.
"""

import hashlib
import hmac
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante, TipoMensaje
from verificador_noticias.dominio.servicios.seudonimizacion import (
    seudonimizar_identificador_mensaje,
    seudonimizar_telefono,
)

registrador = logging.getLogger(__name__)

ALGORITMO_FIRMA = "sha512"
EVENTO_MENSAJE = "message"
# "@c.us" identifica por teléfono y "@lid" por un identificador interno de WhatsApp.
SUFIJOS_CHAT_DIRECTO = ("@c.us", "@lid")
PATRON_RUTA_ARCHIVO = re.compile(r"^/api/files/[\w.@=+-]+(?:/[\w.@=+-]+)*$")
# WhatsApp muestra "reenviado muchas veces" cuando el mensaje acumula cinco o más reenvíos.
PUNTAJE_REENVIADO_MUCHAS_VECES = 5
PROFUNDIDAD_MAXIMA_BUSQUEDA = 8
# Los mensajes citados traen su propio contexto de reenvío, que no es el del mensaje recibido.
CLAVES_IGNORADAS_BUSQUEDA = frozenset({"quotedmessage", "quoted"})
MARCA_TIEMPO_EN_MILISEGUNDOS = 10**12
# Tolerancia a la diferencia de relojes entre WAHA y la API.
ADELANTO_MAXIMO = timedelta(minutes=10)


def verificar_firma_waha(
    cuerpo: bytes, cabecera_firma: str | None, cabecera_algoritmo: str | None, secreto: str
) -> bool:
    """HMAC-SHA512 del cuerpo crudo, en hexadecimal, comparado en tiempo constante."""
    if not cabecera_firma or not cabecera_firma.isascii():
        return False
    if cabecera_algoritmo is not None and cabecera_algoritmo.strip().lower() != ALGORITMO_FIRMA:
        return False
    esperada = hmac.new(secreto.encode("utf-8"), cuerpo, hashlib.sha512).hexdigest()
    return hmac.compare_digest(esperada, cabecera_firma.strip().lower())


def ruta_archivo_valida(ruta: str) -> bool:
    """Ruta de un archivo servido por WAHA (/api/files/...), sin segmentos para subir de nivel."""
    return bool(PATRON_RUTA_ARCHIVO.match(ruta)) and ".." not in ruta.split("/")


class _Modelo(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class _Medio(_Modelo):
    url: str | None = None
    mimetype: str | None = None


class _CargaMensaje(_Modelo):
    id: str
    timestamp: float
    remitente: str = Field(alias="from")
    desde_mi: bool = Field(default=False, alias="fromMe")
    body: str | None = None
    tiene_medio: bool = Field(default=False, alias="hasMedia")
    media: _Medio | None = None
    datos_motor: dict[str, Any] | None = Field(default=None, alias="_data")


class EventoWaha(_Modelo):
    event: str = ""
    session: str = ""
    payload: dict[str, Any] | None = None


def _fecha(marca_tiempo: float) -> datetime:
    if marca_tiempo > MARCA_TIEMPO_EN_MILISEGUNDOS:
        marca_tiempo /= 1000
    return datetime.fromtimestamp(marca_tiempo, tz=UTC)


def _buscar_reenvio(datos: object, profundidad: int = 0) -> tuple[bool, int]:
    """Busca isForwarded/forwardingScore en los datos crudos del motor.

    WAHA no normaliza el reenvío y cada motor lo ubica en un lugar distinto (con mayúsculas o
    minúsculas iniciales), por eso se recorre la estructura con una profundidad acotada.
    """
    if profundidad > PROFUNDIDAD_MAXIMA_BUSQUEDA:
        return False, 0
    reenviado, puntaje = False, 0
    elementos: list[tuple[str, object]] = []
    if isinstance(datos, dict):
        elementos = [(str(clave), valor) for clave, valor in datos.items()]
    elif isinstance(datos, list):
        elementos = [("", valor) for valor in datos]
    for clave, valor in elementos:
        clave_normalizada = clave.lower()
        if clave_normalizada in CLAVES_IGNORADAS_BUSQUEDA:
            continue
        if clave_normalizada == "isforwarded" and valor is True:
            reenviado = True
        elif (
            clave_normalizada == "forwardingscore"
            and isinstance(valor, int)
            and not isinstance(valor, bool)
        ):
            puntaje = max(puntaje, valor)
        elif isinstance(valor, dict | list):
            reenviado_interno, puntaje_interno = _buscar_reenvio(valor, profundidad + 1)
            reenviado = reenviado or reenviado_interno
            puntaje = max(puntaje, puntaje_interno)
    return reenviado or puntaje > 0, puntaje


def _ruta_medio(medio: _Medio | None) -> str | None:
    if medio is None or not medio.url:
        return None
    ruta = urlsplit(medio.url).path
    return ruta if ruta_archivo_valida(ruta) else None


def _convertir(carga: _CargaMensaje, secreto_seudonimo: str) -> MensajeEntrante:
    reenviado, puntaje = _buscar_reenvio(carga.datos_motor)
    texto = carga.body or ""
    tipo = TipoMensaje.TEXTO if texto.strip() else TipoMensaje.NO_SOPORTADO
    id_imagen = None
    if carga.tiene_medio:
        tipo_medio = (carga.media.mimetype if carga.media else None) or ""
        if tipo_medio.startswith("image/"):
            tipo, id_imagen = TipoMensaje.IMAGEN, _ruta_medio(carga.media)
        else:
            tipo = TipoMensaje.NO_SOPORTADO
    return MensajeEntrante(
        id_mensaje=seudonimizar_identificador_mensaje(carga.id, secreto_seudonimo),
        seudonimo_usuario=seudonimizar_telefono(carga.remitente, secreto_seudonimo),
        tipo=tipo,
        recibido_en=_fecha(carga.timestamp),
        texto=texto,
        id_imagen=id_imagen,
        es_reenviado=reenviado,
        reenviado_muchas_veces=puntaje >= PUNTAJE_REENVIADO_MUCHAS_VECES,
    )


def interpretar_evento_waha(
    carga: object,
    secreto_seudonimo: str,
    sesion: str,
    ahora: datetime,
    antiguedad_maxima: timedelta,
) -> list[tuple[MensajeEntrante, str]]:
    """Mensaje del evento con el chat del remitente (solo para responder), o lista vacía.

    Se descartan los mensajes más antiguos que `antiguedad_maxima`: la firma de WAHA no incluye
    una marca de tiempo, y así un evento capturado no puede reenviarse después de que venza la
    marca de idempotencia.
    """
    try:
        evento = EventoWaha.model_validate(carga)
    except ValidationError:
        registrador.warning("Evento de WAHA con estructura no reconocida")
        return []
    if evento.event != EVENTO_MENSAJE or evento.session != sesion or evento.payload is None:
        return []
    try:
        mensaje = _CargaMensaje.model_validate(evento.payload)
    except ValidationError as error:
        registrador.warning("Mensaje de WAHA no reconocido: %d errores", error.error_count())
        return []
    if mensaje.desde_mi or not mensaje.remitente.endswith(SUFIJOS_CHAT_DIRECTO):
        return []
    try:
        convertido = _convertir(mensaje, secreto_seudonimo)
    except (OverflowError, OSError, ValueError):
        registrador.warning("Mensaje de WAHA con marca de tiempo no válida: se descarta")
        return []
    if ahora - convertido.recibido_en > antiguedad_maxima:
        registrador.warning("Mensaje de WAHA demasiado antiguo: se descarta")
        return []
    if convertido.recibido_en - ahora > ADELANTO_MAXIMO:
        registrador.warning("Mensaje de WAHA con fecha futura: se descarta")
        return []
    return [(convertido, mensaje.remitente)]
