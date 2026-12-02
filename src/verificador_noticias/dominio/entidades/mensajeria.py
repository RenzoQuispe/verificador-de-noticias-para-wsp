"""Entidades de la conversación con el usuario por WhatsApp."""

import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class TipoMensaje(StrEnum):
    TEXTO = "texto"
    IMAGEN = "imagen"
    RESPUESTA_BOTON = "respuesta_boton"
    NO_SOPORTADO = "no_soportado"


class TipoRetroalimentacion(StrEnum):
    ACERTO = "acerto"
    ERROR_ANALISIS = "error_analisis"
    FALTA_CONTEXTO = "falta_contexto"


# Títulos de los botones: WhatsApp admite hasta 20 caracteres por título.
TITULOS_RETROALIMENTACION = {
    TipoRetroalimentacion.ACERTO: "Acertó",
    TipoRetroalimentacion.ERROR_ANALISIS: "Error de análisis",
    TipoRetroalimentacion.FALTA_CONTEXTO: "Falta contexto",
}
# Alternativa numérica cuando el usuario responde con texto en lugar de pulsar un botón.
RETROALIMENTACION_POR_NUMERO = {
    "1": TipoRetroalimentacion.ACERTO,
    "2": TipoRetroalimentacion.ERROR_ANALISIS,
    "3": TipoRetroalimentacion.FALTA_CONTEXTO,
}
PATRON_ID_BOTON = re.compile(r"^retro:(acerto|error_analisis|falta_contexto):([0-9a-f-]{36})$")


def construir_id_boton(tipo: TipoRetroalimentacion, identificador_analisis: str) -> str:
    return f"retro:{tipo.value}:{identificador_analisis}"


def interpretar_id_boton(id_boton: str) -> tuple[TipoRetroalimentacion, str] | None:
    """Tipo e identificador del análisis si el formato es válido; si no, None."""
    coincidencia = PATRON_ID_BOTON.match(id_boton.strip())
    if coincidencia is None:
        return None
    try:
        identificador = str(uuid.UUID(coincidencia.group(2)))
    except ValueError:
        return None
    return TipoRetroalimentacion(coincidencia.group(1)), identificador


@dataclass(frozen=True)
class MensajeEntrante:
    """Mensaje recibido. El teléfono no forma parte de la entidad: viaja aparte, con caducidad,
    solo para poder responder; lo que se persiste es el seudónimo."""

    id_mensaje: str
    seudonimo_usuario: str
    tipo: TipoMensaje
    recibido_en: datetime
    texto: str = ""
    id_imagen: str | None = None
    es_reenviado: bool = False
    reenviado_muchas_veces: bool = False
    id_boton: str | None = None
