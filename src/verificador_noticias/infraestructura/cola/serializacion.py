"""Conversión de `MensajeEntrante` a JSON para el stream (sin el teléfono)."""

import json
from dataclasses import asdict
from datetime import datetime

from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante, TipoMensaje


def mensaje_a_json(mensaje: MensajeEntrante) -> str:
    datos = asdict(mensaje)
    datos["tipo"] = mensaje.tipo.value
    datos["recibido_en"] = mensaje.recibido_en.isoformat()
    return json.dumps(datos, ensure_ascii=False)


def json_a_mensaje(texto: str) -> MensajeEntrante:
    datos = json.loads(texto)
    datos["tipo"] = TipoMensaje(datos["tipo"])
    datos["recibido_en"] = datetime.fromisoformat(datos["recibido_en"])
    return MensajeEntrante(**datos)
