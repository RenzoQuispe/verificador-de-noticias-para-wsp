"""Seudonimización de números de teléfono con HMAC-SHA256 y un secreto propio.

Sin el secreto no se puede recuperar el número ni comprobar si un número conocido está en la base
(a diferencia de un hash simple, que se revierte probando todos los números posibles). Aun así es
un dato personal vinculable (Ley N.° 29733): se protege y se elimina según la retención.

Los identificadores de mensaje de los proveedores también se seudonimizan: el "wamid" de Meta
lleva el teléfono codificado en base64 y el de WAHA incluye el chat ("51987654321@c.us").
"""

import hashlib
import hmac
import re

LONGITUD_SEUDONIMO = 32


def normalizar_telefono(telefono: str) -> str:
    return re.sub(r"\D", "", telefono)


def seudonimizar_telefono(telefono: str, secreto: str) -> str:
    digitos = normalizar_telefono(telefono)
    resumen = hmac.new(secreto.encode("utf-8"), digitos.encode("utf-8"), hashlib.sha256)
    return resumen.hexdigest()[:LONGITUD_SEUDONIMO]


PREFIJO_IDENTIFICADOR_MENSAJE = "m_"


def seudonimizar_identificador_mensaje(identificador: str, secreto: str) -> str:
    """Seudónimo estable del identificador de mensaje del proveedor (sirve para la idempotencia)."""
    # El prefijo separa este uso del de los teléfonos: el mismo texto da seudónimos distintos.
    contenido = ("mensaje:" + identificador).encode("utf-8")
    resumen = hmac.new(secreto.encode("utf-8"), contenido, hashlib.sha256)
    return PREFIJO_IDENTIFICADOR_MENSAJE + resumen.hexdigest()[:LONGITUD_SEUDONIMO]
