"""Seudonimización de números de teléfono con HMAC-SHA256 y un secreto propio.

Sin el secreto no se puede recuperar el número ni comprobar si un número conocido está en la base
(a diferencia de un hash simple, que se revierte probando todos los números posibles). Aun así es
un dato personal vinculable (Ley N.° 29733): se protege y se elimina según la retención.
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
