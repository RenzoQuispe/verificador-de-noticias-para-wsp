"""Configuración del registro de eventos (logs) de la aplicación.

Incluye un filtro que enmascara números de teléfono antes de escribir cualquier línea, de modo
que los identificadores de usuarios de WhatsApp nunca queden en claro en los registros.
"""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

# Teléfonos de 9 a 15 dígitos, continuos (51987654321, JID de WhatsApp) o en grupos separados por
# espacio, guion o punto ("(+51) 987.654.321"). No se enmascaran cifras precedidas de punto o
# coma, para conservar decimales de métricas como 0.05800000000000001 en los registros.
PATRON_TELEFONO_CONTINUO = re.compile(r"(?<![\d.,])\+?\d{9,15}(?!\d)")
PATRON_TELEFONO_AGRUPADO = re.compile(
    r"(?<![\d.,])\(?\+?\d{1,4}\)?(?:[\s\-.]\(?\d{2,4}\)?){2,4}(?![\d:])"
)
MINIMO_DIGITOS_TELEFONO = 9
TEXTO_TELEFONO_ENMASCARADO = "[telefono_oculto]"

FORMATO_TEXTO = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def _reemplazar_si_es_telefono(coincidencia: re.Match[str]) -> str:
    cantidad_digitos = sum(caracter.isdigit() for caracter in coincidencia.group(0))
    if cantidad_digitos >= MINIMO_DIGITOS_TELEFONO:
        return TEXTO_TELEFONO_ENMASCARADO
    return coincidencia.group(0)


def enmascarar_telefonos(texto: str) -> str:
    texto = PATRON_TELEFONO_CONTINUO.sub(TEXTO_TELEFONO_ENMASCARADO, texto)
    return PATRON_TELEFONO_AGRUPADO.sub(_reemplazar_si_es_telefono, texto)


class FiltroDatosSensibles(logging.Filter):
    """Reescribe el mensaje ya interpolado para eliminar números de teléfono."""

    def filter(self, registro: logging.LogRecord) -> bool:
        mensaje_completo = registro.getMessage()
        registro.msg = enmascarar_telefonos(mensaje_completo)
        registro.args = None
        return True


class FormateadorJson(logging.Formatter):
    """Una línea JSON por evento, apta para agregadores de registros."""

    def format(self, registro: logging.LogRecord) -> str:
        evento: dict[str, Any] = {
            "marca_tiempo": datetime.fromtimestamp(registro.created, tz=UTC).isoformat(),
            "nivel": registro.levelname,
            "registrador": registro.name,
            "mensaje": registro.getMessage(),
        }
        if registro.exc_info:
            evento["excepcion"] = enmascarar_telefonos(self.formatException(registro.exc_info))
        return json.dumps(evento, ensure_ascii=False)


def configurar_registro(nivel: str = "INFO", formato_json: bool = False) -> None:
    """Configura el registrador raíz; es idempotente y reemplaza manejadores previos."""
    manejador = logging.StreamHandler(sys.stdout)
    manejador.addFilter(FiltroDatosSensibles())
    manejador.setFormatter(FormateadorJson() if formato_json else logging.Formatter(FORMATO_TEXTO))

    registrador_raiz = logging.getLogger()
    for manejador_previo in list(registrador_raiz.handlers):
        registrador_raiz.removeHandler(manejador_previo)
    registrador_raiz.addHandler(manejador)
    registrador_raiz.setLevel(nivel)

    # Bibliotecas de red muy verbosas en nivel INFO.
    for nombre_biblioteca in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(nombre_biblioteca).setLevel(logging.WARNING)
