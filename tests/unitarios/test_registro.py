import json
import logging

import pytest

from verificador_noticias.configuracion.registro import (
    FiltroDatosSensibles,
    FormateadorJson,
    configurar_registro,
    enmascarar_telefonos,
)


@pytest.mark.parametrize(
    "texto_original",
    [
        "Mensaje recibido de 51987654321",
        "Mensaje recibido de +51 987 654 321",
        "Remitente 51987654321@s.whatsapp.net",
        "Número 987-654-321 reportado",
        "Contacto (+51) 987.654.321",
        "Llamar al (01) 987-654-321",
    ],
)
def test_enmascara_numeros_de_telefono(texto_original: str) -> None:
    resultado = enmascarar_telefonos(texto_original)

    assert "987" not in resultado
    assert "[telefono_oculto]" in resultado


@pytest.mark.parametrize(
    "texto",
    [
        "Publicado el 12/03/2025 con 1500 contagios",
        "recuperación en→es 0.05800000000000001",
        "métrica 12.345678901",
        "evento del 2026-11-30 10:16:10",
    ],
)
def test_conserva_fechas_cifras_y_decimales(texto: str) -> None:
    assert enmascarar_telefonos(texto) == texto


def test_filtro_enmascara_argumentos_interpolados() -> None:
    registro = logging.LogRecord(
        name="prueba",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Analizando mensaje de %s",
        args=("51987654321",),
        exc_info=None,
    )

    FiltroDatosSensibles().filter(registro)

    assert registro.getMessage() == "Analizando mensaje de [telefono_oculto]"


def test_formateador_json_produce_campos_en_espanol() -> None:
    registro = logging.LogRecord(
        name="prueba",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Advertencia de prueba",
        args=None,
        exc_info=None,
    )

    evento = json.loads(FormateadorJson().format(registro))

    assert evento["nivel"] == "WARNING"
    assert evento["mensaje"] == "Advertencia de prueba"
    assert {"marca_tiempo", "registrador"} <= evento.keys()


def test_configurar_registro_es_idempotente() -> None:
    configurar_registro("DEBUG")
    configurar_registro("INFO")

    registrador_raiz = logging.getLogger()
    assert len(registrador_raiz.handlers) == 1
    assert registrador_raiz.level == logging.INFO
