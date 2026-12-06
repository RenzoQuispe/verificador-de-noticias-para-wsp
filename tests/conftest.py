"""Accesorios compartidos por todas las pruebas."""

import os
from collections.abc import Iterator

import pytest

from verificador_noticias.configuracion.ajustes import obtener_ajustes


@pytest.fixture
def entorno_limpio(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Elimina las variables VERIFICADOR_* del proceso para que cada prueba controle su entorno."""
    for nombre_variable in list(os.environ):
        if nombre_variable.startswith("VERIFICADOR_"):
            monkeypatch.delenv(nombre_variable, raising=False)
    obtener_ajustes.cache_clear()
    yield monkeypatch
    obtener_ajustes.cache_clear()
