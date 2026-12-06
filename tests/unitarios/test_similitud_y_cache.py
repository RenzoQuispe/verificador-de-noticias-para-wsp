from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from verificador_noticias.dominio.entidades.verificacion import CategoriaVeredicto
from verificador_noticias.dominio.servicios.politica_cache import calcular_vigencia, es_reutilizable
from verificador_noticias.procesamiento_texto.representacion_cache import (
    DIMENSION_VECTOR,
    vectorizar_para_cache,
)
from verificador_noticias.procesamiento_texto.similitud import (
    calcular_contencion,
    calcular_huella_texto,
    similitud_coseno_palabras,
)

CADENA = (
    "Cadena urgente: el MTC anuncia que desde el lunes se prohíbe circular en mototaxi en todo "
    "Lima y Callao. Las multas serán de 1200 soles y el retiro del vehículo."
)


def test_huella_ignora_formato_pero_distingue_contenido() -> None:
    assert calcular_huella_texto(CADENA) == calcular_huella_texto(CADENA.upper())
    assert calcular_huella_texto(CADENA) != calcular_huella_texto(CADENA + " Otra frase.")


def test_contencion_es_asimetrica_y_tolera_recortes() -> None:
    recorte = "el MTC anuncia que desde el lunes se prohíbe circular en mototaxi"

    assert calcular_contencion(recorte, CADENA) == pytest.approx(1.0)
    assert calcular_contencion(CADENA, recorte) < 0.6
    assert calcular_contencion("", CADENA) == 0.0


def test_coseno_ignora_palabras_indicadas() -> None:
    assert similitud_coseno_palabras("el gato y el perro", "el perro") > 0
    assert similitud_coseno_palabras("el de la", "el de la", frozenset({"el", "de", "la"})) == 0.0


def test_vector_de_cache_normalizado_y_robusto_a_perturbaciones() -> None:
    original = vectorizar_para_cache(CADENA)
    reenviado = vectorizar_para_cache("😡 reenviado: " + CADENA.lower()[:150] + " 🙏")
    distinta = vectorizar_para_cache(
        "El Congreso aprobó el presupuesto de educación para el próximo año"
    )

    assert original.shape == (DIMENSION_VECTOR,)
    assert np.linalg.norm(original) == pytest.approx(1.0, abs=1e-5)
    assert float(original @ reenviado) > 0.85 > float(original @ distinta)


def test_vigencia_depende_del_veredicto() -> None:
    ahora = datetime(2026, 12, 2, tzinfo=UTC)

    assert calcular_vigencia(CategoriaVeredicto.PROBABLEMENTE_FALSA, ahora) == ahora + timedelta(
        days=30
    )
    assert calcular_vigencia(CategoriaVeredicto.NO_CONCLUYENTE, ahora) < ahora + timedelta(days=1)
    # Sin cobertura en internet el veredicto solo se apoya en los modelos: caduca pronto.
    assert calcular_vigencia(
        CategoriaVeredicto.PROBABLEMENTE_FALSA, ahora, con_cobertura=False
    ) == ahora + timedelta(hours=12)


@pytest.mark.parametrize(
    ("similitud", "contencion", "esperado"),
    [(0.95, 0.8, True), (0.95, 0.3, False), (0.7, 0.9, False)],
)
def test_reutilizacion_exige_vector_y_contencion(
    similitud: float, contencion: float, esperado: bool
) -> None:
    assert es_reutilizable(similitud, contencion, 0.85, 0.5) is esperado
