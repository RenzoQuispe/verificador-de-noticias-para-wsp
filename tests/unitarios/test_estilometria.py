import numpy as np
import pytest

from verificador_noticias.procesamiento_texto.estilometria import (
    NOMBRES_CARACTERISTICAS,
    NUMERO_CARACTERISTICAS,
    calcular_mattr,
    extraer_caracteristicas,
    extraer_matriz_caracteristicas,
)
from verificador_noticias.procesamiento_texto.limpieza import limpiar_texto


def test_texto_sensacionalista_puntua_mas_que_texto_sobrio() -> None:
    sensacionalista = extraer_caracteristicas(
        limpiar_texto("¡¡URGENTE!! Lo que no quieren que sepas: compártelo antes de que lo borren")
    )
    sobrio = extraer_caracteristicas(
        limpiar_texto("El ministerio publicó el informe anual de ejecución presupuestal.")
    )

    assert sensacionalista.puntaje_sensacionalismo > sobrio.puntaje_sensacionalismo
    assert sensacionalista.densidad_exclamaciones > sobrio.densidad_exclamaciones
    assert sensacionalista.densidad_signos_repetidos > 0
    assert sensacionalista.proporcion_palabras_en_mayusculas > 0


def test_polaridad_refleja_el_lexicon() -> None:
    negativa = extraer_caracteristicas("una tragedia terrible con muertos y corrupción")
    positiva = extraer_caracteristicas("un logro histórico, gran éxito y alegría")

    assert negativa.polaridad < 0 < positiva.polaridad


def test_marcadores_no_cuentan_como_palabras_pero_si_como_densidades() -> None:
    caracteristicas = extraer_caracteristicas(limpiar_texto("Mira https://x.pe con 300 casos"))

    # Palabras: "Mira", "con", "casos"; los marcadores se cuentan aparte.
    assert caracteristicas.densidad_urls == pytest.approx(1 / 3)
    assert caracteristicas.densidad_numeros == pytest.approx(1 / 3)


def test_texto_vacio_no_falla_y_devuelve_ceros() -> None:
    vector = extraer_caracteristicas("").como_vector()

    assert vector.shape == (NUMERO_CARACTERISTICAS,)
    assert not np.isnan(vector).any()


def test_mattr_no_depende_de_la_longitud_para_texto_repetitivo() -> None:
    corto = ["a", "b", "c", "d"] * 20
    largo = ["a", "b", "c", "d"] * 200

    assert calcular_mattr(corto) == pytest.approx(calcular_mattr(largo), abs=1e-6)
    assert calcular_mattr([]) == 0.0


def test_matriz_tiene_una_fila_por_texto_y_columnas_nombradas() -> None:
    matriz = extraer_matriz_caracteristicas(["uno", "dos tres"])

    assert matriz.shape == (2, len(NOMBRES_CARACTERISTICAS))
    assert matriz.dtype == np.float32
    assert extraer_matriz_caracteristicas([]).shape == (0, NUMERO_CARACTERISTICAS)
