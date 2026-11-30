import numpy as np
import pandas as pd
import pytest

from verificador_noticias.entrenamiento.evaluacion.comparacion import (
    calcular_brechas_transferencia,
    construir_tabla_comparativa,
)
from verificador_noticias.entrenamiento.evaluacion.metricas import (
    calcular_curva_confiabilidad,
    calcular_ece,
    calcular_metricas_clasificacion,
    elegir_umbral_por_f1,
    f1_macro,
    intervalo_bootstrap,
)
from verificador_noticias.entrenamiento.evaluacion.predicciones import (
    MetadatosModelo,
    cargar_modelo_evaluado,
    guardar_metadatos_modelo,
    guardar_predicciones,
)


def test_ece_es_cero_con_calibracion_perfecta_y_alto_con_sobreconfianza() -> None:
    # 10 predicciones con confianza 0.8, de las que aciertan exactamente 8.
    etiquetas = np.array([1] * 8 + [0] * 2)
    probabilidades = np.full(10, 0.8)
    assert calcular_ece(etiquetas, probabilidades) == pytest.approx(0.0, abs=1e-9)

    sobreconfiado = np.full(10, 0.99)
    assert calcular_ece(etiquetas, sobreconfiado) == pytest.approx(0.99 - 0.8, abs=1e-9)


def test_ece_incluye_confianza_uno_y_conjunto_vacio() -> None:
    assert calcular_ece(np.array([1, 0]), np.array([1.0, 0.0])) == pytest.approx(0.0)
    assert calcular_ece(np.array([]), np.array([])) == 0.0


def test_metricas_clasificacion_y_matriz_de_confusion() -> None:
    etiquetas = np.array([0, 0, 1, 1])
    probabilidades = np.array([0.1, 0.7, 0.8, 0.4])

    metricas = calcular_metricas_clasificacion(etiquetas, probabilidades)

    assert metricas["matriz_confusion"] == [[1, 1], [1, 1]]
    assert metricas["exactitud"] == pytest.approx(0.5)
    assert metricas["f1_macro"] == pytest.approx(0.5)
    assert 0.0 <= metricas["roc_auc"] <= 1.0


def test_umbral_elegido_separa_las_clases() -> None:
    etiquetas = np.array([0, 0, 0, 1, 1, 1])
    probabilidades = np.array([0.1, 0.2, 0.25, 0.3, 0.35, 0.4])

    umbral = elegir_umbral_por_f1(etiquetas, probabilidades)

    assert 0.25 < umbral <= 0.3
    assert f1_macro(etiquetas, probabilidades, umbral) == pytest.approx(1.0)


def test_intervalo_bootstrap_contiene_la_estimacion_y_es_reproducible() -> None:
    generador = np.random.default_rng(0)
    etiquetas = generador.integers(0, 2, 200)
    probabilidades = np.clip(etiquetas * 0.6 + generador.random(200) * 0.4, 0, 1)

    inferior, superior = intervalo_bootstrap(
        etiquetas, probabilidades, f1_macro, semilla=1, repeticiones=200
    )

    assert inferior <= f1_macro(etiquetas, probabilidades) <= superior
    assert (inferior, superior) == intervalo_bootstrap(
        etiquetas, probabilidades, f1_macro, semilla=1, repeticiones=200
    )


def test_curva_confiabilidad_cuenta_todos_los_ejemplos() -> None:
    puntos = calcular_curva_confiabilidad(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.6, 0.55]))

    assert sum(punto["cantidad"] for punto in puntos) == 4


def _guardar_modelo_ficticio(directorio, nombre, familia, probabilidades):
    etiquetas = [0, 0, 1, 1]
    guardar_predicciones(
        directorio / nombre, "prueba_fakedes", ["a", "b", "c", "d"], etiquetas, probabilidades
    )
    guardar_metadatos_modelo(directorio / nombre, MetadatosModelo(nombre, familia, "es", 0.5))


def test_tabla_comparativa_y_brecha_de_transferencia(tmp_path) -> None:
    _guardar_modelo_ficticio(tmp_path, "rama_b_espanol", "rama_b", [0.1, 0.2, 0.8, 0.9])
    _guardar_modelo_ficticio(tmp_path, "rama_b_cero_disparo", "rama_b", [0.6, 0.2, 0.8, 0.4])

    tabla = construir_tabla_comparativa(tmp_path, semilla=0)
    brechas = calcular_brechas_transferencia(tabla)

    assert set(tabla["modelo"]) == {"rama_b_espanol", "rama_b_cero_disparo"}
    assert brechas.loc[0, "f1_adaptacion_espanol"] == pytest.approx(1.0)
    assert brechas.loc[0, "brecha_transferencia"] == pytest.approx(0.5)
    metadatos, predicciones = cargar_modelo_evaluado(tmp_path / "rama_b_espanol")
    assert metadatos.familia == "rama_b"
    assert isinstance(predicciones["prueba_fakedes"], pd.DataFrame)
