import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verificador_noticias.entrenamiento.gatekeeper import (
    FuentesGatekeeper,
    balancear_por_longitud,
    calcular_pesos_por_origen,
    cargar_mensajes_control,
    cargar_plantillas,
    construir_conjunto_gatekeeper,
    entrenar_gatekeeper,
    expandir_plantilla,
    muestrear_ponderado_sin_reemplazo,
)
from verificador_noticias.inferencia.gatekeeper import (
    ClasificadorGatekeeper,
    DecisionGatekeeper,
    decidir,
)


def test_expandir_plantilla_rellena_huecos_sin_repetir() -> None:
    textos = expandir_plantilla(
        "{institucion} anunció algo en {lugar}",
        {"institucion": ["el MINSA", "la ONPE"], "lugar": ["Lima", "Cusco"]},
        random.Random(0),
        cantidad=10,
    )

    assert len(textos) == len(set(textos)) == 4
    assert all("{" not in texto for texto in textos)


@pytest.mark.parametrize(
    ("probabilidad", "contiene_enlace", "esperado"),
    [
        (0.9, False, DecisionGatekeeper.VERIFICABLE),
        (0.1, False, DecisionGatekeeper.NO_VERIFICABLE),
        (0.5, False, DecisionGatekeeper.INCIERTO),
        (0.1, True, DecisionGatekeeper.INCIERTO),
        (0.9, True, DecisionGatekeeper.VERIFICABLE),
    ],
)
def test_decision_con_tres_salidas(
    probabilidad: float, contiene_enlace: bool, esperado: DecisionGatekeeper
) -> None:
    assert decidir(probabilidad, contiene_enlace, 0.6, 0.4).decision is esperado


def test_umbrales_invalidos_son_rechazados() -> None:
    with pytest.raises(ValueError, match="umbrales"):
        ClasificadorGatekeeper(pipeline=None, umbral_verificable=0.3, umbral_no_verificable=0.7)  # type: ignore[arg-type]


def test_pesos_por_origen_igualan_la_contribucion_de_cada_fuente() -> None:
    conjunto = pd.DataFrame({"etiqueta": [1, 1, 1, 0, 0], "origen": ["a", "a", "b", "c", "d"]})

    pesos = calcular_pesos_por_origen(conjunto)

    assert pesos[:2].sum() == pytest.approx(pesos[2])
    assert pesos[:3].sum() == pytest.approx(pesos[3:].sum())
    assert pesos.sum() == pytest.approx(len(conjunto))


def test_balanceo_iguala_clases_en_cada_rango_de_longitud() -> None:
    conjunto = pd.DataFrame(
        {
            "texto": ["uno dos"] * 10
            + ["tres cuatro"] * 4
            + [" ".join(["x"] * 20)] * 6
            + [" ".join(["y"] * 20)] * 6,
            "etiqueta": [1] * 10 + [0] * 4 + [1] * 6 + [0] * 6,
            "origen": ["p"] * 10 + ["n"] * 4 + ["p2"] * 6 + ["n2"] * 6,
            "grupo": [str(indice) for indice in range(26)],
        }
    )

    balanceado = balancear_por_longitud(conjunto, semilla=0)

    assert balanceado["etiqueta"].value_counts().to_dict() == {1: 10, 0: 10}


def test_muestreo_ponderado_favorece_pesos_altos_y_no_repite() -> None:
    pesos = np.array([1.0] * 99 + [1000.0])
    seleccion = muestrear_ponderado_sin_reemplazo(pesos, 5, np.random.default_rng(0))

    assert len(set(seleccion.tolist())) == 5
    assert 99 in seleccion


@pytest.fixture(scope="module")
def clasificador_entrenado() -> ClasificadorGatekeeper:
    fuentes = FuentesGatekeeper(
        titulares_corpus=[
            (f"d{i}", f"El gobierno anunció la medida número {i} para Lima") for i in range(60)
        ],
        cuerpos_corpus=[
            (f"d{i}", f"El ministerio confirmó {i} casos en Arequipa. Más detalles luego.")
            for i in range(60)
        ],
        oraciones_news_commentary_es=[
            f"La inflación en Perú subió {i} puntos el año pasado." for i in range(80)
        ],
        oraciones_tatoeba_es=[f"Me gusta mucho el café número {i}." for i in range(300)],
    )
    conjunto = construir_conjunto_gatekeeper(
        fuentes, cargar_plantillas(), semilla=0, ejemplos_por_plantilla=5
    )
    return entrenar_gatekeeper(conjunto, semilla=0).clasificador


def test_gatekeeper_entrenado_reporta_metricas_y_reglas(
    clasificador_entrenado: ClasificadorGatekeeper,
) -> None:
    metricas = clasificador_entrenado.metadatos["metricas"]

    assert 0.0 <= metricas["control_f1_macro"] <= 1.0
    assert "validacion_grupos_f1_macro" in metricas
    assert clasificador_entrenado.clasificar("😂😂👍").decision is DecisionGatekeeper.NO_VERIFICABLE
    assert (
        clasificador_entrenado.clasificar("jaja ok https://ejemplo.pe").decision
        is not DecisionGatekeeper.NO_VERIFICABLE
    )


def test_gatekeeper_guardado_y_cargado_predice_igual(
    clasificador_entrenado: ClasificadorGatekeeper, tmp_path: Path
) -> None:
    clasificador_entrenado.guardar(tmp_path)
    recargado = ClasificadorGatekeeper.cargar(tmp_path)
    textos, _ = cargar_mensajes_control()

    assert recargado.probabilidades_verificable(textos) == pytest.approx(
        clasificador_entrenado.probabilidades_verificable(textos)
    )
    assert recargado.umbral_verificable == clasificador_entrenado.umbral_verificable


def test_mensajes_de_control_estan_balanceados() -> None:
    _, etiquetas = cargar_mensajes_control()

    assert sum(etiquetas) == len(etiquetas) / 2
