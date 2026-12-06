from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from verificador_noticias.dominio.puertos.registro_experimentos import RegistroExperimentosNulo
from verificador_noticias.entrenamiento.bucle_clasificacion import ConfiguracionEntrenamiento
from verificador_noticias.entrenamiento.rama_a import entrenar_rama_a
from verificador_noticias.entrenamiento.rama_b import (
    ConfiguracionPreentrenamiento,
    ajustar_clasificador_rama_b,
    enmascarar_fichas,
    extraer_solo_titular,
    perdida_contrastiva,
    preentrenar_codificador_bilingue,
    rellenar,
)
from verificador_noticias.entrenamiento.tokenizadores import (
    entrenar_tokenizador_bpe,
    entrenar_tokenizador_unigram_compartido,
)
from verificador_noticias.inferencia.predictores import (
    NormalizadorRasgos,
    PredictorRamaA,
    PredictorRamaB,
    guardar_artefacto_neuronal,
)
from verificador_noticias.modelos.capas import promedio_enmascarado
from verificador_noticias.modelos.rama_a import (
    ConfiguracionRamaA,
    ModeloRamaA,
    invertir_posiciones_reales,
)
from verificador_noticias.modelos.rama_b import ConfiguracionRamaB, ModeloRamaB

CONFIGURACION_RAPIDA = ConfiguracionEntrenamiento(epocas_maximas=2, tamano_lote=8, paciencia=2)


def crear_noticias(cantidad: int, semilla: int) -> pd.DataFrame:
    generador = np.random.default_rng(semilla)
    falsas = [
        "URGENTE compártelo ya, el gobierno oculta la verdad!!!",
        "Increíble milagro revelado hoy",
    ]
    veridicas = [
        "El ministerio publicó el informe anual de presupuesto.",
        "La economía creció en el trimestre.",
    ]
    etiquetas = generador.integers(0, 2, cantidad)
    textos = [
        (falsas if etiqueta else veridicas)[indice % 2] + f" texto {indice}"
        for indice, etiqueta in enumerate(etiquetas)
    ]
    return pd.DataFrame(
        {
            "id_registro": [f"n{i}" for i in range(cantidad)],
            "texto": textos,
            "etiqueta": etiquetas,
            "titular": [t.split(",")[0] for t in textos],
            "cuerpo": textos,
            "idioma": "es",
        }
    )


def test_inversion_de_posiciones_solo_afecta_fichas_reales() -> None:
    mascara = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])

    indices = invertir_posiciones_reales(mascara)

    assert indices.tolist() == [[2, 1, 0, 3, 4], [4, 3, 2, 1, 0]]


def test_rama_a_es_invariante_al_relleno() -> None:
    torch.manual_seed(0)
    modelo = ModeloRamaA(
        ConfiguracionRamaA(tamano_vocabulario=50, numero_caracteristicas_estilometricas=4)
    ).eval()
    identificadores = torch.randint(5, 50, (1, 7))
    rasgos = torch.randn(1, 4)
    con_relleno = torch.cat([identificadores, torch.zeros(1, 9, dtype=torch.long)], dim=1)

    with torch.no_grad():
        corto = modelo(identificadores, torch.ones_like(identificadores), rasgos)
        largo = modelo(con_relleno, (con_relleno != 0).long(), rasgos)

    assert torch.allclose(corto.logits, largo.logits, atol=1e-6)
    assert largo.pesos_atencion[0, 7:].sum() == pytest.approx(0.0, abs=1e-6)


def test_rama_b_promedio_ignora_relleno_y_produce_un_logit_por_ejemplo() -> None:
    torch.manual_seed(0)
    modelo = ModeloRamaB(
        ConfiguracionRamaB(
            tamano_vocabulario=60,
            dimension_modelo=32,
            numero_capas=1,
            numero_cabezas=2,
            dimension_red_densa=64,
        )
    ).eval()
    identificadores = torch.randint(10, 60, (3, 12))

    with torch.no_grad():
        logits = modelo(identificadores, torch.ones_like(identificadores))

    assert logits.shape == (3,)
    estados = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert promedio_enmascarado(estados, torch.tensor([[1, 1, 0]])).item() == pytest.approx(2.0)


def test_enmascarado_respeta_especiales_relleno_y_proporcion() -> None:
    generador = torch.Generator().manual_seed(0)
    identificadores = torch.randint(20, 100, (64, 50))
    identificadores[:, 0] = 2
    mascara = torch.ones_like(identificadores)
    mascara[:, 40:] = 0

    enmascarados, etiquetas = enmascarar_fichas(
        identificadores, mascara, torch.tensor([0, 1, 2, 3, 4]), 4, 100, 0.15, generador
    )

    elegidas = etiquetas != -100
    assert not elegidas[:, 0].any() and not elegidas[:, 40:].any()
    assert 0.10 < elegidas[:, 1:40].float().mean() < 0.20
    assert (enmascarados[elegidas] == 4).float().mean() > 0.7


def test_perdida_contrastiva_baja_cuando_los_pares_coinciden() -> None:
    torch.manual_seed(0)
    representaciones = torch.randn(16, 8)

    alineadas = perdida_contrastiva(representaciones, representaciones, 0.05)
    desordenadas = perdida_contrastiva(representaciones, representaciones.roll(1, dims=0), 0.05)

    assert alineadas < desordenadas


def test_rellenar_y_solo_titular() -> None:
    identificadores, mascara = rellenar([[5, 6, 7], [8]])
    assert identificadores.tolist() == [[5, 6, 7], [8, 0, 0]] and mascara.sum().item() == 4

    datos = pd.DataFrame(
        {"titular": ["Titular", ""], "cuerpo": ["Cuerpo uno. Dos.", "Primera. Segunda."]}
    )
    assert extraer_solo_titular(datos) == ["Titular", "Primera"]


@pytest.fixture(scope="module")
def tokenizador_compartido():
    textos_es = [f"el gobierno anunció medidas número {i} para la economía" for i in range(40)]
    textos_en = [f"the government announced measures number {i} for the economy" for i in range(40)]
    return entrenar_tokenizador_unigram_compartido(
        {"es": textos_es, "en": textos_en}, tamano_vocabulario=200
    )


def test_preentrenamiento_y_ajuste_rama_b_de_punta_a_punta(
    tokenizador_compartido, tmp_path: Path
) -> None:
    pares = pd.DataFrame(
        {
            "texto_en": [f"the government announced measures number {i}" for i in range(48)],
            "texto_es": [f"el gobierno anunció medidas número {i}" for i in range(48)],
        }
    )
    configuracion_modelo = ConfiguracionRamaB(
        tamano_vocabulario=tokenizador_compartido.tamano_vocabulario,
        dimension_modelo=32,
        numero_capas=1,
        numero_cabezas=2,
        dimension_red_densa=64,
    )
    resultado = preentrenar_codificador_bilingue(
        tokenizador_compartido,
        pares,
        ["the economy grew"] * 10,
        configuracion_modelo,
        ConfiguracionPreentrenamiento(
            pasos=4,
            tamano_lote_pares=8,
            tamano_lote_monolingue=4,
            pares_reservados_evaluacion=8,
            pasos_entre_evaluaciones=2,
        ),
        semilla=0,
        registro=RegistroExperimentosNulo(),
    )
    assert len(resultado.historial) == 2
    assert 0.0 <= resultado.metricas_recuperacion["recuperacion_ingles_a_espanol"] <= 1.0

    noticias = crear_noticias(24, semilla=1)
    ajuste = ajustar_clasificador_rama_b(
        resultado.codificador.state_dict(),
        configuracion_modelo,
        tokenizador_compartido,
        noticias.iloc[:16],
        noticias.iloc[16:],
        32,
        48,
        pares,
        semilla=0,
        registro=RegistroExperimentosNulo(),
        configuracion=CONFIGURACION_RAPIDA,
    )
    guardar_artefacto_neuronal(
        tmp_path,
        ajuste.predictor.modelo,
        tokenizador_compartido,
        {
            "configuracion_modelo": configuracion_modelo.como_diccionario(),
            "longitud_entrada": 48,
            "umbral": ajuste.predictor.umbral,
        },
    )
    recargado = PredictorRamaB.cargar(tmp_path)
    textos = noticias["texto"].tolist()[:5]
    assert np.allclose(recargado.predecir(textos), ajuste.predictor.predecir(textos), atol=1e-6)


def test_entrenamiento_rama_a_y_artefacto_reproducible(tmp_path: Path) -> None:
    noticias = crear_noticias(40, semilla=0)
    tokenizador = entrenar_tokenizador_bpe(noticias["texto"].tolist(), tamano_vocabulario=150)

    def entrenar():
        return entrenar_rama_a(
            noticias.iloc[:30],
            noticias.iloc[30:],
            tokenizador,
            semilla=3,
            registro=RegistroExperimentosNulo(),
            configuracion_entrenamiento=CONFIGURACION_RAPIDA,
        )

    primero, segundo = entrenar(), entrenar()
    textos = noticias["texto"].tolist()[:6]
    assert np.allclose(primero.predictor.predecir(textos), segundo.predictor.predecir(textos))

    predictor = primero.predictor
    guardar_artefacto_neuronal(
        tmp_path,
        predictor.modelo,
        tokenizador,
        {
            "configuracion_modelo": predictor.modelo.configuracion.como_diccionario(),
            "normalizador_estilometria": predictor.normalizador.como_diccionario(),
            "umbral": predictor.umbral,
        },
    )
    recargado = PredictorRamaA.cargar(tmp_path)
    assert np.allclose(recargado.predecir(textos), predictor.predecir(textos), atol=1e-6)


def test_normalizador_de_rasgos_ida_y_vuelta() -> None:
    matriz = np.array([[1.0, 5.0], [3.0, 5.0]], dtype=np.float32)
    normalizador = NormalizadorRasgos.ajustar(matriz)

    transformada = normalizador.transformar(matriz)

    assert np.allclose(transformada.mean(axis=0), 0.0)
    assert np.isfinite(transformada).all()
    recuperado = NormalizadorRasgos.desde_diccionario(normalizador.como_diccionario())
    assert np.allclose(recuperado.transformar(matriz), transformada)
