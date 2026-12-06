"""Entrenamiento de la Rama A (BiGRU con atención y estilometría) sobre el corpus en español."""

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from torch.utils.data import TensorDataset

from verificador_noticias.dominio.puertos.registro_experimentos import RegistroExperimentos
from verificador_noticias.entrenamiento.bucle_clasificacion import (
    ConfiguracionEntrenamiento,
    ResultadoEntrenamiento,
    entrenar_clasificador_binario,
    predecir_probabilidades,
)
from verificador_noticias.entrenamiento.evaluacion.metricas import elegir_umbral_por_f1
from verificador_noticias.inferencia.predictores import NormalizadorRasgos, PredictorRamaA
from verificador_noticias.modelos.rama_a import ConfiguracionRamaA, ModeloRamaA
from verificador_noticias.procesamiento_texto.estilometria import (
    NUMERO_CARACTERISTICAS,
    extraer_matriz_caracteristicas,
)
from verificador_noticias.procesamiento_texto.tokenizacion import TokenizadorPropio

registrador = logging.getLogger(__name__)

CONFIGURACION_ENTRENAMIENTO_RAMA_A = ConfiguracionEntrenamiento(
    epocas_maximas=30, tamano_lote=32, tasa_aprendizaje=2e-3, decaimiento_pesos=1e-2, paciencia=5
)


# Candidatas evaluadas solo con la pérdida de validación: la de referencia, una más regularizada
# (dimensiones menores, más dropout y decaimiento) y una que solo lee titular e inicio del texto.
CANDIDATAS_RAMA_A: dict[str, tuple[dict[str, Any], ConfiguracionEntrenamiento]] = {
    "referencia": ({}, CONFIGURACION_ENTRENAMIENTO_RAMA_A),
    "regularizada": (
        {
            "dimension_embedding": 64,
            "dimension_oculta_gru": 64,
            "tasa_dropout_embedding": 0.5,
            "tasa_dropout_clasificador": 0.5,
        },
        ConfiguracionEntrenamiento(
            epocas_maximas=30,
            tamano_lote=32,
            tasa_aprendizaje=1e-3,
            decaimiento_pesos=5e-2,
            paciencia=5,
        ),
    ),
    "titular_e_inicio": ({"longitud_maxima": 256}, CONFIGURACION_ENTRENAMIENTO_RAMA_A),
}


@dataclass
class ResultadoRamaA:
    predictor: PredictorRamaA
    entrenamiento: ResultadoEntrenamiento


def construir_tensores_rama_a(
    datos: pd.DataFrame,
    tokenizador: TokenizadorPropio,
    normalizador: NormalizadorRasgos,
    longitud_maxima: int,
) -> TensorDataset:
    textos = datos["texto"].tolist()
    lote = tokenizador.codificar_lote(textos, longitud_maxima)
    rasgos = normalizador.transformar(extraer_matriz_caracteristicas(textos))
    return TensorDataset(
        torch.from_numpy(lote.identificadores),
        torch.from_numpy(lote.mascara_atencion),
        torch.from_numpy(rasgos),
        torch.tensor(datos["etiqueta"].to_numpy(), dtype=torch.float32),
    )


def calcular_logits_rama_a(
    modelo: torch.nn.Module, entradas: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    identificadores, mascara, rasgos = entradas
    logits: torch.Tensor = modelo(identificadores, mascara, rasgos).logits
    return logits


def entrenar_rama_a(
    entrenamiento: pd.DataFrame,
    validacion: pd.DataFrame,
    tokenizador: TokenizadorPropio,
    semilla: int,
    registro: RegistroExperimentos,
    configuracion_entrenamiento: ConfiguracionEntrenamiento = CONFIGURACION_ENTRENAMIENTO_RAMA_A,
    ajustes_modelo: dict[str, Any] | None = None,
) -> ResultadoRamaA:
    configuracion_modelo = ConfiguracionRamaA(
        tamano_vocabulario=tokenizador.tamano_vocabulario,
        numero_caracteristicas_estilometricas=NUMERO_CARACTERISTICAS,
        **(ajustes_modelo or {}),
    )
    # La normalización de rasgos se ajusta solo con el split de entrenamiento.
    normalizador = NormalizadorRasgos.ajustar(
        extraer_matriz_caracteristicas(entrenamiento["texto"].tolist())
    )
    datos_entrenamiento = construir_tensores_rama_a(
        entrenamiento, tokenizador, normalizador, configuracion_modelo.longitud_maxima
    )
    datos_validacion = construir_tensores_rama_a(
        validacion, tokenizador, normalizador, configuracion_modelo.longitud_maxima
    )
    torch.manual_seed(semilla)
    modelo = ModeloRamaA(configuracion_modelo)
    registro.registrar_parametros(
        {
            **{
                f"modelo_{clave}": valor
                for clave, valor in configuracion_modelo.como_diccionario().items()
            },
            **{
                f"entrenamiento_{clave}": valor
                for clave, valor in configuracion_entrenamiento.como_diccionario().items()
            },
            "parametros_entrenables": sum(
                p.numel() for p in modelo.parameters() if p.requires_grad
            ),
        }
    )
    resultado = entrenar_clasificador_binario(
        modelo,
        datos_entrenamiento,
        datos_validacion,
        calcular_logits_rama_a,
        configuracion_entrenamiento,
        semilla,
        registro,
    )
    probabilidades_validacion = predecir_probabilidades(
        modelo, datos_validacion, calcular_logits_rama_a
    )
    umbral = elegir_umbral_por_f1(validacion["etiqueta"].to_numpy(), probabilidades_validacion)
    registrador.info(
        "Rama A: mejor época %d, umbral de validación %.2f", resultado.mejor_epoca, umbral
    )
    return ResultadoRamaA(PredictorRamaA(modelo, tokenizador, normalizador, umbral), resultado)
