"""Ajuste fino de XLM-RoBERTa como techo de referencia (pensado para Google Colab con GPU T4).

Modos, equivalentes a los de la Rama B para que la brecha de transferencia sea comparable:
    espanol:      ajuste con el train en español; umbral y parada con la validación en español.
    cero_disparo: ajuste con LIAR (inglés); umbral y parada con LIAR valid; evaluación en español.

Las predicciones se escriben en el formato común (artefactos/predicciones/xlmr_<modo>/), que se
copia al entorno local y se evalúa con el mismo código que los demás modelos.
"""

import copy
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import transformers
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from verificador_noticias.dominio.puertos.registro_experimentos import RegistroExperimentosNulo
from verificador_noticias.entrenamiento.evaluacion.metricas import elegir_umbral_por_f1
from verificador_noticias.entrenamiento.evaluacion.predicciones import MetadatosModelo
from verificador_noticias.entrenamiento.experimentos import (
    CONJUNTOS_EVALUADOS,
    cargar_conjuntos_espanol,
    evaluar_y_guardar,
)

registrador = logging.getLogger(__name__)

IDENTIFICADOR_MODELO = "FacebookAI/xlm-roberta-base"


@dataclass(frozen=True)
class ConfiguracionAjusteXlmr:
    epocas_maximas: int = 4
    tamano_lote: int = 16
    pasos_acumulacion: int = 2
    tasa_aprendizaje: float = 2e-5
    decaimiento_pesos: float = 1e-2
    fraccion_calentamiento: float = 0.1
    paciencia: int = 2
    longitud_entrenamiento: int = 512
    longitud_inferencia: int = 512


CONFIGURACIONES_POR_MODO = {
    "espanol": ConfiguracionAjusteXlmr(),
    "cero_disparo": ConfiguracionAjusteXlmr(epocas_maximas=3, longitud_entrenamiento=64),
}


def limite_posiciones(modelo: Any) -> int:
    """Máximo de fichas que admite el modelo. En la familia RoBERTa (incluido XLM-R) las
    posiciones empiezan después del índice de relleno, por eso se restan dos: 514 → 512."""
    configuracion = modelo.config
    maximo = int(getattr(configuracion, "max_position_embeddings", 512))
    if getattr(configuracion, "model_type", "") in ("xlm-roberta", "roberta"):
        maximo -= 2
    return maximo


def _lotes(textos: list[str], tamano: int) -> list[list[str]]:
    return [textos[inicio : inicio + tamano] for inicio in range(0, len(textos), tamano)]


@torch.no_grad()
def predecir_xlmr(
    modelo: Any, tokenizador: Any, textos: list[str], longitud: int, dispositivo: torch.device
) -> npt.NDArray[np.float64]:
    modelo.eval()
    longitud = min(longitud, limite_posiciones(modelo))
    probabilidades = []
    for lote in _lotes(textos, 32):
        entradas = tokenizador(
            lote, truncation=True, max_length=longitud, padding=True, return_tensors="pt"
        ).to(dispositivo)
        logits = modelo(**entradas).logits
        probabilidades.append(torch.softmax(logits, dim=-1)[:, 1].float().cpu())
    return torch.cat(probabilidades).double().numpy()


def ajustar_xlmr(
    entrenamiento: pd.DataFrame,
    validacion: pd.DataFrame,
    configuracion: ConfiguracionAjusteXlmr,
    semilla: int,
    dispositivo: torch.device,
) -> tuple[Any, Any, list[dict[str, float]]]:
    torch.manual_seed(semilla)
    tokenizador = AutoTokenizer.from_pretrained(IDENTIFICADOR_MODELO)
    modelo = AutoModelForSequenceClassification.from_pretrained(IDENTIFICADOR_MODELO, num_labels=2)
    modelo.to(dispositivo)
    longitud_entrenamiento = min(configuracion.longitud_entrenamiento, limite_posiciones(modelo))
    optimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=configuracion.tasa_aprendizaje,
        weight_decay=configuracion.decaimiento_pesos,
    )
    pasos_por_epoca = math.ceil(
        len(entrenamiento) / (configuracion.tamano_lote * configuracion.pasos_acumulacion)
    )
    pasos_totales = pasos_por_epoca * configuracion.epocas_maximas
    planificador = get_linear_schedule_with_warmup(
        optimizador, int(pasos_totales * configuracion.fraccion_calentamiento), pasos_totales
    )
    generador = np.random.default_rng(semilla)
    textos = entrenamiento["texto"].tolist()
    etiquetas = entrenamiento["etiqueta"].to_numpy()
    funcion_perdida = nn.CrossEntropyLoss()
    usar_precision_mixta = dispositivo.type == "cuda"
    escalador = torch.amp.GradScaler(enabled=usar_precision_mixta)

    mejor_estado, mejor_perdida, epocas_sin_mejora = None, math.inf, 0
    historial: list[dict[str, float]] = []
    for epoca in range(1, configuracion.epocas_maximas + 1):
        modelo.train()
        orden = generador.permutation(len(textos))
        optimizador.zero_grad(set_to_none=True)
        for numero_lote, inicio in enumerate(
            range(0, len(orden), configuracion.tamano_lote), start=1
        ):
            indices = orden[inicio : inicio + configuracion.tamano_lote]
            entradas = tokenizador(
                [textos[i] for i in indices],
                truncation=True,
                max_length=longitud_entrenamiento,
                padding=True,
                return_tensors="pt",
            ).to(dispositivo)
            objetivos = torch.tensor(etiquetas[indices], dtype=torch.long, device=dispositivo)
            with torch.autocast(device_type=dispositivo.type, enabled=usar_precision_mixta):
                perdida = (
                    funcion_perdida(modelo(**entradas).logits, objetivos)
                    / configuracion.pasos_acumulacion
                )
            escalador.scale(perdida).backward()
            if (
                numero_lote % configuracion.pasos_acumulacion == 0
                or inicio + configuracion.tamano_lote >= len(orden)
            ):
                escalador.unscale_(optimizador)
                nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                escalador.step(optimizador)
                escalador.update()
                planificador.step()
                optimizador.zero_grad(set_to_none=True)

        probabilidades = predecir_xlmr(
            modelo,
            tokenizador,
            validacion["texto"].tolist(),
            configuracion.longitud_entrenamiento,
            dispositivo,
        )
        recortadas = np.clip(probabilidades, 1e-7, 1 - 1e-7)
        reales = validacion["etiqueta"].to_numpy()
        perdida_validacion = float(
            -np.mean(reales * np.log(recortadas) + (1 - reales) * np.log(1 - recortadas))
        )
        historial.append({"epoca": float(epoca), "perdida_validacion": perdida_validacion})
        registrador.info("XLM-R época %d: pérdida de validación %.4f", epoca, perdida_validacion)
        if perdida_validacion < mejor_perdida - 1e-4:
            mejor_perdida, epocas_sin_mejora = perdida_validacion, 0
            mejor_estado = copy.deepcopy({k: v.cpu() for k, v in modelo.state_dict().items()})
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= configuracion.paciencia:
                break
    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
    return modelo, tokenizador, historial


def ejecutar_referencia_xlmr(
    modo: str, directorio_procesados: Path, directorio_predicciones: Path, semilla: int
) -> dict[str, dict[str, Any]]:
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # En GPU algunas operaciones carecen de versión determinista: se advierte en lugar de fallar.
    torch.use_deterministic_algorithms(True, warn_only=True)
    if dispositivo.type == "cpu":
        registrador.warning("Sin GPU: el ajuste de XLM-R en CPU puede tardar horas")
    configuracion = CONFIGURACIONES_POR_MODO[modo]
    conjuntos_espanol = cargar_conjuntos_espanol(directorio_procesados)
    conjuntos_liar = {
        nombre: pd.read_parquet(directorio_procesados / "liar" / f"{nombre}.parquet")
        for nombre in ("entrenamiento", "validacion", "prueba")
    }
    if modo == "espanol":
        entrenamiento, validacion, idioma = (
            conjuntos_espanol["entrenamiento"],
            conjuntos_espanol["validacion"],
            "es",
        )
    else:
        entrenamiento, validacion, idioma = (
            conjuntos_liar["entrenamiento"],
            conjuntos_liar["validacion"],
            "en",
        )

    modelo, tokenizador, historial = ajustar_xlmr(
        entrenamiento, validacion, configuracion, semilla, dispositivo
    )
    probabilidades_validacion = predecir_xlmr(
        modelo,
        tokenizador,
        validacion["texto"].tolist(),
        configuracion.longitud_entrenamiento,
        dispositivo,
    )
    umbral = elegir_umbral_por_f1(validacion["etiqueta"].to_numpy(), probabilidades_validacion)

    def predecir(textos: list[str]) -> npt.NDArray[np.float64]:
        return predecir_xlmr(
            modelo, tokenizador, textos, configuracion.longitud_inferencia, dispositivo
        )

    evaluados = {
        nombre: conjuntos_espanol[nombre]
        for nombre in CONJUNTOS_EVALUADOS
        if nombre in conjuntos_espanol
    }
    if modo == "cero_disparo":
        evaluados |= {
            "liar_validacion": conjuntos_liar["validacion"],
            "liar_prueba": conjuntos_liar["prueba"],
        }
    metadatos = MetadatosModelo(
        nombre=f"xlmr_{modo}",
        familia="xlmr",
        idioma_entrenamiento=idioma,
        umbral=umbral,
        descripcion=f"XLM-RoBERTa base preentrenado con ajuste fino ({modo}); techo de referencia",
        parametros={
            **asdict(configuracion),
            "dispositivo": dispositivo.type,
            "version_torch": torch.__version__,
            "version_transformers": transformers.__version__,
            "version_cuda": str(torch.version.cuda),
            "historial": historial,
        },
    )
    return evaluar_y_guardar(
        metadatos, evaluados, predecir, directorio_predicciones, RegistroExperimentosNulo()
    )
