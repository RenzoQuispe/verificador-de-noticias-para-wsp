"""Bucle de entrenamiento genérico para clasificadores binarios en PyTorch.

Parada temprana por pérdida de validación (más estable que el F1 con validaciones pequeñas),
calentamiento lineal seguido de decaimiento lineal, recorte de gradiente y restauración del
mejor estado. Admite una pérdida auxiliar opcional, que la Rama B usa para conservar la
alineación bilingüe mientras ajusta el clasificador.
"""

import copy
import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from verificador_noticias.dominio.puertos.registro_experimentos import RegistroExperimentos
from verificador_noticias.entrenamiento.evaluacion.metricas import f1_macro
from verificador_noticias.entrenamiento.reproducibilidad import crear_generador

registrador = logging.getLogger(__name__)

FuncionLogits = Callable[[nn.Module, tuple[torch.Tensor, ...]], torch.Tensor]
FuncionPerdidaAuxiliar = Callable[[], torch.Tensor]


@dataclass(frozen=True)
class ConfiguracionEntrenamiento:
    epocas_maximas: int = 30
    tamano_lote: int = 32
    tasa_aprendizaje: float = 2e-3
    decaimiento_pesos: float = 1e-2
    paciencia: int = 5
    norma_maxima_gradiente: float = 1.0
    fraccion_calentamiento: float = 0.06
    peso_perdida_auxiliar: float = 0.0

    def como_diccionario(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResultadoEntrenamiento:
    mejor_epoca: int
    mejor_perdida_validacion: float
    historial: list[dict[str, float]]


def crear_planificador_lineal(
    optimizador: torch.optim.Optimizer, pasos_totales: int, fraccion_calentamiento: float
) -> torch.optim.lr_scheduler.LambdaLR:
    pasos_calentamiento = max(1, int(pasos_totales * fraccion_calentamiento))

    def factor(paso: int) -> float:
        if paso < pasos_calentamiento:
            return (paso + 1) / pasos_calentamiento
        restante = max(1, pasos_totales - pasos_calentamiento)
        return max(0.0, 1.0 - (paso - pasos_calentamiento) / restante)

    return torch.optim.lr_scheduler.LambdaLR(optimizador, factor)


@torch.no_grad()
def predecir_probabilidades(
    modelo: nn.Module,
    datos: TensorDataset,
    calcular_logits: FuncionLogits,
    tamano_lote: int = 64,
    dispositivo: torch.device | None = None,
) -> npt.NDArray[np.float64]:
    """Probabilidad de la clase falsa; el último tensor de cada ejemplo es la etiqueta."""
    dispositivo = dispositivo or torch.device("cpu")
    modelo.eval()
    probabilidades = []
    for lote in DataLoader(datos, batch_size=tamano_lote, shuffle=False):
        entradas = tuple(tensor.to(dispositivo) for tensor in lote[:-1])
        probabilidades.append(torch.sigmoid(calcular_logits(modelo, entradas)).cpu())
    if not probabilidades:
        return np.zeros(0, dtype=np.float64)
    return torch.cat(probabilidades).double().numpy()


def _perdida_validacion(
    modelo: nn.Module,
    datos: TensorDataset,
    calcular_logits: FuncionLogits,
    dispositivo: torch.device,
) -> tuple[float, float]:
    probabilidades = predecir_probabilidades(
        modelo, datos, calcular_logits, dispositivo=dispositivo
    )
    etiquetas = datos.tensors[-1].numpy()
    recortadas = np.clip(probabilidades, 1e-7, 1 - 1e-7)
    perdida = float(
        -np.mean(etiquetas * np.log(recortadas) + (1 - etiquetas) * np.log(1 - recortadas))
    )
    return perdida, f1_macro(etiquetas, probabilidades)


def entrenar_clasificador_binario(
    modelo: nn.Module,
    datos_entrenamiento: TensorDataset,
    datos_validacion: TensorDataset,
    calcular_logits: FuncionLogits,
    configuracion: ConfiguracionEntrenamiento,
    semilla: int,
    registro: RegistroExperimentos,
    grupos_parametros: list[dict[str, Any]] | None = None,
    perdida_auxiliar: FuncionPerdidaAuxiliar | None = None,
    dispositivo: torch.device | None = None,
) -> ResultadoEntrenamiento:
    dispositivo = dispositivo or torch.device("cpu")
    modelo.to(dispositivo)
    cargador = DataLoader(
        datos_entrenamiento,
        batch_size=configuracion.tamano_lote,
        shuffle=True,
        generator=crear_generador(semilla),
    )
    optimizador = torch.optim.AdamW(
        grupos_parametros or modelo.parameters(),
        lr=configuracion.tasa_aprendizaje,
        weight_decay=configuracion.decaimiento_pesos,
    )
    pasos_totales = configuracion.epocas_maximas * math.ceil(
        len(datos_entrenamiento) / configuracion.tamano_lote
    )
    planificador = crear_planificador_lineal(
        optimizador, pasos_totales, configuracion.fraccion_calentamiento
    )
    funcion_perdida = nn.BCEWithLogitsLoss()

    mejor_estado = copy.deepcopy(modelo.state_dict())
    mejor_perdida, mejor_epoca, epocas_sin_mejora = math.inf, 0, 0
    historial: list[dict[str, float]] = []
    for epoca in range(1, configuracion.epocas_maximas + 1):
        modelo.train()
        suma_perdida, cantidad_lotes = 0.0, 0
        for lote in cargador:
            entradas = tuple(tensor.to(dispositivo) for tensor in lote[:-1])
            etiquetas = lote[-1].to(dispositivo).float()
            perdida = funcion_perdida(calcular_logits(modelo, entradas), etiquetas)
            if perdida_auxiliar is not None and configuracion.peso_perdida_auxiliar > 0:
                perdida = perdida + configuracion.peso_perdida_auxiliar * perdida_auxiliar()
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), configuracion.norma_maxima_gradiente)
            optimizador.step()
            planificador.step()
            suma_perdida += float(perdida.detach())
            cantidad_lotes += 1

        perdida_validacion, f1_validacion = _perdida_validacion(
            modelo, datos_validacion, calcular_logits, dispositivo
        )
        registro_epoca = {
            "perdida_entrenamiento": suma_perdida / max(cantidad_lotes, 1),
            "perdida_validacion": perdida_validacion,
            "f1_macro_validacion": f1_validacion,
        }
        historial.append({"epoca": float(epoca), **registro_epoca})
        registro.registrar_metricas(registro_epoca, paso=epoca)
        registrador.info(
            "Época %d: pérdida entrenamiento %.4f, pérdida validación %.4f, F1 validación %.4f",
            epoca,
            registro_epoca["perdida_entrenamiento"],
            perdida_validacion,
            f1_validacion,
        )
        if perdida_validacion < mejor_perdida - 1e-4:
            mejor_perdida, mejor_epoca, epocas_sin_mejora = perdida_validacion, epoca, 0
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= configuracion.paciencia:
                registrador.info("Parada temprana en la época %d (mejor: %d)", epoca, mejor_epoca)
                break

    modelo.load_state_dict(mejor_estado)
    return ResultadoEntrenamiento(mejor_epoca, mejor_perdida, historial)
