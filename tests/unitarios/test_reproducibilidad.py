import random
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from verificador_noticias.entrenamiento.reproducibilidad import crear_generador, fijar_semillas


@pytest.fixture(autouse=True)
def restaurar_modo_determinista() -> Iterator[None]:
    modo_previo = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(modo_previo)


def generar_muestras_aleatorias() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.rand()), torch.rand(3)


def test_misma_semilla_produce_mismas_muestras() -> None:
    fijar_semillas(123)
    primera_ejecucion = generar_muestras_aleatorias()
    fijar_semillas(123)
    segunda_ejecucion = generar_muestras_aleatorias()

    assert primera_ejecucion[:2] == segunda_ejecucion[:2]
    assert torch.equal(primera_ejecucion[2], segunda_ejecucion[2])


def test_misma_semilla_produce_mismos_pesos_iniciales() -> None:
    fijar_semillas(7)
    pesos_primera_red = torch.nn.Linear(8, 4).weight.detach().clone()
    fijar_semillas(7)
    pesos_segunda_red = torch.nn.Linear(8, 4).weight.detach().clone()

    assert torch.equal(pesos_primera_red, pesos_segunda_red)


def test_generador_independiente_no_depende_del_estado_global() -> None:
    torch.manual_seed(1)
    muestra_a = torch.rand(2, generator=crear_generador(99))
    torch.manual_seed(2)
    muestra_b = torch.rand(2, generator=crear_generador(99))

    assert torch.equal(muestra_a, muestra_b)
