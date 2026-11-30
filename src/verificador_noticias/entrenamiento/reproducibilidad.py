"""Utilidades para garantizar experimentos reproducibles."""

import logging
import os
import random

import numpy as np
import torch

registrador = logging.getLogger(__name__)


def fijar_semillas(semilla: int, modo_determinista: bool = True) -> None:
    """Fija las semillas de `random`, `numpy` y `torch`.

    Con `modo_determinista` PyTorch usa solo algoritmos deterministas; algunas operaciones
    pueden ser más lentas, pero dos ejecuciones con la misma semilla producen pesos idénticos
    en CPU. `PYTHONHASHSEED` solo afecta a subprocesos (por ejemplo, trabajadores de DataLoader),
    no al intérprete actual.
    """
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
    if modo_determinista:
        # Requerido por cuBLAS para resultados deterministas en GPU; inocuo en CPU.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    registrador.info("Semillas fijadas en %d (modo determinista: %s)", semilla, modo_determinista)


def crear_generador(semilla: int) -> torch.Generator:
    """Generador independiente para DataLoader y particiones, sin depender del estado global."""
    generador = torch.Generator()
    generador.manual_seed(semilla)
    return generador


def inicializar_trabajador_cargador_datos(identificador_trabajador: int) -> None:
    """Función `worker_init_fn` para DataLoader: deriva semillas por trabajador desde torch."""
    semilla_trabajador = torch.initial_seed() % 2**32
    np.random.seed(semilla_trabajador)
    random.seed(semilla_trabajador)
