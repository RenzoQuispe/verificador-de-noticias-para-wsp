"""Adaptador del puerto RegistroExperimentos sobre MLflow."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import mlflow


class RegistroExperimentosMlflow:
    def __init__(self, uri_seguimiento: str, nombre_experimento: str) -> None:
        mlflow.set_tracking_uri(uri_seguimiento)
        mlflow.set_experiment(nombre_experimento)

    def iniciar_ejecucion(self, nombre_ejecucion: str) -> AbstractContextManager[None]:
        return self._ejecucion(nombre_ejecucion)

    @contextmanager
    def _ejecucion(self, nombre_ejecucion: str) -> Iterator[None]:
        with mlflow.start_run(run_name=nombre_ejecucion):
            yield

    def registrar_parametros(self, parametros: dict[str, object]) -> None:
        mlflow.log_params({clave: str(valor) for clave, valor in parametros.items()})

    def registrar_metricas(self, metricas: dict[str, float], paso: int | None = None) -> None:
        mlflow.log_metrics(metricas, step=paso)

    def registrar_artefactos(self, directorio: Path) -> None:
        mlflow.log_artifacts(str(directorio))

    def registrar_etiquetas(self, etiquetas: dict[str, str]) -> None:
        mlflow.set_tags(etiquetas)
