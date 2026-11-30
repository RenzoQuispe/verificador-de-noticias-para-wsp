"""Puerto para registrar experimentos sin acoplar el entrenamiento a MLflow."""

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Protocol


class RegistroExperimentos(Protocol):
    def iniciar_ejecucion(self, nombre_ejecucion: str) -> AbstractContextManager[None]: ...

    def registrar_parametros(self, parametros: dict[str, object]) -> None: ...

    def registrar_metricas(self, metricas: dict[str, float], paso: int | None = None) -> None: ...

    def registrar_artefactos(self, directorio: Path) -> None: ...

    def registrar_etiquetas(self, etiquetas: dict[str, str]) -> None: ...


class RegistroExperimentosNulo:
    """Implementación que no registra nada; útil en pruebas o sin servidor de MLflow."""

    def iniciar_ejecucion(self, nombre_ejecucion: str) -> AbstractContextManager[None]:
        return nullcontext()

    def registrar_parametros(self, parametros: dict[str, object]) -> None:
        return None

    def registrar_metricas(self, metricas: dict[str, float], paso: int | None = None) -> None:
        return None

    def registrar_artefactos(self, directorio: Path) -> None:
        return None

    def registrar_etiquetas(self, etiquetas: dict[str, str]) -> None:
        return None
