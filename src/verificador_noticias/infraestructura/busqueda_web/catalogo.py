"""Carga del catálogo de fuentes (medios, verificadores, sitios no confiables y RSS)."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import cast

import yaml

from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes


@dataclass(frozen=True)
class FuenteRss:
    nombre: str
    url: str


@lru_cache(maxsize=1)
def _leer_yaml() -> dict[str, object]:
    ruta = resources.files("verificador_noticias.infraestructura.busqueda_web").joinpath(
        "recursos/fuentes.yaml"
    )
    datos: dict[str, object] = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    return datos


def cargar_catalogo_fuentes() -> CatalogoFuentes:
    datos = _leer_yaml()
    medios: dict[str, float] = dict(datos["medios_confiables"])  # type: ignore[call-overload]
    verificadores: dict[str, float] = dict(datos["verificadores"])  # type: ignore[call-overload]
    # Un verificador también es una fuente confiable; se conserva la mayor calificación.
    for dominio, valor in verificadores.items():
        medios[dominio] = max(valor, medios.get(dominio, 0.0))
    return CatalogoFuentes(
        confiabilidad_por_dominio=medios,
        verificadores=frozenset(verificadores),
        no_confiables=dict(datos["no_confiables"]),  # type: ignore[call-overload]
        acortadores=frozenset(cast(list[str], datos["acortadores"])),
    )


def cargar_fuentes_rss() -> list[FuenteRss]:
    return [FuenteRss(**fuente) for fuente in _leer_yaml()["rss"]]  # type: ignore[attr-defined]
