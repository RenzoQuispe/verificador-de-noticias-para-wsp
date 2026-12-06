"""Puertos de la verificación externa, del caché y de los clasificadores."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from verificador_noticias.dominio.entidades.verificacion import (
    ResultadoAnalisis,
    ResultadoBusqueda,
    TerminoInfluyente,
)


class BuscadorNoticias(Protocol):
    async def buscar(self, consulta: str, maximo_resultados: int) -> list[ResultadoBusqueda]: ...


class LectorFuentesRss(Protocol):
    async def obtener_entradas(self) -> list[ResultadoBusqueda]: ...


class ExtractorContenido(Protocol):
    async def extraer_texto(self, url: str) -> str | None: ...


class ConsultorAntiguedadDominio(Protocol):
    async def consultar(self, dominio: str) -> tuple[date | None, str | None]:
        """Fecha de creación (o primera aparición) y nombre de la fuente que la proporcionó."""
        ...


class ClasificadorTexto(Protocol):
    nombre: str
    umbral: float

    def predecir(self, textos: list[str]) -> list[float]:
        """Probabilidad de que cada texto sea una noticia falsa."""
        ...


class ExplicadorTexto(Protocol):
    def explicar(self, texto: str, cantidad: int) -> list[TerminoInfluyente]: ...


@dataclass(frozen=True)
class RegistroCache:
    identificador: str
    huella_texto: str
    texto_normalizado: str
    resultado: ResultadoAnalisis
    version_representacion: str
    creado_en: datetime
    vigente_hasta: datetime
    recurrencias: int


class RepositorioCacheVerificaciones(Protocol):
    async def buscar_por_huella(
        self, huella_texto: str, ahora: datetime
    ) -> RegistroCache | None: ...

    async def buscar_similares(
        self, vector: list[float], version_representacion: str, ahora: datetime, cantidad: int
    ) -> list[tuple[RegistroCache, float]]:
        """Candidatos vigentes ordenados por similitud coseno descendente."""
        ...

    async def guardar(self, registro: RegistroCache, vector: list[float]) -> None: ...

    async def registrar_recurrencia(self, identificador: str, ahora: datetime) -> int: ...
