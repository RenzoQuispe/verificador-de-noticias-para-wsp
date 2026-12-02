"""Entidades del proceso de verificación: evidencia externa, enlaces y veredicto."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class OrigenResultado(StrEnum):
    BUSCADOR = "buscador"
    RSS = "rss"


class PosturaEvidencia(StrEnum):
    RESPALDA = "respalda"
    CONTRADICE = "contradice"
    MENCIONA = "menciona"


class EstadoConsenso(StrEnum):
    RESPALDADA = "respaldada"
    CONTRADICHA = "contradicha"
    EN_DISPUTA = "en_disputa"
    SIN_COBERTURA = "sin_cobertura"


class CategoriaVeredicto(StrEnum):
    PROBABLEMENTE_FALSA = "probablemente_falsa"
    PROBABLEMENTE_VERDADERA = "probablemente_verdadera"
    NO_CONCLUYENTE = "no_concluyente"


class NivelConfianza(StrEnum):
    ALTA = "alta"
    MEDIA = "media"
    BAJA = "baja"


@dataclass(frozen=True)
class ResultadoBusqueda:
    titulo: str
    url: str
    fragmento: str
    fuente: str
    origen: OrigenResultado
    fecha_publicacion: datetime | None = None


@dataclass(frozen=True)
class Evidencia:
    resultado: ResultadoBusqueda
    dominio: str
    similitud: float
    postura: PosturaEvidencia
    confiabilidad_fuente: float
    es_verificador: bool


@dataclass(frozen=True)
class ResumenEvidencia:
    estado: EstadoConsenso
    puntaje_respaldo: float
    puntaje_contradiccion: float
    evidencias_relevantes: tuple[Evidencia, ...]
    consultas_realizadas: tuple[str, ...] = ()

    @property
    def hay_contexto_suficiente(self) -> bool:
        return self.estado is not EstadoConsenso.SIN_COBERTURA


@dataclass(frozen=True)
class AnalisisEnlace:
    url: str
    dominio_registrado: str
    es_confiable: bool
    es_verificador: bool
    suplanta_a: str | None
    es_satirico_o_no_confiable: bool
    antiguedad_dias: int | None
    fuente_antiguedad: str | None
    alertas: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrediccionModelo:
    nombre: str
    probabilidad_falsa: float
    umbral: float
    peso: float


@dataclass(frozen=True)
class TerminoInfluyente:
    termino: str
    peso: float
    # "falsa" o "verdadera" para contribuciones con signo; "atencion" para pesos de atención.
    direccion: str
    modelo: str


@dataclass(frozen=True)
class ResultadoAnalisis:
    categoria: CategoriaVeredicto
    probabilidad_falsa: float
    nivel_confianza: NivelConfianza
    probabilidad_linguistica: float
    predicciones: tuple[PrediccionModelo, ...]
    resumen_evidencia: ResumenEvidencia
    analisis_enlaces: tuple[AnalisisEnlace, ...]
    terminos_influyentes: tuple[TerminoInfluyente, ...]
    razones: tuple[str, ...]
    version_verificador: str
    generado_en: datetime
    desde_cache: bool = False
    similitud_cache: float | None = None
    recurrencias: int = 0
    fuentes: tuple[str, ...] = field(default=())
