"""Raíz de composición: construye el verificador con los adaptadores y modelos disponibles.

La CLI, la API (Fase 5) y los trabajadores usan esta misma función para que el comportamiento
sea idéntico en todos los puntos de entrada.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import (
    ClasificadorPonderado,
    VerificadorAfirmaciones,
)
from verificador_noticias.configuracion.ajustes import Ajustes
from verificador_noticias.dominio.puertos.verificacion import ExplicadorTexto
from verificador_noticias.dominio.servicios.motor_decision import calcular_peso_por_auc
from verificador_noticias.inferencia.clasificadores import (
    AdaptadorClasificador,
    ExplicadorLineaBase,
    ExplicadorRamaA,
    calcular_auc_validacion,
)
from verificador_noticias.inferencia.predictores import (
    PredictorLineaBase,
    PredictorNoticias,
    PredictorRamaA,
    PredictorRamaB,
)
from verificador_noticias.infraestructura.busqueda_web.antiguedad_dominios import (
    ConsultorAntiguedadEncadenado,
)
from verificador_noticias.infraestructura.busqueda_web.catalogo import (
    cargar_catalogo_fuentes,
    cargar_fuentes_rss,
)
from verificador_noticias.infraestructura.busqueda_web.duckduckgo import BuscadorDuckDuckGo
from verificador_noticias.infraestructura.busqueda_web.rss import LectorRssMedios
from verificador_noticias.infraestructura.persistencia.repositorio_cache import (
    RepositorioCachePostgres,
)
from verificador_noticias.infraestructura.persistencia.sesion import (
    crear_fabrica_sesiones,
    crear_motor,
)
from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import ClienteHttpSeguro

registrador = logging.getLogger(__name__)

# Modelos que participan en la fusión; el peso de cada uno sale de su ROC-AUC de validación.
CARGADORES_MODELOS: dict[str, Callable[[Path], PredictorNoticias]] = {
    "linea_base_tfidf": PredictorLineaBase.cargar,
    "rama_a_bigru": PredictorRamaA.cargar,
    "rama_b_espanol": PredictorRamaB.cargar,
    "rama_b_cero_disparo": PredictorRamaB.cargar,
}
MAXIMO_BYTES_RSS = 6_000_000


@dataclass
class VerificadorEnsamblado:
    verificador: VerificadorAfirmaciones
    clientes_http: list[ClienteHttpSeguro] = field(default_factory=list)
    pesos_modelos: dict[str, float] = field(default_factory=dict)

    async def cerrar(self) -> None:
        for cliente in self.clientes_http:
            await cliente.cerrar()


def _cargar_clasificadores(
    directorio_modelos: Path, directorio_predicciones: Path
) -> tuple[list[ClasificadorPonderado], list[ExplicadorTexto], dict[str, float]]:
    clasificadores: list[ClasificadorPonderado] = []
    explicadores: list[ExplicadorTexto] = []
    pesos: dict[str, float] = {}
    for nombre, cargar in CARGADORES_MODELOS.items():
        directorio = directorio_modelos / nombre
        if not directorio.exists():
            registrador.warning("Modelo %s no disponible: se omite de la fusión", nombre)
            continue
        predictor: PredictorNoticias = cargar(directorio)
        auc = calcular_auc_validacion(directorio_predicciones, nombre)
        pesos[nombre] = calcular_peso_por_auc(auc) if auc is not None else 0.0
        clasificadores.append(
            ClasificadorPonderado(AdaptadorClasificador(nombre, predictor), pesos[nombre])
        )
        if isinstance(predictor, PredictorLineaBase):
            explicadores.append(ExplicadorLineaBase(predictor))
        elif isinstance(predictor, PredictorRamaA):
            explicadores.append(ExplicadorRamaA(predictor))
    return clasificadores, explicadores, pesos


def construir_verificador(
    ajustes: Ajustes,
    con_red: bool = True,
    con_cache: bool = True,
    fabrica_sesiones: async_sessionmaker | None = None,  # type: ignore[type-arg]
) -> VerificadorEnsamblado:
    artefactos = ajustes.aprendizaje.directorio_artefactos
    clasificadores, explicadores, pesos = _cargar_clasificadores(
        artefactos / "modelos", artefactos / "predicciones"
    )
    clientes: list[ClienteHttpSeguro] = []
    buscador = lector_rss = consultor = None
    if con_red:
        cliente_general = ClienteHttpSeguro()
        # Las fuentes RSS son fijas y de confianza, pero algunas superan los 2 MB.
        cliente_rss = ClienteHttpSeguro(maximo_bytes=MAXIMO_BYTES_RSS)
        clientes = [cliente_general, cliente_rss]
        buscador = BuscadorDuckDuckGo()
        lector_rss = LectorRssMedios(cargar_fuentes_rss(), cliente_rss)
        consultor = ConsultorAntiguedadEncadenado(cliente_general)
    repositorio = None
    if con_cache:
        fabrica = fabrica_sesiones or crear_fabrica_sesiones(crear_motor(ajustes.postgres))
        repositorio = RepositorioCachePostgres(fabrica)
    verificador = VerificadorAfirmaciones(
        clasificadores=clasificadores,
        catalogo=cargar_catalogo_fuentes(),
        explicadores=explicadores,
        buscador=buscador,
        lector_rss=lector_rss,
        consultor_antiguedad=consultor,
        repositorio_cache=repositorio,
    )
    return VerificadorEnsamblado(verificador, clientes, pesos)
