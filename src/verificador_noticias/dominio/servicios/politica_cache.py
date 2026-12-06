"""Política de reutilización del caché de cadenas repetidas ("cadenas zombie").

Un veredicto se reutiliza solo si sigue vigente y si el texto es el mismo (huella exacta) o una
versión casi idéntica (vector similar y, además, alta contención de secuencias de palabras).
La vigencia depende del veredicto: un desmentido es estable, pero un "no concluyente" caduca
pronto porque la evidencia puede aparecer en las horas siguientes. Lo mismo vale para cualquier
veredicto emitido sin cobertura en internet (por ejemplo, con el buscador bloqueado): solo se
apoya en los modelos y conviene repetir la búsqueda pronto.
"""

from datetime import datetime, timedelta

from verificador_noticias.dominio.entidades.verificacion import CategoriaVeredicto

VIGENCIA_POR_CATEGORIA = {
    CategoriaVeredicto.PROBABLEMENTE_FALSA: timedelta(days=30),
    CategoriaVeredicto.PROBABLEMENTE_VERDADERA: timedelta(days=7),
    CategoriaVeredicto.NO_CONCLUYENTE: timedelta(hours=12),
}


VIGENCIA_SIN_COBERTURA = timedelta(hours=12)


def calcular_vigencia(
    categoria: CategoriaVeredicto, ahora: datetime, con_cobertura: bool = True
) -> datetime:
    vigencia = VIGENCIA_POR_CATEGORIA[categoria]
    if not con_cobertura:
        vigencia = min(vigencia, VIGENCIA_SIN_COBERTURA)
    return ahora + vigencia


def es_reutilizable(
    similitud_vector: float,
    contencion_palabras: float,
    umbral_similitud: float,
    umbral_contencion: float,
) -> bool:
    return similitud_vector >= umbral_similitud and contencion_palabras >= umbral_contencion
