"""Adaptador de búsqueda de noticias con ddgs (DuckDuckGo), sin claves de API.

ddgs es síncrono y limita la frecuencia de consultas: se ejecuta en un hilo, con tiempo límite,
y ante cualquier error devuelve una lista vacía para que la verificación continúe con el resto
de las señales en lugar de fallar. Cada consulta combina la búsqueda de noticias recientes con
la búsqueda web general.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any

from ddgs import DDGS
from ddgs.exceptions import DDGSException

from verificador_noticias.dominio.entidades.verificacion import OrigenResultado, ResultadoBusqueda

registrador = logging.getLogger(__name__)
MAXIMO_RESULTADOS_WEB = 5


def _convertir_fecha(valor: Any) -> datetime | None:
    if not valor:
        return None
    try:
        return datetime.fromisoformat(str(valor).replace("Z", "+00:00"))
    except ValueError:
        return None


class BuscadorDuckDuckGo:
    def __init__(self, region: str = "pe-es", segundos_limite: int = 10) -> None:
        self.region = region
        self.segundos_limite = segundos_limite

    def _buscar_sincrono(self, consulta: str, maximo_resultados: int) -> list[ResultadoBusqueda]:
        buscador = DDGS(timeout=self.segundos_limite)
        resultados: list[ResultadoBusqueda] = []
        try:
            for fila in buscador.news(consulta, region=self.region, max_results=maximo_resultados):
                resultados.append(
                    ResultadoBusqueda(
                        titulo=str(fila.get("title", "")),
                        url=str(fila.get("url", "")),
                        fragmento=str(fila.get("body", "")),
                        fuente=str(fila.get("source", "")),
                        origen=OrigenResultado.BUSCADOR,
                        fecha_publicacion=_convertir_fecha(fila.get("date")),
                    )
                )
        except DDGSException as error:
            # ddgs también lanza esta excepción cuando simplemente no hay resultados.
            registrador.info("Búsqueda de noticias sin resultados para %r: %s", consulta, error)
        # La web complementa a las noticias: los desmentidos de cadenas antiguas no son "noticias"
        # recientes, pero siguen publicados en los sitios de los verificadores.
        try:
            for fila in buscador.text(
                consulta, region=self.region, max_results=MAXIMO_RESULTADOS_WEB
            ):
                resultados.append(
                    ResultadoBusqueda(
                        titulo=str(fila.get("title", "")),
                        url=str(fila.get("href", "")),
                        fragmento=str(fila.get("body", "")),
                        fuente="",
                        origen=OrigenResultado.BUSCADOR,
                    )
                )
        except DDGSException as error:
            registrador.info("Búsqueda web sin resultados para %r: %s", consulta, error)
        return resultados

    async def buscar(self, consulta: str, maximo_resultados: int) -> list[ResultadoBusqueda]:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._buscar_sincrono, consulta, maximo_resultados),
                timeout=self.segundos_limite * 2,
            )
        except (TimeoutError, OSError) as error:
            registrador.warning("La búsqueda externa falló para %r: %s", consulta, error)
            return []
