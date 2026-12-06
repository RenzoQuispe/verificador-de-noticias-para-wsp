"""Lectura de las fuentes RSS del catálogo con caché en memoria.

Las fuentes se descargan en paralelo y se guardan durante `segundos_vigencia`: los RSS cambian
pocas veces por hora y así cada verificación no repite decenas de descargas.
"""

import asyncio
import calendar
import logging
import time
from datetime import UTC, datetime

import feedparser

from verificador_noticias.dominio.entidades.verificacion import OrigenResultado, ResultadoBusqueda
from verificador_noticias.infraestructura.busqueda_web.catalogo import FuenteRss
from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import ClienteHttpSeguro
from verificador_noticias.procesamiento_texto.limpieza import eliminar_html, normalizar_espacios

registrador = logging.getLogger(__name__)


def interpretar_rss(contenido: bytes, nombre_fuente: str) -> list[ResultadoBusqueda]:
    documento = feedparser.parse(contenido)
    entradas = []
    for entrada in documento.entries:
        fecha = None
        if entrada.get("published_parsed"):
            fecha = datetime.fromtimestamp(calendar.timegm(entrada.published_parsed), tz=UTC)
        entradas.append(
            ResultadoBusqueda(
                titulo=normalizar_espacios(eliminar_html(str(entrada.get("title", "")))),
                url=str(entrada.get("link", "")),
                fragmento=normalizar_espacios(eliminar_html(str(entrada.get("summary", ""))))[:600],
                fuente=nombre_fuente,
                origen=OrigenResultado.RSS,
                fecha_publicacion=fecha,
            )
        )
    return entradas


class LectorRssMedios:
    def __init__(
        self, fuentes: list[FuenteRss], cliente: ClienteHttpSeguro, segundos_vigencia: float = 900.0
    ) -> None:
        self.fuentes = fuentes
        self.cliente = cliente
        self.segundos_vigencia = segundos_vigencia
        self._entradas: list[ResultadoBusqueda] = []
        self._actualizado_en = 0.0
        self._candado = asyncio.Lock()

    async def _descargar(self, fuente: FuenteRss) -> list[ResultadoBusqueda]:
        try:
            respuesta = await self.cliente.obtener(fuente.url)
        except Exception as error:
            registrador.warning("No se pudo leer el RSS de %s: %s", fuente.nombre, error)
            return []
        if respuesta.codigo_estado != 200:
            registrador.warning("RSS de %s respondió %d", fuente.nombre, respuesta.codigo_estado)
            return []
        return interpretar_rss(respuesta.contenido, fuente.nombre)

    async def obtener_entradas(self) -> list[ResultadoBusqueda]:
        async with self._candado:
            if time.monotonic() - self._actualizado_en < self.segundos_vigencia and self._entradas:
                return self._entradas
            listas = await asyncio.gather(*(self._descargar(fuente) for fuente in self.fuentes))
            self._entradas = [entrada for lista in listas for entrada in lista]
            self._actualizado_en = time.monotonic()
            registrador.info(
                "RSS actualizados: %d entradas de %d fuentes",
                len(self._entradas),
                len(self.fuentes),
            )
            return self._entradas
