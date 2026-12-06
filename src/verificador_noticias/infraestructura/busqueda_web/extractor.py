"""Extracción del texto principal de una página con trafilatura, descargada de forma segura."""

import asyncio
import logging

import trafilatura

from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import ClienteHttpSeguro

registrador = logging.getLogger(__name__)
TIPOS_CONTENIDO_HTML = ("text/html", "application/xhtml")


class ExtractorTrafilatura:
    def __init__(self, cliente: ClienteHttpSeguro) -> None:
        self.cliente = cliente

    async def extraer_texto(self, url: str) -> str | None:
        try:
            respuesta = await self.cliente.obtener(url)
        except Exception as error:
            registrador.info("No se pudo descargar %s: %s", url, error)
            return None
        if respuesta.codigo_estado != 200 or not respuesta.tipo_contenido.startswith(
            TIPOS_CONTENIDO_HTML
        ):
            return None
        texto: str | None = await asyncio.to_thread(
            trafilatura.extract, respuesta.texto, include_comments=False, include_tables=False
        )
        return texto
