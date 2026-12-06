"""Antigüedad de dominios: RDAP cuando el registro lo ofrece; si no, primera captura en Wayback.

Muchos dominios de código de país (.pe, .mx, .es, .co, .cl) no publican RDAP y el WHOIS de .pe no
muestra la fecha de creación. En esos casos la primera captura del Wayback Machine aproxima
cuándo apareció el sitio (no cuándo se registró). Los resultados se guardan en memoria porque
la antigüedad de un dominio no cambia.
"""

import json
import logging
from datetime import date, datetime

from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import ClienteHttpSeguro

registrador = logging.getLogger(__name__)

URL_ARRANQUE_RDAP = "https://data.iana.org/rdap/dns.json"
URL_WAYBACK_CDX = (
    "https://web.archive.org/cdx/search/cdx?url={dominio}&limit=1&output=json&fl=timestamp"
)


class ConsultorAntiguedadEncadenado:
    def __init__(self, cliente: ClienteHttpSeguro) -> None:
        self.cliente = cliente
        self._servidores_rdap: dict[str, str] | None = None
        self._cache: dict[str, tuple[date | None, str | None]] = {}

    async def _cargar_servidores_rdap(self) -> dict[str, str]:
        if self._servidores_rdap is None:
            self._servidores_rdap = {}
            try:
                respuesta = await self.cliente.obtener(URL_ARRANQUE_RDAP)
                for sufijos, urls in json.loads(respuesta.contenido)["services"]:
                    for sufijo in sufijos:
                        self._servidores_rdap[sufijo.lower()] = urls[0].rstrip("/") + "/"
            except Exception as error:
                registrador.warning("No se pudo cargar el arranque de RDAP: %s", error)
        return self._servidores_rdap

    async def _consultar_rdap(self, dominio: str) -> date | None:
        servidores = await self._cargar_servidores_rdap()
        sufijo = dominio.rsplit(".", 1)[-1]
        servidor = servidores.get(sufijo)
        if servidor is None:
            return None
        respuesta = await self.cliente.obtener(f"{servidor}domain/{dominio}")
        if respuesta.codigo_estado != 200:
            return None
        for evento in json.loads(respuesta.contenido).get("events", []):
            if evento.get("eventAction") == "registration":
                return datetime.fromisoformat(evento["eventDate"].replace("Z", "+00:00")).date()
        return None

    async def _consultar_wayback(self, dominio: str) -> date | None:
        respuesta = await self.cliente.obtener(URL_WAYBACK_CDX.format(dominio=dominio))
        if respuesta.codigo_estado != 200:
            return None
        filas = json.loads(respuesta.contenido or b"[]")
        if len(filas) < 2:
            return None
        return datetime.strptime(filas[1][0][:8], "%Y%m%d").date()

    async def consultar(self, dominio: str) -> tuple[date | None, str | None]:
        if dominio in self._cache:
            return self._cache[dominio]
        resultado: tuple[date | None, str | None] = (None, None)
        for nombre_fuente, consulta in (
            ("rdap", self._consultar_rdap),
            ("wayback", self._consultar_wayback),
        ):
            try:
                fecha = await consulta(dominio)
            except Exception as error:
                registrador.info(
                    "Antigüedad de %s no disponible en %s: %s", dominio, nombre_fuente, error
                )
                continue
            if fecha is not None:
                resultado = (fecha, nombre_fuente)
                break
        self._cache[dominio] = resultado
        return resultado
