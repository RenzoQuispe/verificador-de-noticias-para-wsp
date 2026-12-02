"""Cliente HTTP para descargar URLs no confiables (enlaces enviados por usuarios).

Protecciones contra SSRF y abuso:
    - solo esquemas http y https, y puertos 80 y 443;
    - el nombre se resuelve antes de cada petición y se rechaza si alguna dirección es privada,
      de bucle local, de enlace local, multicast o reservada (p. ej. 169.254.169.254);
    - las redirecciones se siguen manualmente, validando cada salto, con un máximo de tres;
    - tamaño máximo de respuesta y tiempo límite.

    - la conexión se hace a la IP ya validada (no se vuelve a resolver el nombre), lo que cierra
      el ataque de DNS rebinding; el nombre original se conserva en la cabecera Host y en el SNI
      de TLS, de modo que el certificado se sigue verificando contra el dominio.
"""

import asyncio
import ipaddress
import logging
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

registrador = logging.getLogger(__name__)

AGENTE_USUARIO = "VerificadorNoticiasAcademico/0.1 (+https://github.com/RenzoQuispe/verificador-de-noticias-para-wsp)"
ESQUEMAS_PERMITIDOS = frozenset({"http", "https"})
PUERTOS_PERMITIDOS = frozenset({80, 443})
CODIGOS_REDIRECCION = frozenset({301, 302, 303, 307, 308})


class ErrorDestinoNoPermitido(Exception):
    """La URL apunta a un destino que el verificador no debe contactar."""


@dataclass(frozen=True)
class RespuestaSegura:
    url_final: str
    codigo_estado: int
    tipo_contenido: str
    contenido: bytes

    @property
    def texto(self) -> str:
        return self.contenido.decode("utf-8", errors="replace")


def es_direccion_publica(direccion: str) -> bool:
    ip = ipaddress.ip_address(direccion)
    return ip.is_global and not ip.is_multicast


async def validar_destino(url: str) -> str:
    """Valida la URL y devuelve una dirección IP pública a la que conectarse."""
    partes = urlsplit(url)
    if partes.scheme not in ESQUEMAS_PERMITIDOS:
        raise ErrorDestinoNoPermitido(f"esquema no permitido: {partes.scheme!r}")
    anfitrion = partes.hostname
    if not anfitrion:
        raise ErrorDestinoNoPermitido("URL sin nombre de host")
    puerto = partes.port or (443 if partes.scheme == "https" else 80)
    if puerto not in PUERTOS_PERMITIDOS:
        raise ErrorDestinoNoPermitido(f"puerto no permitido: {puerto}")
    try:
        resoluciones = await asyncio.get_running_loop().getaddrinfo(
            anfitrion, puerto, type=socket.SOCK_STREAM
        )
    except socket.gaierror as error:
        raise ErrorDestinoNoPermitido(f"no se pudo resolver {anfitrion}") from error
    direcciones = {str(resolucion[4][0]) for resolucion in resoluciones}
    privadas = [direccion for direccion in direcciones if not es_direccion_publica(direccion)]
    if not direcciones or privadas:
        raise ErrorDestinoNoPermitido(f"{anfitrion} resuelve a direcciones no públicas")
    return sorted(direcciones)[0]


def construir_url_fijada(url: str, direccion: str) -> tuple[str, str]:
    """URL con la IP en lugar del nombre y valor de la cabecera Host con el nombre original."""
    partes = urlsplit(url)
    anfitrion_ip = f"[{direccion}]" if ":" in direccion else direccion
    puerto = f":{partes.port}" if partes.port else ""
    cabecera_host = f"{partes.hostname}{puerto}"
    return partes._replace(netloc=f"{anfitrion_ip}{puerto}").geturl(), cabecera_host


class ClienteHttpSeguro:
    def __init__(
        self,
        segundos_limite: float = 8.0,
        maximo_redirecciones: int = 3,
        maximo_bytes: int = 2_000_000,
        transporte: httpx.AsyncBaseTransport | None = None,
        validar: bool = True,
    ) -> None:
        self.maximo_redirecciones = maximo_redirecciones
        self.maximo_bytes = maximo_bytes
        # `validar=False` solo debe usarse en pruebas con transportes simulados.
        self._validar = validar
        self._cliente = httpx.AsyncClient(
            timeout=segundos_limite,
            follow_redirects=False,
            headers={"User-Agent": AGENTE_USUARIO},
            transport=transporte,
        )

    async def obtener(self, url: str) -> RespuestaSegura:
        url_actual = url
        for _ in range(self.maximo_redirecciones + 1):
            if self._validar:
                direccion = await validar_destino(url_actual)
                url_fijada, cabecera_host = construir_url_fijada(url_actual, direccion)
                solicitud = self._cliente.build_request(
                    "GET",
                    url_fijada,
                    headers={"Host": cabecera_host},
                    extensions={"sni_hostname": urlsplit(url_actual).hostname or ""},
                )
            else:
                solicitud = self._cliente.build_request("GET", url_actual)
            respuesta = await self._cliente.send(solicitud, stream=True)
            try:
                if respuesta.status_code in CODIGOS_REDIRECCION and "location" in respuesta.headers:
                    # La ubicación se resuelve contra la URL con el nombre, no contra la IP fijada.
                    url_actual = urljoin(url_actual, respuesta.headers["location"])
                    continue
                partes: list[bytes] = []
                total = 0
                async for bloque in respuesta.aiter_bytes():
                    total += len(bloque)
                    if total > self.maximo_bytes:
                        raise ErrorDestinoNoPermitido("la respuesta excede el tamaño máximo")
                    partes.append(bloque)
                return RespuestaSegura(
                    url_final=url_actual,
                    codigo_estado=respuesta.status_code,
                    tipo_contenido=respuesta.headers.get("content-type", ""),
                    contenido=b"".join(partes),
                )
            finally:
                await respuesta.aclose()
        raise ErrorDestinoNoPermitido("demasiadas redirecciones")

    async def cerrar(self) -> None:
        await self._cliente.aclose()
