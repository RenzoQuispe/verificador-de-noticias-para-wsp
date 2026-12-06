"""Cliente de envío y de descarga de imágenes de WAHA (WhatsApp HTTP API, no oficial).

WAHA no admite botones interactivos (dejaron de funcionar en WhatsApp Web), por eso la pregunta
de retroalimentación se envía como texto y el usuario responde 1, 2 o 3. La clave de la API solo
viaja a la URL base configurada: del webhook se toma únicamente la ruta del archivo, se valida y
se combina con esa base, nunca se sigue una URL recibida.
"""

import logging

import httpx

from verificador_noticias.configuracion.ajustes import AjustesWhatsapp
from verificador_noticias.infraestructura.whatsapp.webhook_waha import ruta_archivo_valida

registrador = logging.getLogger(__name__)

LONGITUD_MAXIMA_TEXTO = 4_096
MAXIMO_BYTES_IMAGEN = 5 * 1024 * 1024
# Sesión no lista (vinculando, reconectando) o límites temporales: la cola debe reintentar.
CODIGOS_TRANSITORIOS = frozenset({408, 409, 422, 425, 429})
IDENTIFICADOR_SIN_DATO = "waha:enviado"


def _es_transitorio(codigo: int) -> bool:
    return codigo >= 500 or codigo in CODIGOS_TRANSITORIOS


class ErrorTransitorioWaha(Exception):
    """WAHA no pudo entregar un archivo por un problema pasajero: la cola debe reintentar."""


def _extraer_identificador(respuesta: httpx.Response) -> str | None:
    """Identificador del mensaje enviado; su ubicación cambia según el motor de WAHA."""
    try:
        datos = respuesta.json()
    except ValueError:
        return None
    if not isinstance(datos, dict):
        return None
    identificador = datos.get("id")
    if isinstance(identificador, str) and identificador:
        return identificador
    if isinstance(identificador, dict):
        serializado = identificador.get("_serialized") or identificador.get("id")
        if isinstance(serializado, str) and serializado:
            return serializado
    clave = datos.get("key")
    if isinstance(clave, dict) and isinstance(clave.get("id"), str):
        return str(clave["id"])
    return None


class ClienteWaha:
    def __init__(
        self, ajustes: AjustesWhatsapp, transporte: httpx.AsyncBaseTransport | None = None
    ) -> None:
        clave = ajustes.waha_clave_api.get_secret_value() if ajustes.waha_clave_api else ""
        self._sesion = ajustes.waha_sesion
        self._cliente = httpx.AsyncClient(
            base_url=ajustes.waha_url_base.rstrip("/"),
            timeout=20.0,
            headers={"X-Api-Key": clave},
            transport=transporte,
            follow_redirects=False,
        )

    async def enviar_texto(self, telefono: str, texto: str) -> str | None:
        carga = {
            "session": self._sesion,
            "chatId": telefono,
            "text": texto[:LONGITUD_MAXIMA_TEXTO],
            "linkPreview": False,
        }
        try:
            respuesta = await self._cliente.post("/api/sendText", json=carga)
        except httpx.HTTPError as error:
            registrador.error("No se pudo contactar a WAHA: %s", type(error).__name__)
            raise
        if not respuesta.is_success:
            registrador.error("WAHA rechazó el envío (%d)", respuesta.status_code)
            if _es_transitorio(respuesta.status_code):
                respuesta.raise_for_status()
            # Incluye redirecciones (no se siguen): el mensaje no se envió.
            return None
        return _extraer_identificador(respuesta) or IDENTIFICADOR_SIN_DATO

    async def enviar_botones(
        self, telefono: str, texto: str, botones: list[tuple[str, str]]
    ) -> str | None:
        # Sin botones: el texto ya indica responder 1, 2 o 3.
        return await self.enviar_texto(telefono, texto)

    async def descargar_imagen(self, id_imagen: str) -> bytes | None:
        """`id_imagen` es la ruta del archivo en WAHA (/api/files/...), validada en el webhook.

        Devuelve None si la imagen no existe o no es válida; los fallos pasajeros (red, 5xx,
        429) se propagan para que la cola reintente en lugar de responder "sin texto".
        """
        if not ruta_archivo_valida(id_imagen):
            registrador.warning("Ruta de imagen de WAHA no válida: se descarta")
            return None
        partes: list[bytes] = []
        recibidos = 0
        try:
            async with self._cliente.stream("GET", id_imagen) as respuesta:
                if _es_transitorio(respuesta.status_code):
                    raise ErrorTransitorioWaha(f"WAHA respondió {respuesta.status_code}")
                if respuesta.status_code != 200:
                    # WAHA borra los archivos a los pocos minutos (WHATSAPP_FILES_LIFETIME).
                    registrador.warning("WAHA no entregó la imagen (%d)", respuesta.status_code)
                    return None
                async for fragmento in respuesta.aiter_bytes():
                    recibidos += len(fragmento)
                    if recibidos > MAXIMO_BYTES_IMAGEN:
                        registrador.warning("Imagen demasiado grande: se omite el OCR")
                        return None
                    partes.append(fragmento)
        except httpx.HTTPError as error:
            registrador.warning("No se pudo descargar la imagen: %s", type(error).__name__)
            raise ErrorTransitorioWaha("WAHA no respondió al descargar la imagen") from error
        return b"".join(partes)

    async def cerrar(self) -> None:
        await self._cliente.aclose()
