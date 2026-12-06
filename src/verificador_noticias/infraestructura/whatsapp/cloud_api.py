"""Cliente de envío de WhatsApp Cloud API (API Graph de Meta).

Las URLs pertenecen a Meta y son fijas (no las aporta el usuario), por eso se usa un cliente
httpx normal y no el cliente contra SSRF. El token nunca se escribe en los registros.
"""

import logging
from typing import Any
from urllib.parse import urlsplit

import httpx

from verificador_noticias.configuracion.ajustes import AjustesWhatsapp

registrador = logging.getLogger(__name__)

LONGITUD_MAXIMA_TEXTO = 4_096
LONGITUD_MAXIMA_CUERPO_INTERACTIVO = 1_024
LONGITUD_MAXIMA_TITULO_BOTON = 20
MAXIMO_BOTONES = 3
MAXIMO_BYTES_IMAGEN = 5 * 1024 * 1024


SUFIJOS_HOSTS_META = (".fbsbx.com", ".facebook.com", ".fbcdn.net", ".whatsapp.net")


def es_url_de_meta(url: str) -> bool:
    partes = urlsplit(url)
    anfitrion = (partes.hostname or "").lower()
    return partes.scheme == "https" and any(
        anfitrion.endswith(sufijo) for sufijo in SUFIJOS_HOSTS_META
    )


class ClienteCloudApi:
    def __init__(
        self, ajustes: AjustesWhatsapp, transporte: httpx.AsyncBaseTransport | None = None
    ) -> None:
        token = (
            ajustes.cloud_api_token_acceso.get_secret_value()
            if ajustes.cloud_api_token_acceso
            else ""
        )
        self._url_mensajes = (
            f"{ajustes.cloud_api_url_base}/{ajustes.cloud_api_version_graph}/"
            f"{ajustes.cloud_api_id_numero_telefono}/messages"
        )
        self._url_base_versionada = (
            f"{ajustes.cloud_api_url_base}/{ajustes.cloud_api_version_graph}"
        )
        self._cliente = httpx.AsyncClient(
            timeout=15.0, headers={"Authorization": f"Bearer {token}"}, transport=transporte
        )

    async def _enviar(self, carga: dict[str, Any]) -> str | None:
        try:
            respuesta = await self._cliente.post(self._url_mensajes, json=carga)
        except httpx.HTTPError as error:
            registrador.error("No se pudo contactar a WhatsApp Cloud API: %s", type(error).__name__)
            raise
        if respuesta.status_code >= 400:
            detalle = respuesta.json().get("error", {}) if respuesta.content else {}
            registrador.error(
                "WhatsApp rechazó el envío (%d, código %s): %s",
                respuesta.status_code,
                detalle.get("code"),
                detalle.get("message"),
            )
            # Errores 5xx son transitorios: se propagan para que la cola reintente.
            if respuesta.status_code >= 500:
                respuesta.raise_for_status()
            return None
        mensajes = respuesta.json().get("messages", [])
        return str(mensajes[0]["id"]) if mensajes else None

    async def enviar_texto(self, telefono: str, texto: str) -> str | None:
        return await self._enviar(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": telefono,
                "type": "text",
                "text": {"preview_url": False, "body": texto[:LONGITUD_MAXIMA_TEXTO]},
            }
        )

    async def enviar_botones(
        self, telefono: str, texto: str, botones: list[tuple[str, str]]
    ) -> str | None:
        return await self._enviar(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": telefono,
                "type": "interactive",
                "interactive": {
                    "type": "button",
                    "body": {"text": texto[:LONGITUD_MAXIMA_CUERPO_INTERACTIVO]},
                    "action": {
                        "buttons": [
                            {
                                "type": "reply",
                                "reply": {
                                    "id": id_boton,
                                    "title": titulo[:LONGITUD_MAXIMA_TITULO_BOTON],
                                },
                            }
                            for id_boton, titulo in botones[:MAXIMO_BOTONES]
                        ]
                    },
                },
            }
        )

    async def descargar_imagen(self, id_imagen: str) -> bytes | None:
        """Dos pasos: consultar la URL temporal del archivo y descargarlo con el mismo token."""
        try:
            metadatos = await self._cliente.get(f"{self._url_base_versionada}/{id_imagen}")
            if metadatos.status_code != 200:
                return None
            datos = metadatos.json()
            if int(datos.get("file_size", 0)) > MAXIMO_BYTES_IMAGEN:
                registrador.warning("Imagen demasiado grande: se omite el OCR")
                return None
            url_archivo = str(datos["url"])
            if not es_url_de_meta(url_archivo):
                # El cliente lleva el token: nunca se envía a un host que no sea de Meta.
                registrador.warning("URL de imagen fuera de los dominios de Meta: se descarta")
                return None
            archivo = await self._cliente.get(url_archivo)
        except (httpx.HTTPError, KeyError, ValueError) as error:
            registrador.warning("No se pudo descargar la imagen: %s", type(error).__name__)
            return None
        if archivo.status_code != 200 or len(archivo.content) > MAXIMO_BYTES_IMAGEN:
            return None
        return archivo.content

    async def cerrar(self) -> None:
        await self._cliente.aclose()
