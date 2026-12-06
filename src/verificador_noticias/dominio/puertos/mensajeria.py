"""Puertos de mensajería, cola, almacenamiento efímero, OCR y persistencia de análisis."""

from datetime import datetime
from typing import Protocol

from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante, TipoRetroalimentacion
from verificador_noticias.dominio.entidades.verificacion import ResultadoAnalisis


class ProveedorMensajeria(Protocol):
    async def enviar_texto(self, telefono: str, texto: str) -> str | None:
        """Envía un texto; devuelve un identificador del envío o None si el proveedor lo rechazó
        de forma definitiva. Los errores transitorios se propagan para que la cola reintente."""
        ...

    async def enviar_botones(
        self, telefono: str, texto: str, botones: list[tuple[str, str]]
    ) -> str | None: ...

    async def descargar_imagen(self, id_imagen: str) -> bytes | None: ...


class ExtractorTextoImagen(Protocol):
    async def extraer_texto(self, imagen: bytes) -> str | None: ...


class AlmacenEfimero(Protocol):
    """Estado de corta duración (Redis): teléfonos para responder, límites y último análisis."""

    async def obtener_telefono(self, id_mensaje: str) -> str | None: ...

    async def olvidar_telefono(self, id_mensaje: str) -> None: ...

    async def consumir_cupo(self, seudonimo_usuario: str) -> bool:
        """Registra una solicitud; devuelve False si el usuario superó su límite."""
        ...

    async def guardar_ultimo_analisis(self, seudonimo_usuario: str, identificador: str) -> None: ...

    async def obtener_ultimo_analisis(self, seudonimo_usuario: str) -> str | None: ...


class RepositorioAnalisis(Protocol):
    async def buscar_por_mensaje(self, id_mensaje: str) -> tuple[str, bool] | None:
        """Identificador del análisis ya hecho para ese mensaje y si su respuesta se envió."""
        ...

    async def guardar_analisis(
        self,
        id_mensaje: str,
        seudonimo_usuario: str,
        texto_normalizado: str,
        resultado: ResultadoAnalisis,
        creado_en: datetime,
    ) -> str: ...

    async def marcar_respuesta_enviada(self, identificador: str) -> None: ...

    async def pertenece_a_usuario(self, identificador: str, seudonimo_usuario: str) -> bool: ...

    async def registrar_retroalimentacion(
        self,
        identificador_analisis: str,
        id_mensaje: str,
        seudonimo_usuario: str,
        tipo: TipoRetroalimentacion,
        creado_en: datetime,
    ) -> bool:
        """Devuelve False si esa retroalimentación ya estaba registrada (mensaje repetido)."""
        ...


class ClasificadorIntencion(Protocol):
    """Gatekeeper: decide si un mensaje contiene una afirmación que amerita verificación."""

    def clasificar_decision(self, texto: str) -> str: ...


class ColaMensajes(Protocol):
    async def publicar(self, mensaje: MensajeEntrante, telefono: str) -> bool:
        """Encola de forma atómica con la marca de idempotencia; False si ya se había recibido."""
        ...
