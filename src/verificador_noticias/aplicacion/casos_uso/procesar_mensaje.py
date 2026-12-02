"""Caso de uso del trabajador: procesar un mensaje de WhatsApp de punta a punta.

Garantías ante la entrega "al menos una vez" de la cola:
    - un mensaje ya analizado y respondido no se vuelve a analizar ni a responder;
    - la retroalimentación se registra una sola vez por mensaje entrante;
    - un botón solo cuenta si el análisis existe y pertenece al mismo usuario.
El teléfono se obtiene del almacén efímero y se olvida al terminar con éxito; si el
procesamiento falla, se conserva para el reintento.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import VerificadorAfirmaciones
from verificador_noticias.aplicacion.formateo_respuesta import (
    MENSAJE_AYUDA,
    MENSAJE_GRACIAS,
    MENSAJE_IMAGEN_SIN_TEXTO,
    MENSAJE_LIMITE,
    MENSAJE_NO_VERIFICABLE,
    MENSAJE_PREGUNTA_UTILIDAD,
    MENSAJE_SIN_OCR,
    formatear_respuesta_whatsapp,
)
from verificador_noticias.dominio.entidades.mensajeria import (
    RETROALIMENTACION_POR_NUMERO,
    TITULOS_RETROALIMENTACION,
    MensajeEntrante,
    TipoMensaje,
    TipoRetroalimentacion,
    construir_id_boton,
    interpretar_id_boton,
)
from verificador_noticias.dominio.puertos.mensajeria import (
    AlmacenEfimero,
    ClasificadorIntencion,
    ExtractorTextoImagen,
    ProveedorMensajeria,
    RepositorioAnalisis,
)
from verificador_noticias.procesamiento_texto.similitud import normalizar_para_comparar

registrador = logging.getLogger(__name__)

DECISION_NO_VERIFICABLE = "no_verificable"
SALUDOS = frozenset(
    {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "ayuda", "menu"}
)


class ProcesadorMensajes:
    def __init__(
        self,
        verificador: VerificadorAfirmaciones,
        gatekeeper: ClasificadorIntencion,
        proveedor: ProveedorMensajeria,
        almacen: AlmacenEfimero,
        repositorio: RepositorioAnalisis,
        extractor_imagen: ExtractorTextoImagen | None = None,
        reloj: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.verificador = verificador
        self.gatekeeper = gatekeeper
        self.proveedor = proveedor
        self.almacen = almacen
        self.repositorio = repositorio
        self.extractor_imagen = extractor_imagen
        self.reloj = reloj

    async def procesar(self, mensaje: MensajeEntrante) -> None:
        telefono = await self.almacen.obtener_telefono(mensaje.id_mensaje)
        if telefono is None:
            registrador.warning(
                "Mensaje %s sin teléfono vigente: no se puede responder", mensaje.id_mensaje
            )
            return
        if mensaje.tipo is TipoMensaje.RESPUESTA_BOTON:
            await self._procesar_boton(mensaje, telefono)
        elif mensaje.tipo is TipoMensaje.IMAGEN:
            await self._procesar_imagen(mensaje, telefono)
        elif mensaje.tipo is TipoMensaje.TEXTO:
            await self._procesar_texto(mensaje, telefono, mensaje.texto)
        else:
            await self.proveedor.enviar_texto(telefono, MENSAJE_AYUDA)
        await self.almacen.olvidar_telefono(mensaje.id_mensaje)

    async def _registrar(
        self,
        mensaje: MensajeEntrante,
        telefono: str,
        identificador: str,
        tipo: TipoRetroalimentacion,
    ) -> None:
        if not await self.repositorio.pertenece_a_usuario(identificador, mensaje.seudonimo_usuario):
            registrador.warning(
                "Retroalimentación sobre un análisis ajeno o inexistente: se ignora"
            )
            return
        nueva = await self.repositorio.registrar_retroalimentacion(
            identificador, mensaje.id_mensaje, mensaje.seudonimo_usuario, tipo, self.reloj()
        )
        if nueva:
            await self.proveedor.enviar_texto(telefono, MENSAJE_GRACIAS)

    async def _procesar_boton(self, mensaje: MensajeEntrante, telefono: str) -> None:
        interpretado = interpretar_id_boton(mensaje.id_boton or "")
        if interpretado is None:
            registrador.warning("Botón con identificador no válido: se ignora")
            return
        tipo, identificador = interpretado
        await self._registrar(mensaje, telefono, identificador, tipo)

    async def _procesar_imagen(self, mensaje: MensajeEntrante, telefono: str) -> None:
        if self.extractor_imagen is None or mensaje.id_imagen is None:
            await self.proveedor.enviar_texto(telefono, MENSAJE_SIN_OCR)
            return
        imagen = await self.proveedor.descargar_imagen(mensaje.id_imagen)
        texto = await self.extractor_imagen.extraer_texto(imagen) if imagen else None
        texto_completo = " ".join(parte for parte in (texto or "", mensaje.texto) if parte).strip()
        if not texto_completo:
            await self.proveedor.enviar_texto(telefono, MENSAJE_IMAGEN_SIN_TEXTO)
            return
        await self._procesar_texto(mensaje, telefono, texto_completo)

    async def _procesar_texto(self, mensaje: MensajeEntrante, telefono: str, texto: str) -> None:
        contenido = texto.strip()
        if contenido in RETROALIMENTACION_POR_NUMERO:
            identificador = await self.almacen.obtener_ultimo_analisis(mensaje.seudonimo_usuario)
            if identificador is not None:
                await self._registrar(
                    mensaje, telefono, identificador, RETROALIMENTACION_POR_NUMERO[contenido]
                )
                return
        if normalizar_para_comparar(contenido).strip(" !.?¿¡") in SALUDOS or not contenido:
            await self.proveedor.enviar_texto(telefono, MENSAJE_AYUDA)
            return

        previo = await self.repositorio.buscar_por_mensaje(mensaje.id_mensaje)
        if previo is not None and previo[1]:
            registrador.info(
                "Mensaje %s ya respondido: se omite (entrega repetida)", mensaje.id_mensaje
            )
            return
        if previo is None and not await self.almacen.consumir_cupo(mensaje.seudonimo_usuario):
            await self.proveedor.enviar_texto(telefono, MENSAJE_LIMITE)
            return
        if self.gatekeeper.clasificar_decision(contenido) == DECISION_NO_VERIFICABLE:
            await self.proveedor.enviar_texto(telefono, MENSAJE_NO_VERIFICABLE)
            return

        resultado = await self.verificador.verificar(contenido)
        identificador = (
            previo[0]
            if previo is not None
            else await self.repositorio.guardar_analisis(
                mensaje.id_mensaje,
                mensaje.seudonimo_usuario,
                normalizar_para_comparar(contenido),
                resultado,
                self.reloj(),
            )
        )
        id_respuesta = await self.proveedor.enviar_texto(
            telefono, formatear_respuesta_whatsapp(resultado, mensaje.reenviado_muchas_veces)
        )
        if id_respuesta is None:
            # Rechazo permanente de Meta (p. ej., destinatario no autorizado): reintentar no sirve,
            # pero el análisis no debe figurar como respondido.
            registrador.error("WhatsApp rechazó la respuesta del análisis %s", identificador)
            return
        await self.proveedor.enviar_botones(
            telefono,
            MENSAJE_PREGUNTA_UTILIDAD,
            [
                (construir_id_boton(tipo, identificador), titulo)
                for tipo, titulo in TITULOS_RETROALIMENTACION.items()
            ],
        )
        await self.repositorio.marcar_respuesta_enviada(identificador, id_respuesta)
        await self.almacen.guardar_ultimo_analisis(mensaje.seudonimo_usuario, identificador)
