"""Cola de mensajes sobre Redis Streams con grupos de consumidores.

Publicación atómica (script Lua): la marca de idempotencia, el teléfono con caducidad y la
entrada del stream se escriben juntos, así un fallo entre pasos no puede dejar un mensaje
marcado como recibido pero nunca encolado.

Consumo con entrega "al menos una vez": se confirma (XACK) solo después de procesar. Los
mensajes de un trabajador caído se reclaman con XAUTOCLAIM, y tras `maximo_reintentos`
entregas fallidas pasan al stream de fallidos, sin el teléfono.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import cast

import redis.asyncio as redis_asincrono
from redis.exceptions import ResponseError

from verificador_noticias.configuracion.ajustes import AjustesBot, AjustesRedis
from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante
from verificador_noticias.infraestructura.cola.serializacion import json_a_mensaje, mensaje_a_json

registrador = logging.getLogger(__name__)

CAMPO_DATOS = "datos"
PREFIJO_IDEMPOTENCIA = "recibido:"
PREFIJO_TELEFONO = "telefono:"
MILISEGUNDOS_BLOQUEO_LECTURA = 5_000

# Sin MAXLEN al publicar: recortar por longitud podría borrar entradas aún no confirmadas.
# El consumidor recorta después solo lo ya confirmado (XTRIM MINID).
SCRIPT_PUBLICAR = """
if redis.call('SET', KEYS[1], '1', 'NX', 'EX', ARGV[1]) then
    redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[1])
    redis.call('XADD', KEYS[3], '*', 'datos', ARGV[3])
    return 1
end
return 0
"""

ProcesarMensaje = Callable[[MensajeEntrante], Awaitable[None]]


def siguiente_id_stream(id_entrada: str) -> str:
    milisegundos, secuencia = id_entrada.split("-")
    return f"{milisegundos}-{int(secuencia) + 1}"


def clave_telefono(id_mensaje: str) -> str:
    return f"{PREFIJO_TELEFONO}{id_mensaje}"


class ColaRedisStreams:
    def __init__(
        self, cliente: redis_asincrono.Redis, ajustes_redis: AjustesRedis, ajustes_bot: AjustesBot
    ) -> None:
        self.cliente = cliente
        self.ajustes_redis = ajustes_redis
        self.ajustes_bot = ajustes_bot
        self._script_publicar = cliente.register_script(SCRIPT_PUBLICAR)

    async def publicar(self, mensaje: MensajeEntrante, telefono: str) -> bool:
        resultado = await self._script_publicar(
            keys=[
                f"{PREFIJO_IDEMPOTENCIA}{mensaje.id_mensaje}",
                clave_telefono(mensaje.id_mensaje),
                self.ajustes_redis.stream_mensajes_entrantes,
            ],
            args=[self.ajustes_bot.segundos_idempotencia, telefono, mensaje_a_json(mensaje)],
        )
        return bool(resultado)


class ConsumidorRedisStreams:
    def __init__(
        self, cliente: redis_asincrono.Redis, ajustes_redis: AjustesRedis, nombre_consumidor: str
    ) -> None:
        self.cliente = cliente
        self.ajustes = ajustes_redis
        self.nombre_consumidor = nombre_consumidor
        self._detenido = asyncio.Event()

    def detener(self) -> None:
        self._detenido.set()

    async def asegurar_grupo(self) -> None:
        try:
            await self.cliente.xgroup_create(
                self.ajustes.stream_mensajes_entrantes,
                self.ajustes.grupo_consumidores,
                id="0",
                mkstream=True,
            )
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise

    async def _veces_entregado(self, id_entrada: str) -> int:
        pendientes = await self.cliente.xpending_range(
            self.ajustes.stream_mensajes_entrantes,
            self.ajustes.grupo_consumidores,
            min=id_entrada,
            max=id_entrada,
            count=1,
        )
        return int(pendientes[0]["times_delivered"]) if pendientes else 1

    async def _mover_a_fallidos(self, id_entrada: str, datos: str, error: Exception) -> None:
        mensaje = json_a_mensaje(datos)
        # La referencia a la imagen ya no sirve (el proveedor la borra) y en WAHA incluye el chat.
        sin_referencias = mensaje_a_json(replace(mensaje, id_imagen=None))
        await self.cliente.xadd(
            self.ajustes.stream_mensajes_fallidos,
            {CAMPO_DATOS: sin_referencias, "error": type(error).__name__},
            maxlen=self.ajustes.longitud_maxima_stream,
            approximate=True,
        )
        await self.cliente.delete(clave_telefono(mensaje.id_mensaje))
        await self.cliente.xack(
            self.ajustes.stream_mensajes_entrantes, self.ajustes.grupo_consumidores, id_entrada
        )
        registrador.error(
            "Mensaje %s movido a fallidos tras reintentos: %s", mensaje.id_mensaje, error
        )

    async def _procesar_entrada(
        self, id_entrada: str, campos: dict[str, str], procesar: ProcesarMensaje
    ) -> None:
        datos = campos.get(CAMPO_DATOS, "")
        try:
            await procesar(json_a_mensaje(datos))
        except Exception as error:
            entregas = await self._veces_entregado(id_entrada)
            registrador.warning(
                "Fallo al procesar %s (entrega %d): %s", id_entrada, entregas, error
            )
            if entregas >= self.ajustes.maximo_reintentos:
                await self._mover_a_fallidos(id_entrada, datos, error)
                await self.recortar_confirmadas(id_entrada)
            return
        await self.cliente.xack(
            self.ajustes.stream_mensajes_entrantes, self.ajustes.grupo_consumidores, id_entrada
        )
        # Se recorta tras cada confirmación: el texto y la referencia a la imagen (que en WAHA
        # incluye el chat) no deben quedar en Redis después de responder. Con el volumen del bot,
        # XPENDING más XTRIM por mensaje es un costo despreciable.
        await self.recortar_confirmadas(id_entrada)

    async def recortar_confirmadas(self, ultima_confirmada: str) -> None:
        """Elimina del stream lo anterior a la entrada pendiente más antigua (ya confirmado)."""
        resumen = await self.cliente.xpending(
            self.ajustes.stream_mensajes_entrantes, self.ajustes.grupo_consumidores
        )
        # MINID conserva las entradas con ID mayor o igual al límite: sin pendientes, el límite
        # es el ID siguiente al último confirmado para que también este se elimine.
        limite = (
            resumen["min"]
            if resumen and resumen.get("pending")
            else siguiente_id_stream(ultima_confirmada)
        )
        # Recorte exacto: el aproximado (por defecto en redis-py) no actúa en streams pequeños.
        await self.cliente.xtrim(
            self.ajustes.stream_mensajes_entrantes, minid=limite, approximate=False
        )

    async def depurar_fallidos(self, dias_retencion: int) -> int:
        """Los IDs de Redis Streams empiezan con milisegundos: MINID recorta por fecha."""
        limite_ms = int((time.time() - dias_retencion * 86_400) * 1000)
        recortadas = await self.cliente.xtrim(
            self.ajustes.stream_mensajes_fallidos, minid=f"{limite_ms}-0", approximate=False
        )
        return int(recortadas)

    async def procesar_una_vez(self, procesar: ProcesarMensaje) -> int:
        """Reclama pendientes abandonados y lee nuevos; devuelve cuántas entradas procesó."""
        procesadas = 0
        respuesta_reclamo = await self.cliente.xautoclaim(
            self.ajustes.stream_mensajes_entrantes,
            self.ajustes.grupo_consumidores,
            self.nombre_consumidor,
            min_idle_time=self.ajustes.milisegundos_inactividad_para_reclamar,
            start_id="0-0",
            count=10,
        )
        reclamadas = cast(list[tuple[str, dict[str, str]]], respuesta_reclamo[1])
        for id_entrada, campos in reclamadas:
            if campos:
                await self._procesar_entrada(id_entrada, campos, procesar)
                procesadas += 1
        respuesta = await self.cliente.xreadgroup(
            self.ajustes.grupo_consumidores,
            self.nombre_consumidor,
            {self.ajustes.stream_mensajes_entrantes: ">"},
            count=1,
            block=MILISEGUNDOS_BLOQUEO_LECTURA,
        )
        lecturas = cast(list[tuple[str, list[tuple[str, dict[str, str]]]]], respuesta or [])
        for _, entradas in lecturas:
            for id_entrada, campos in entradas:
                await self._procesar_entrada(id_entrada, campos, procesar)
                procesadas += 1
        return procesadas

    async def consumir(self, procesar: ProcesarMensaje) -> None:
        await self.asegurar_grupo()
        registrador.info("Trabajador %s escuchando la cola", self.nombre_consumidor)
        while not self._detenido.is_set():
            await self.procesar_una_vez(procesar)
