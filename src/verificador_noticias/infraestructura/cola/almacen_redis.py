"""Estado efímero en Redis: teléfonos para responder, límite por usuario y último análisis.

Todas las claves llevan caducidad: Redis está configurado con `noeviction` para proteger la
cola, así que ninguna clave puede quedar sin vencimiento.
"""

import redis.asyncio as redis_asincrono

from verificador_noticias.configuracion.ajustes import AjustesBot
from verificador_noticias.infraestructura.cola.redis_streams import clave_telefono

PREFIJO_CUPO = "cupo:"
PREFIJO_ULTIMO_ANALISIS = "ultimo_analisis:"


class AlmacenRedis:
    def __init__(self, cliente: redis_asincrono.Redis, ajustes: AjustesBot) -> None:
        self.cliente = cliente
        self.ajustes = ajustes

    async def obtener_telefono(self, id_mensaje: str) -> str | None:
        valor = await self.cliente.get(clave_telefono(id_mensaje))
        return str(valor) if valor is not None else None

    async def olvidar_telefono(self, id_mensaje: str) -> None:
        await self.cliente.delete(clave_telefono(id_mensaje))

    async def consumir_cupo(self, seudonimo_usuario: str) -> bool:
        clave = f"{PREFIJO_CUPO}{seudonimo_usuario}"
        async with self.cliente.pipeline(transaction=True) as tuberia:
            tuberia.incr(clave)
            # NX: la ventana empieza con la primera solicitud y no se renueva con cada una.
            tuberia.expire(clave, self.ajustes.segundos_ventana_solicitudes, nx=True)
            cantidad, _ = await tuberia.execute()
        return int(cantidad) <= self.ajustes.maximo_solicitudes_por_ventana

    async def guardar_ultimo_analisis(self, seudonimo_usuario: str, identificador: str) -> None:
        await self.cliente.set(
            f"{PREFIJO_ULTIMO_ANALISIS}{seudonimo_usuario}",
            identificador,
            ex=self.ajustes.segundos_ultimo_analisis,
        )

    async def obtener_ultimo_analisis(self, seudonimo_usuario: str) -> str | None:
        valor = await self.cliente.get(f"{PREFIJO_ULTIMO_ANALISIS}{seudonimo_usuario}")
        return str(valor) if valor is not None else None
