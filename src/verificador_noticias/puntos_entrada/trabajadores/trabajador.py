"""Trabajador que consume la cola, verifica los mensajes y responde por WhatsApp."""

import asyncio
import logging
import signal
from datetime import UTC, datetime, timedelta

import redis.asyncio as redis_asincrono

from verificador_noticias.aplicacion.casos_uso.procesar_mensaje import ProcesadorMensajes
from verificador_noticias.configuracion.ajustes import Ajustes, AjustesWhatsapp
from verificador_noticias.inferencia.clasificadores import AdaptadorGatekeeper
from verificador_noticias.inferencia.gatekeeper import ClasificadorGatekeeper
from verificador_noticias.infraestructura.cola.almacen_redis import AlmacenRedis
from verificador_noticias.infraestructura.cola.redis_streams import ConsumidorRedisStreams
from verificador_noticias.infraestructura.ocr.tesseract import (
    ExtractorTesseract,
    tesseract_disponible,
)
from verificador_noticias.infraestructura.persistencia.repositorio_analisis import (
    RepositorioAnalisisPostgres,
)
from verificador_noticias.infraestructura.persistencia.sesion import (
    crear_fabrica_sesiones,
    crear_motor,
)
from verificador_noticias.infraestructura.whatsapp.cliente_waha import ClienteWaha
from verificador_noticias.infraestructura.whatsapp.cloud_api import ClienteCloudApi
from verificador_noticias.puntos_entrada.ensamblaje import construir_verificador

registrador = logging.getLogger(__name__)
SEGUNDOS_ENTRE_DEPURACIONES = 24 * 3600


def crear_proveedor_mensajeria(ajustes: AjustesWhatsapp) -> ClienteCloudApi | ClienteWaha:
    if ajustes.proveedor == "waha":
        return ClienteWaha(ajustes)
    return ClienteCloudApi(ajustes)


async def depurar_periodicamente(
    repositorio: RepositorioAnalisisPostgres,
    consumidor: ConsumidorRedisStreams,
    dias_retencion: int,
) -> None:
    """Aplica la retención al iniciar y luego una vez al día: análisis, caché vencido y fallidos."""
    while True:
        try:
            limite = datetime.now(UTC) - timedelta(days=dias_retencion)
            eliminados = await repositorio.depurar_anteriores_a(limite)
            fallidos = await consumidor.depurar_fallidos(dias_retencion)
            registrador.info(
                "Retención aplicada: %s, fallidos eliminados: %d", eliminados, fallidos
            )
        except Exception as error:
            registrador.warning("No se pudo aplicar la retención: %s", error)
        await asyncio.sleep(SEGUNDOS_ENTRE_DEPURACIONES)


async def ejecutar_trabajador(ajustes: Ajustes) -> None:
    faltantes = ajustes.whatsapp.credenciales_faltantes()
    if faltantes:
        raise RuntimeError(
            f"Faltan credenciales de WhatsApp ({ajustes.whatsapp.proveedor}): "
            + ", ".join(faltantes)
        )
    # El tiempo de lectura debe superar el bloqueo de XREADGROUP (5 s) para no cortar la espera.
    cliente_redis = redis_asincrono.from_url(
        ajustes.redis.url, decode_responses=True, socket_connect_timeout=5, socket_timeout=15
    )
    motor = crear_motor(ajustes.postgres)
    fabrica = crear_fabrica_sesiones(motor)
    ensamblado = construir_verificador(ajustes, fabrica_sesiones=fabrica)
    proveedor = crear_proveedor_mensajeria(ajustes.whatsapp)
    extractor = ExtractorTesseract() if tesseract_disponible() else None
    if extractor is None:
        registrador.warning("Tesseract no está instalado: las imágenes recibirán un aviso")
    repositorio = RepositorioAnalisisPostgres(fabrica)
    procesador = ProcesadorMensajes(
        verificador=ensamblado.verificador,
        gatekeeper=AdaptadorGatekeeper(
            ClasificadorGatekeeper.cargar(ajustes.aprendizaje.directorio_artefactos / "gatekeeper")
        ),
        proveedor=proveedor,
        almacen=AlmacenRedis(cliente_redis, ajustes.bot),
        repositorio=repositorio,
        extractor_imagen=extractor,
    )
    consumidor = ConsumidorRedisStreams(cliente_redis, ajustes.redis, ajustes.bot.nombre_consumidor)
    bucle = asyncio.get_running_loop()
    for senal in (signal.SIGINT, signal.SIGTERM):
        bucle.add_signal_handler(senal, consumidor.detener)
    tarea_depuracion = asyncio.create_task(
        depurar_periodicamente(repositorio, consumidor, ajustes.privacidad.dias_retencion_mensajes)
    )
    try:
        # Un mensaje a la vez: los modelos y el OCR comparten la poca memoria disponible.
        await consumidor.consumir(procesador.procesar)
    finally:
        tarea_depuracion.cancel()
        registrador.info("Deteniendo el trabajador")
        await proveedor.cerrar()
        await ensamblado.cerrar()
        await cliente_redis.aclose()
        await motor.dispose()
