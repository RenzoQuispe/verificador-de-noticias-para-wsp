"""Cola, almacén efímero y repositorio de análisis contra Redis y PostgreSQL reales."""

import asyncio
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
import redis.asyncio as redis_asincrono
from sqlalchemy import delete, text

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import VerificadorAfirmaciones
from verificador_noticias.configuracion.ajustes import AjustesBot, obtener_ajustes
from verificador_noticias.dominio.entidades.mensajeria import (
    MensajeEntrante,
    TipoMensaje,
    TipoRetroalimentacion,
)
from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes
from verificador_noticias.infraestructura.cola.almacen_redis import AlmacenRedis
from verificador_noticias.infraestructura.cola.redis_streams import (
    ColaRedisStreams,
    ConsumidorRedisStreams,
)
from verificador_noticias.infraestructura.persistencia.modelos_orm import Analisis
from verificador_noticias.infraestructura.persistencia.repositorio_analisis import (
    RepositorioAnalisisPostgres,
)
from verificador_noticias.infraestructura.persistencia.sesion import (
    crear_fabrica_sesiones,
    crear_motor,
)

pytestmark = pytest.mark.integracion
AHORA = datetime.now(UTC)


@pytest.fixture
async def redis_aislado():
    obtener_ajustes.cache_clear()
    base = obtener_ajustes().redis
    sufijo = uuid.uuid4().hex[:8]
    ajustes = base.model_copy(
        update={
            "stream_mensajes_entrantes": f"prueba_entrantes_{sufijo}",
            "stream_mensajes_fallidos": f"prueba_fallidos_{sufijo}",
            "grupo_consumidores": f"prueba_grupo_{sufijo}",
            "maximo_reintentos": 2,
            "milisegundos_inactividad_para_reclamar": 1_000,
        }
    )
    cliente = redis_asincrono.from_url(
        ajustes.url, decode_responses=True, socket_connect_timeout=3, socket_timeout=15
    )
    try:
        await cliente.ping()
    except Exception as error:
        await cliente.aclose()
        pytest.skip(f"Redis no disponible: {error}")
    yield cliente, ajustes
    await cliente.delete(ajustes.stream_mensajes_entrantes, ajustes.stream_mensajes_fallidos)
    await cliente.aclose()


def mensaje(id_mensaje: str) -> MensajeEntrante:
    return MensajeEntrante(
        id_mensaje, "seudonimo", TipoMensaje.TEXTO, AHORA, texto="cadena de prueba"
    )


async def test_publicacion_atomica_idempotente_y_consumo(redis_aislado) -> None:
    cliente, ajustes = redis_aislado
    cola = ColaRedisStreams(cliente, ajustes, AjustesBot(segundos_idempotencia=60))
    id_mensaje = f"wamid.{uuid.uuid4()}"

    assert await cola.publicar(mensaje(id_mensaje), "51900000001")
    assert not await cola.publicar(mensaje(id_mensaje), "51900000001")
    assert await cliente.xlen(ajustes.stream_mensajes_entrantes) == 1
    assert 0 < await cliente.ttl(f"telefono:{id_mensaje}") <= 60

    procesados: list[str] = []

    async def procesar(recibido: MensajeEntrante) -> None:
        procesados.append(recibido.id_mensaje)

    consumidor = ConsumidorRedisStreams(cliente, ajustes, "consumidor_prueba")
    await consumidor.asegurar_grupo()
    await consumidor.procesar_una_vez(procesar)

    assert procesados == [id_mensaje]
    pendientes = await cliente.xpending(
        ajustes.stream_mensajes_entrantes, ajustes.grupo_consumidores
    )
    assert pendientes["pending"] == 0
    # Lo confirmado se recorta de inmediato: el texto no queda en Redis tras responder.
    assert await cliente.xlen(ajustes.stream_mensajes_entrantes) == 0
    await cliente.delete(f"recibido:{id_mensaje}", f"telefono:{id_mensaje}")


async def test_fallos_repetidos_terminan_en_fallidos_sin_telefono(redis_aislado) -> None:
    cliente, ajustes = redis_aislado
    cola = ColaRedisStreams(cliente, ajustes, AjustesBot(segundos_idempotencia=60))
    id_mensaje = f"wamid.{uuid.uuid4()}"
    # En WAHA la ruta de la imagen incluye el chat: no debe llegar al stream de fallidos.
    imagen = replace(
        mensaje(id_mensaje),
        tipo=TipoMensaje.IMAGEN,
        id_imagen="/api/files/default/false_51900000001@c.us_AAAA.jpeg",
    )
    await cola.publicar(imagen, "51900000001")

    async def fallar(_: MensajeEntrante) -> None:
        raise RuntimeError("fallo simulado")

    consumidor = ConsumidorRedisStreams(cliente, ajustes, "consumidor_prueba")
    await consumidor.asegurar_grupo()
    await consumidor.procesar_una_vez(fallar)
    await asyncio.sleep(1.1)
    await consumidor.procesar_una_vez(fallar)

    fallidos = await cliente.xrange(ajustes.stream_mensajes_fallidos)
    assert len(fallidos) == 1 and "51900000001" not in str(fallidos)
    assert await cliente.xlen(ajustes.stream_mensajes_entrantes) == 0
    assert await cliente.get(f"telefono:{id_mensaje}") is None
    assert (await cliente.xpending(ajustes.stream_mensajes_entrantes, ajustes.grupo_consumidores))[
        "pending"
    ] == 0
    await cliente.delete(f"recibido:{id_mensaje}")


async def test_limite_de_frecuencia_y_ultimo_analisis(redis_aislado) -> None:
    cliente, _ = redis_aislado
    almacen = AlmacenRedis(
        cliente, AjustesBot(maximo_solicitudes_por_ventana=2, segundos_ventana_solicitudes=60)
    )
    usuario = f"prueba-{uuid.uuid4()}"

    resultados = [await almacen.consumir_cupo(usuario) for _ in range(3)]
    await almacen.guardar_ultimo_analisis(usuario, "analisis-1")

    assert resultados == [True, True, False]
    assert await almacen.obtener_ultimo_analisis(usuario) == "analisis-1"
    await cliente.delete(f"cupo:{usuario}", f"ultimo_analisis:{usuario}")


async def test_repositorio_de_analisis_idempotente_y_aprendizaje_activo() -> None:
    obtener_ajustes.cache_clear()
    motor = crear_motor(obtener_ajustes().postgres)
    try:
        async with motor.connect() as conexion:
            await conexion.execute(text("SELECT 1 FROM analisis LIMIT 1"))
    except Exception as error:
        await motor.dispose()
        pytest.skip(f"PostgreSQL o la migración 0002 no están disponibles: {error}")
    fabrica = crear_fabrica_sesiones(motor)
    repositorio = RepositorioAnalisisPostgres(fabrica)
    resultado = await VerificadorAfirmaciones(
        [], CatalogoFuentes({}, frozenset(), {}, frozenset())
    ).verificar("x y z")
    id_mensaje = f"wamid.{uuid.uuid4()}"
    try:
        primero = await repositorio.guardar_analisis(
            id_mensaje, "usuario", "texto", resultado, AHORA
        )
        repetido = await repositorio.guardar_analisis(
            id_mensaje, "usuario", "texto", resultado, AHORA
        )
        await repositorio.marcar_respuesta_enviada(primero)

        assert primero == repetido
        assert await repositorio.buscar_por_mensaje(id_mensaje) == (primero, True)
        assert await repositorio.pertenece_a_usuario(primero, "usuario")
        assert not await repositorio.pertenece_a_usuario(primero, "otro")
        assert not await repositorio.pertenece_a_usuario("no-es-uuid", "usuario")

        id_boton = f"wamid.{uuid.uuid4()}"
        assert await repositorio.registrar_retroalimentacion(
            primero, id_boton, "usuario", TipoRetroalimentacion.ERROR_ANALISIS, AHORA
        )
        assert not await repositorio.registrar_retroalimentacion(
            primero, id_boton, "usuario", TipoRetroalimentacion.ERROR_ANALISIS, AHORA
        )
        exportados = await repositorio.exportar_aprendizaje_activo(
            [TipoRetroalimentacion.ERROR_ANALISIS]
        )
        assert any(fila["identificador_analisis"] == primero for fila in exportados)
        eliminados = await repositorio.depurar_anteriores_a(AHORA - timedelta(days=3650))
        assert eliminados["analisis"] == 0
    finally:
        async with fabrica() as sesion:
            await sesion.execute(delete(Analisis).where(Analisis.id_mensaje == id_mensaje))
            await sesion.commit()
        await motor.dispose()


async def test_recorte_solo_elimina_entradas_confirmadas_y_fallidos_por_antiguedad(
    redis_aislado,
) -> None:
    cliente, ajustes = redis_aislado
    cola = ColaRedisStreams(cliente, ajustes, AjustesBot(segundos_idempotencia=60))
    identificadores = [f"wamid.{uuid.uuid4()}" for _ in range(3)]
    for identificador in identificadores:
        await cola.publicar(mensaje(identificador), "51900000001")
    consumidor = ConsumidorRedisStreams(cliente, ajustes, "consumidor_prueba")
    await consumidor.asegurar_grupo()

    async def procesar(_: MensajeEntrante) -> None:
        return None

    await consumidor.procesar_una_vez(procesar)
    # Una segunda entrada queda entregada pero sin confirmar (pendiente).
    pendiente = await cliente.xreadgroup(
        ajustes.grupo_consumidores,
        "otro_consumidor",
        {ajustes.stream_mensajes_entrantes: ">"},
        count=1,
    )
    id_pendiente = pendiente[0][1][0][0]
    await consumidor.recortar_confirmadas(id_pendiente)

    restantes = [entrada[0] for entrada in await cliente.xrange(ajustes.stream_mensajes_entrantes)]
    assert restantes[0] == id_pendiente and len(restantes) == 2

    await cliente.xadd(ajustes.stream_mensajes_fallidos, {"datos": "viejo"}, id="1000-0")
    await cliente.xadd(ajustes.stream_mensajes_fallidos, {"datos": "nuevo"})
    assert await consumidor.depurar_fallidos(dias_retencion=1) == 1
    for identificador in identificadores:
        await cliente.delete(f"recibido:{identificador}", f"telefono:{identificador}")
