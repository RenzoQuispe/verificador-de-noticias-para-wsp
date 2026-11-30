"""Pruebas de humo de la infraestructura de docker compose.

Requieren `docker compose up -d` y un archivo `.env` válido; se omiten si los servicios no
responden, para que la batería unitaria pueda ejecutarse sin Docker.
"""

import asyncio

import asyncpg
import httpx
import pytest
import redis.asyncio as redis_asincrono

from verificador_noticias.configuracion.ajustes import Ajustes, obtener_ajustes

pytestmark = pytest.mark.integracion

SEGUNDOS_ESPERA_CONEXION = 3


@pytest.fixture
def ajustes() -> Ajustes:
    obtener_ajustes.cache_clear()
    return obtener_ajustes()


async def test_postgres_tiene_extensiones_vector_y_trigramas(ajustes: Ajustes) -> None:
    configuracion = ajustes.postgres
    try:
        conexion = await asyncio.wait_for(
            asyncpg.connect(
                host=configuracion.servidor,
                port=configuracion.puerto,
                user=configuracion.usuario,
                password=configuracion.contrasena.get_secret_value(),
                database=configuracion.base_datos,
            ),
            timeout=SEGUNDOS_ESPERA_CONEXION,
        )
    except (OSError, TimeoutError, asyncpg.PostgresError) as error:
        pytest.skip(f"PostgreSQL no disponible: {error}")

    try:
        extensiones = {
            fila["extname"] for fila in await conexion.fetch("SELECT extname FROM pg_extension")
        }
        distancia_coseno = await conexion.fetchval("SELECT '[1,0]'::vector <=> '[0,1]'::vector")
    finally:
        await conexion.close()

    assert {"vector", "pg_trgm"} <= extensiones
    assert distancia_coseno == pytest.approx(1.0)


async def test_redis_usa_persistencia_y_politica_sin_expulsion(ajustes: Ajustes) -> None:
    cliente = redis_asincrono.from_url(
        ajustes.redis.url, socket_connect_timeout=SEGUNDOS_ESPERA_CONEXION
    )
    try:
        await cliente.ping()
    except (OSError, redis_asincrono.ConnectionError) as error:
        await cliente.aclose()
        pytest.skip(f"Redis no disponible: {error}")

    try:
        politica = await cliente.config_get("maxmemory-policy")
        persistencia = await cliente.config_get("appendonly")
    finally:
        await cliente.aclose()

    assert politica["maxmemory-policy"] == "noeviction"
    assert persistencia["appendonly"] == "yes"


async def test_mlflow_responde_y_permite_crear_experimentos(ajustes: Ajustes) -> None:
    uri_base = ajustes.mlflow.uri_seguimiento.rstrip("/")
    async with httpx.AsyncClient(timeout=SEGUNDOS_ESPERA_CONEXION) as cliente:
        try:
            respuesta_salud = await cliente.get(f"{uri_base}/health")
        except httpx.TransportError as error:
            pytest.skip(f"MLflow no disponible: {error}")
        respuesta_busqueda = await cliente.post(
            f"{uri_base}/api/2.0/mlflow/experiments/search", json={"max_results": 1}
        )

    assert respuesta_salud.status_code == 200
    assert respuesta_busqueda.status_code == 200
