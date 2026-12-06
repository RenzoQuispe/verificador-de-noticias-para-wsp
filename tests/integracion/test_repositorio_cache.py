"""Repositorio del caché contra PostgreSQL con pgvector (requiere `alembic upgrade head`)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, text

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import VerificadorAfirmaciones
from verificador_noticias.configuracion.ajustes import obtener_ajustes
from verificador_noticias.dominio.puertos.verificacion import RegistroCache
from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes
from verificador_noticias.infraestructura.persistencia.modelos_orm import VerificacionCache
from verificador_noticias.infraestructura.persistencia.repositorio_cache import (
    RepositorioCachePostgres,
)
from verificador_noticias.infraestructura.persistencia.sesion import (
    crear_fabrica_sesiones,
    crear_motor,
)
from verificador_noticias.procesamiento_texto.representacion_cache import (
    VERSION_REPRESENTACION,
    vectorizar_para_cache,
)

pytestmark = pytest.mark.integracion
AHORA = datetime.now(UTC)


async def test_guardar_buscar_por_huella_similares_y_recurrencias() -> None:
    obtener_ajustes.cache_clear()
    motor = crear_motor(obtener_ajustes().postgres)
    try:
        async with motor.connect() as conexion:
            await conexion.execute(text("SELECT 1 FROM verificaciones_cache LIMIT 1"))
    except Exception as error:
        await motor.dispose()
        pytest.skip(f"PostgreSQL o la migración no están disponibles: {error}")

    fabrica = crear_fabrica_sesiones(motor)
    repositorio = RepositorioCachePostgres(fabrica)
    texto = (
        f"Cadena de prueba de integración {uuid.uuid4()}: "
        "el MTC prohíbe circular en mototaxi en Lima"
    )
    resultado = await VerificadorAfirmaciones(
        [], CatalogoFuentes({}, frozenset(), {}, frozenset())
    ).verificar(texto)
    identificador = str(uuid.uuid4())
    registro = RegistroCache(
        identificador,
        f"prueba-{identificador}",
        texto.lower(),
        resultado,
        VERSION_REPRESENTACION,
        AHORA,
        AHORA + timedelta(hours=1),
        0,
    )
    try:
        await repositorio.guardar(registro, vectorizar_para_cache(texto).tolist())

        encontrado = await repositorio.buscar_por_huella(registro.huella_texto, AHORA)
        similares = await repositorio.buscar_similares(
            vectorizar_para_cache(texto).tolist(), VERSION_REPRESENTACION, AHORA, 1
        )
        vencido = await repositorio.buscar_por_huella(
            registro.huella_texto, AHORA + timedelta(hours=2)
        )

        assert encontrado is not None and encontrado.resultado == resultado
        assert similares[0][0].identificador == identificador
        assert similares[0][1] == pytest.approx(1.0, abs=1e-4)
        assert vencido is None
        assert await repositorio.registrar_recurrencia(identificador, AHORA) == 1
    finally:
        async with fabrica() as sesion:
            await sesion.execute(
                delete(VerificacionCache).where(
                    VerificacionCache.identificador == uuid.UUID(identificador)
                )
            )
            await sesion.commit()
        await motor.dispose()
