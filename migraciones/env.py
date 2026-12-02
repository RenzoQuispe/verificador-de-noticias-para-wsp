"""Entorno de Alembic con motor asíncrono; usa la URL de los ajustes de la aplicación."""

import asyncio

from alembic import context
from sqlalchemy.engine import Connection

from verificador_noticias.configuracion.ajustes import obtener_ajustes
from verificador_noticias.infraestructura.persistencia.modelos_orm import Base
from verificador_noticias.infraestructura.persistencia.sesion import crear_motor

metadatos_objetivo = Base.metadata


def ejecutar_migraciones_sin_conexion() -> None:
    context.configure(
        url=obtener_ajustes().postgres.url_asincrona,
        target_metadata=metadatos_objetivo,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _aplicar(conexion: Connection) -> None:
    context.configure(connection=conexion, target_metadata=metadatos_objetivo)
    with context.begin_transaction():
        context.run_migrations()


async def ejecutar_migraciones_con_conexion() -> None:
    motor = crear_motor(obtener_ajustes().postgres)
    async with motor.connect() as conexion:
        await conexion.run_sync(_aplicar)
    await motor.dispose()


if context.is_offline_mode():
    ejecutar_migraciones_sin_conexion()
else:
    asyncio.run(ejecutar_migraciones_con_conexion())
