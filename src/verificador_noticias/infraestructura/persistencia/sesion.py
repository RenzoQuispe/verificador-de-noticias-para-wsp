"""Motor y fábrica de sesiones asíncronas de SQLAlchemy."""

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from verificador_noticias.configuracion.ajustes import AjustesPostgres


def crear_motor(ajustes: AjustesPostgres) -> AsyncEngine:
    return create_async_engine(
        ajustes.url_asincrona, pool_size=ajustes.tamano_pool_conexiones, pool_pre_ping=True
    )


def crear_fabrica_sesiones(motor: AsyncEngine) -> async_sessionmaker:  # type: ignore[type-arg]
    return async_sessionmaker(motor, expire_on_commit=False)
