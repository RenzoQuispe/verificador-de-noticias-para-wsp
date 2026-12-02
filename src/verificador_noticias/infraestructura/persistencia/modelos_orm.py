"""Tablas de PostgreSQL. Las migraciones se gestionan con Alembic (directorio migraciones/)."""

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from verificador_noticias.procesamiento_texto.representacion_cache import DIMENSION_VECTOR


class Base(DeclarativeBase):
    pass


class VerificacionCache(Base):
    """Veredictos reutilizables para cadenas repetidas.

    `texto_normalizado` guarda el contenido de la cadena (no el remitente) para la segunda etapa
    de comparación; las filas vencidas se eliminan según la política de retención.
    """

    __tablename__ = "verificaciones_cache"

    identificador: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    huella_texto: Mapped[str] = mapped_column(String(64), unique=True)
    texto_normalizado: Mapped[str] = mapped_column(Text)
    vector: Mapped[list[float]] = mapped_column(Vector(DIMENSION_VECTOR))
    version_representacion: Mapped[str] = mapped_column(String(64))
    categoria: Mapped[str] = mapped_column(String(32))
    probabilidad_falsa: Mapped[float] = mapped_column(Float)
    resultado: Mapped[dict[str, Any]] = mapped_column(JSONB)
    version_verificador: Mapped[str] = mapped_column(String(64))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    vigente_hasta: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    recurrencias: Mapped[int] = mapped_column(Integer, default=0)
    ultima_consulta_en: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("ix_verificaciones_cache_vigente_hasta", "vigente_hasta"),
        Index("ix_verificaciones_cache_version", "version_representacion"),
        Index(
            "ix_verificaciones_cache_vector_hnsw",
            "vector",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
    )


class Analisis(Base):
    """Análisis enviados a usuarios. `texto_normalizado` alimenta el aprendizaje activo: se
    protege como dato personal y se elimina al vencer la retención."""

    __tablename__ = "analisis"

    identificador: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Único: una entrega repetida del mismo mensaje no genera un segundo análisis.
    id_mensaje: Mapped[str] = mapped_column(String(128), unique=True)
    seudonimo_usuario: Mapped[str] = mapped_column(String(64))
    texto_normalizado: Mapped[str] = mapped_column(Text)
    categoria: Mapped[str] = mapped_column(String(32))
    probabilidad_falsa: Mapped[float] = mapped_column(Float)
    resultado: Mapped[dict[str, Any]] = mapped_column(JSONB)
    version_verificador: Mapped[str] = mapped_column(String(64))
    desde_cache: Mapped[bool] = mapped_column(default=False)
    respuesta_enviada: Mapped[bool] = mapped_column(default=False)
    id_mensaje_respuesta: Mapped[str | None] = mapped_column(String(128), nullable=True)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index("ix_analisis_seudonimo_usuario", "seudonimo_usuario"),
        Index("ix_analisis_creado_en", "creado_en"),
    )


class Retroalimentacion(Base):
    """Respuestas de los usuarios a los botones; la cola de aprendizaje activo sale de aquí."""

    __tablename__ = "retroalimentacion"

    identificador: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    identificador_analisis: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("analisis.identificador", ondelete="CASCADE")
    )
    # Único: el mismo toque de botón reentregado no se cuenta dos veces.
    id_mensaje: Mapped[str] = mapped_column(String(128), unique=True)
    seudonimo_usuario: Mapped[str] = mapped_column(String(64))
    tipo: Mapped[str] = mapped_column(String(32))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_retroalimentacion_tipo", "tipo"),)
