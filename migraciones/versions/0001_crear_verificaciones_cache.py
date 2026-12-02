"""Crea la tabla del caché de cadenas repetidas con índice HNSW de pgvector.

Revisión: 0001
Revisión anterior: ninguna
Fecha: 2026-12-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # La extensión la crea el superusuario en la inicialización de Docker; aquí solo se verifica.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "verificaciones_cache",
        sa.Column("identificador", sa.Uuid(), primary_key=True),
        sa.Column("huella_texto", sa.String(64), nullable=False, unique=True),
        sa.Column("texto_normalizado", sa.Text(), nullable=False),
        sa.Column("vector", Vector(1024), nullable=False),
        sa.Column("version_representacion", sa.String(64), nullable=False),
        sa.Column("categoria", sa.String(32), nullable=False),
        sa.Column("probabilidad_falsa", sa.Float(), nullable=False),
        sa.Column("resultado", postgresql.JSONB(), nullable=False),
        sa.Column("version_verificador", sa.String(64), nullable=False),
        sa.Column("creado_en", sa.DateTime(timezone=True), nullable=False),
        sa.Column("vigente_hasta", sa.DateTime(timezone=True), nullable=False),
        sa.Column("recurrencias", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("ultima_consulta_en", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_verificaciones_cache_vigente_hasta", "verificaciones_cache", ["vigente_hasta"]
    )
    op.create_index(
        "ix_verificaciones_cache_version", "verificaciones_cache", ["version_representacion"]
    )
    op.create_index(
        "ix_verificaciones_cache_vector_hnsw",
        "verificaciones_cache",
        ["vector"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"vector": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_table("verificaciones_cache")
