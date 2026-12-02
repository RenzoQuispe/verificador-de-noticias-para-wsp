"""Crea las tablas de análisis enviados y de retroalimentación de los usuarios.

Revisión: 0002
Revisión anterior: 0001
Fecha: 2026-12-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "analisis",
        sa.Column("identificador", sa.Uuid(), primary_key=True),
        sa.Column("id_mensaje", sa.String(128), nullable=False, unique=True),
        sa.Column("seudonimo_usuario", sa.String(64), nullable=False),
        sa.Column("texto_normalizado", sa.Text(), nullable=False),
        sa.Column("categoria", sa.String(32), nullable=False),
        sa.Column("probabilidad_falsa", sa.Float(), nullable=False),
        sa.Column("resultado", postgresql.JSONB(), nullable=False),
        sa.Column("version_verificador", sa.String(64), nullable=False),
        sa.Column("desde_cache", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("respuesta_enviada", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("id_mensaje_respuesta", sa.String(128), nullable=True),
        sa.Column("creado_en", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_analisis_seudonimo_usuario", "analisis", ["seudonimo_usuario"])
    op.create_index("ix_analisis_creado_en", "analisis", ["creado_en"])
    op.create_table(
        "retroalimentacion",
        sa.Column("identificador", sa.Uuid(), primary_key=True),
        sa.Column(
            "identificador_analisis",
            sa.Uuid(),
            sa.ForeignKey("analisis.identificador", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("id_mensaje", sa.String(128), nullable=False, unique=True),
        sa.Column("seudonimo_usuario", sa.String(64), nullable=False),
        sa.Column("tipo", sa.String(32), nullable=False),
        sa.Column("creado_en", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_retroalimentacion_tipo", "retroalimentacion", ["tipo"])


def downgrade() -> None:
    op.drop_table("retroalimentacion")
    op.drop_table("analisis")
