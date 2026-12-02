"""Implementación del puerto `RepositorioAnalisis` sobre PostgreSQL."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from verificador_noticias.dominio.entidades.mensajeria import TipoRetroalimentacion
from verificador_noticias.dominio.entidades.verificacion import ResultadoAnalisis
from verificador_noticias.infraestructura.persistencia.modelos_orm import (
    Analisis,
    Retroalimentacion,
    VerificacionCache,
)
from verificador_noticias.infraestructura.persistencia.serializacion import resultado_a_diccionario


def _uuid(identificador: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(identificador)
    except ValueError:
        return None


class RepositorioAnalisisPostgres:
    def __init__(self, fabrica_sesiones: async_sessionmaker) -> None:  # type: ignore[type-arg]
        self._fabrica_sesiones = fabrica_sesiones

    async def buscar_por_mensaje(self, id_mensaje: str) -> tuple[str, bool] | None:
        async with self._fabrica_sesiones() as sesion:
            fila = await sesion.scalar(select(Analisis).where(Analisis.id_mensaje == id_mensaje))
            return (str(fila.identificador), fila.respuesta_enviada) if fila else None

    async def guardar_analisis(
        self,
        id_mensaje: str,
        seudonimo_usuario: str,
        texto_normalizado: str,
        resultado: ResultadoAnalisis,
        creado_en: datetime,
    ) -> str:
        sentencia = (
            insert(Analisis)
            .values(
                identificador=uuid.uuid4(),
                id_mensaje=id_mensaje,
                seudonimo_usuario=seudonimo_usuario,
                texto_normalizado=texto_normalizado,
                categoria=resultado.categoria.value,
                probabilidad_falsa=resultado.probabilidad_falsa,
                resultado=resultado_a_diccionario(resultado),
                version_verificador=resultado.version_verificador,
                desde_cache=resultado.desde_cache,
                creado_en=creado_en,
            )
            # Si otro trabajador ya guardó este mensaje, se conserva el primero.
            .on_conflict_do_nothing(index_elements=["id_mensaje"])
        )
        async with self._fabrica_sesiones() as sesion:
            await sesion.execute(sentencia)
            await sesion.commit()
            identificador = await sesion.scalar(
                select(Analisis.identificador).where(Analisis.id_mensaje == id_mensaje)
            )
        return str(identificador)

    async def marcar_respuesta_enviada(
        self, identificador: str, id_mensaje_respuesta: str | None
    ) -> None:
        async with self._fabrica_sesiones() as sesion:
            await sesion.execute(
                update(Analisis)
                .where(Analisis.identificador == uuid.UUID(identificador))
                .values(respuesta_enviada=True, id_mensaje_respuesta=id_mensaje_respuesta)
            )
            await sesion.commit()

    async def pertenece_a_usuario(self, identificador: str, seudonimo_usuario: str) -> bool:
        valor = _uuid(identificador)
        if valor is None:
            return False
        async with self._fabrica_sesiones() as sesion:
            dueno = await sesion.scalar(
                select(Analisis.seudonimo_usuario).where(Analisis.identificador == valor)
            )
            return bool(dueno == seudonimo_usuario)

    async def registrar_retroalimentacion(
        self,
        identificador_analisis: str,
        id_mensaje: str,
        seudonimo_usuario: str,
        tipo: TipoRetroalimentacion,
        creado_en: datetime,
    ) -> bool:
        sentencia = (
            insert(Retroalimentacion)
            .values(
                identificador=uuid.uuid4(),
                identificador_analisis=uuid.UUID(identificador_analisis),
                id_mensaje=id_mensaje,
                seudonimo_usuario=seudonimo_usuario,
                tipo=tipo.value,
                creado_en=creado_en,
            )
            .on_conflict_do_nothing(index_elements=["id_mensaje"])
            .returning(Retroalimentacion.identificador)
        )
        async with self._fabrica_sesiones() as sesion:
            insertado = await sesion.scalar(sentencia)
            await sesion.commit()
        return insertado is not None

    async def exportar_aprendizaje_activo(
        self, tipos: list[TipoRetroalimentacion]
    ) -> list[dict[str, Any]]:
        """Análisis marcados por los usuarios, para reetiquetarlos y reentrenar."""
        async with self._fabrica_sesiones() as sesion:
            filas = await sesion.execute(
                select(Retroalimentacion, Analisis)
                .join(Analisis, Analisis.identificador == Retroalimentacion.identificador_analisis)
                .where(Retroalimentacion.tipo.in_([tipo.value for tipo in tipos]))
                .order_by(Retroalimentacion.creado_en)
            )
            return [
                {
                    "identificador_analisis": str(analisis.identificador),
                    "tipo_retroalimentacion": retro.tipo,
                    "categoria_predicha": analisis.categoria,
                    "probabilidad_falsa": analisis.probabilidad_falsa,
                    "texto_normalizado": analisis.texto_normalizado,
                    "version_verificador": analisis.version_verificador,
                    "fecha_retroalimentacion": retro.creado_en.isoformat(),
                    "etiqueta_revisada": "",
                }
                for retro, analisis in filas.all()
            ]

    async def depurar_anteriores_a(self, limite: datetime) -> dict[str, int]:
        """Elimina análisis (con su retroalimentación) y cachés vencidos antes del límite."""
        async with self._fabrica_sesiones() as sesion:
            analisis = await sesion.execute(delete(Analisis).where(Analisis.creado_en < limite))
            cache = await sesion.execute(
                delete(VerificacionCache).where(VerificacionCache.vigente_hasta < limite)
            )
            await sesion.commit()
        return {"analisis": analisis.rowcount or 0, "cache": cache.rowcount or 0}
