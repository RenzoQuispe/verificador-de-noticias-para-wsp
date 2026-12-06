"""Implementación del puerto `RepositorioCacheVerificaciones` sobre PostgreSQL con pgvector."""

import uuid
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from verificador_noticias.dominio.puertos.verificacion import RegistroCache
from verificador_noticias.infraestructura.persistencia.modelos_orm import VerificacionCache
from verificador_noticias.infraestructura.persistencia.serializacion import (
    diccionario_a_resultado,
    resultado_a_diccionario,
)


def _a_registro(fila: VerificacionCache) -> RegistroCache:
    return RegistroCache(
        identificador=str(fila.identificador),
        huella_texto=fila.huella_texto,
        texto_normalizado=fila.texto_normalizado,
        resultado=diccionario_a_resultado(fila.resultado),
        version_representacion=fila.version_representacion,
        creado_en=fila.creado_en,
        vigente_hasta=fila.vigente_hasta,
        recurrencias=fila.recurrencias,
    )


class RepositorioCachePostgres:
    def __init__(self, fabrica_sesiones: async_sessionmaker) -> None:  # type: ignore[type-arg]
        self._fabrica_sesiones = fabrica_sesiones

    async def buscar_por_huella(self, huella_texto: str, ahora: datetime) -> RegistroCache | None:
        async with self._fabrica_sesiones() as sesion:
            fila = await sesion.scalar(
                select(VerificacionCache).where(
                    VerificacionCache.huella_texto == huella_texto,
                    VerificacionCache.vigente_hasta > ahora,
                )
            )
            return _a_registro(fila) if fila else None

    async def buscar_similares(
        self, vector: list[float], version_representacion: str, ahora: datetime, cantidad: int
    ) -> list[tuple[RegistroCache, float]]:
        distancia = VerificacionCache.vector.cosine_distance(vector)
        async with self._fabrica_sesiones() as sesion:
            filas = await sesion.execute(
                select(VerificacionCache, distancia.label("distancia"))
                .where(
                    VerificacionCache.version_representacion == version_representacion,
                    VerificacionCache.vigente_hasta > ahora,
                )
                .order_by(distancia)
                .limit(cantidad)
            )
            return [(_a_registro(fila), 1.0 - float(valor)) for fila, valor in filas.all()]

    async def guardar(self, registro: RegistroCache, vector: list[float]) -> None:
        valores = {
            "identificador": uuid.UUID(registro.identificador),
            "huella_texto": registro.huella_texto,
            "texto_normalizado": registro.texto_normalizado,
            "vector": vector,
            "version_representacion": registro.version_representacion,
            "categoria": registro.resultado.categoria.value,
            "probabilidad_falsa": registro.resultado.probabilidad_falsa,
            "resultado": resultado_a_diccionario(registro.resultado),
            "version_verificador": registro.resultado.version_verificador,
            "creado_en": registro.creado_en,
            "vigente_hasta": registro.vigente_hasta,
            "recurrencias": registro.recurrencias,
        }
        sentencia = insert(VerificacionCache).values(**valores)
        # Si la misma cadena vuelve tras vencer, se reemplaza el veredicto y se conserva el conteo.
        campos_actualizables = {
            clave: sentencia.excluded[clave]
            for clave in valores
            if clave not in ("identificador", "huella_texto", "recurrencias")
        }
        async with self._fabrica_sesiones() as sesion:
            await sesion.execute(
                sentencia.on_conflict_do_update(
                    index_elements=["huella_texto"], set_=campos_actualizables
                )
            )
            await sesion.commit()

    async def registrar_recurrencia(self, identificador: str, ahora: datetime) -> int:
        async with self._fabrica_sesiones() as sesion:
            recurrencias = await sesion.scalar(
                update(VerificacionCache)
                .where(VerificacionCache.identificador == uuid.UUID(identificador))
                .values(recurrencias=VerificacionCache.recurrencias + 1, ultima_consulta_en=ahora)
                .returning(VerificacionCache.recurrencias)
            )
            await sesion.commit()
            return int(recurrencias or 0)
