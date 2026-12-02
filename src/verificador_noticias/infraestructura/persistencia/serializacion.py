"""Conversión de `ResultadoAnalisis` a JSON y de vuelta, para guardarlo en PostgreSQL (JSONB)."""

from dataclasses import asdict
from datetime import datetime
from enum import Enum
from typing import Any

from verificador_noticias.dominio.entidades.verificacion import (
    AnalisisEnlace,
    CategoriaVeredicto,
    EstadoConsenso,
    Evidencia,
    NivelConfianza,
    OrigenResultado,
    PosturaEvidencia,
    PrediccionModelo,
    ResultadoAnalisis,
    ResultadoBusqueda,
    ResumenEvidencia,
    TerminoInfluyente,
)


def _a_json(valor: Any) -> Any:
    if isinstance(valor, Enum):
        return valor.value
    if isinstance(valor, datetime):
        return valor.isoformat()
    if isinstance(valor, dict):
        return {clave: _a_json(v) for clave, v in valor.items()}
    if isinstance(valor, list | tuple):
        return [_a_json(v) for v in valor]
    return valor


def resultado_a_diccionario(resultado: ResultadoAnalisis) -> dict[str, Any]:
    diccionario: dict[str, Any] = _a_json(asdict(resultado))
    return diccionario


def _fecha(valor: str | None) -> datetime | None:
    return datetime.fromisoformat(valor) if valor else None


def _resultado_busqueda(datos: dict[str, Any]) -> ResultadoBusqueda:
    return ResultadoBusqueda(
        titulo=datos["titulo"],
        url=datos["url"],
        fragmento=datos["fragmento"],
        fuente=datos["fuente"],
        origen=OrigenResultado(datos["origen"]),
        fecha_publicacion=_fecha(datos.get("fecha_publicacion")),
    )


def diccionario_a_resultado(datos: dict[str, Any]) -> ResultadoAnalisis:
    resumen = datos["resumen_evidencia"]
    fecha_generacion = _fecha(datos["generado_en"])
    if fecha_generacion is None:
        raise ValueError("El resultado guardado no tiene fecha de generación.")
    return ResultadoAnalisis(
        categoria=CategoriaVeredicto(datos["categoria"]),
        probabilidad_falsa=datos["probabilidad_falsa"],
        nivel_confianza=NivelConfianza(datos["nivel_confianza"]),
        probabilidad_linguistica=datos["probabilidad_linguistica"],
        predicciones=tuple(PrediccionModelo(**p) for p in datos["predicciones"]),
        resumen_evidencia=ResumenEvidencia(
            estado=EstadoConsenso(resumen["estado"]),
            puntaje_respaldo=resumen["puntaje_respaldo"],
            puntaje_contradiccion=resumen["puntaje_contradiccion"],
            evidencias_relevantes=tuple(
                Evidencia(
                    resultado=_resultado_busqueda(e["resultado"]),
                    dominio=e["dominio"],
                    similitud=e["similitud"],
                    postura=PosturaEvidencia(e["postura"]),
                    confiabilidad_fuente=e["confiabilidad_fuente"],
                    es_verificador=e["es_verificador"],
                )
                for e in resumen["evidencias_relevantes"]
            ),
            consultas_realizadas=tuple(resumen.get("consultas_realizadas", ())),
        ),
        analisis_enlaces=tuple(
            AnalisisEnlace(**{**e, "alertas": tuple(e["alertas"])})
            for e in datos["analisis_enlaces"]
        ),
        terminos_influyentes=tuple(TerminoInfluyente(**t) for t in datos["terminos_influyentes"]),
        razones=tuple(datos["razones"]),
        version_verificador=datos["version_verificador"],
        generado_en=fecha_generacion,
        desde_cache=datos.get("desde_cache", False),
        similitud_cache=datos.get("similitud_cache"),
        recurrencias=datos.get("recurrencias", 0),
        fuentes=tuple(datos.get("fuentes", ())),
    )
