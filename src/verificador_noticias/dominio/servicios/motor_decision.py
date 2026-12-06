"""Motor de decisión: fusiona la señal lingüística con la evidencia externa y los enlaces.

No hay datos etiquetados con evidencia web para aprender la fusión, así que se usan reglas
explícitas en espacio logit, documentadas y ajustables en `ParametrosFusion`:

1. Señal lingüística: cada modelo aporta logit(p) − logit(umbral), es decir, cuánto se aleja
   de su propio umbral de decisión, ponderado por (ROC-AUC de validación − 0.5). Así un modelo
   sin capacidad discriminante (AUC ≈ 0.5, como la Rama B cero disparo) no influye.
2. Evidencia externa: el desmentido de fuentes confiables o verificadores empuja hacia "falsa";
   la cobertura confirmatoria, hacia "verdadera". La ausencia total de cobertura es una señal
   débil hacia "falsa": una afirmación verificable de alto impacto suele aparecer en medios.
3. Enlaces: suplantación de dominios, sitios satíricos y dominios recientes empujan hacia "falsa".
"""

import math
from dataclasses import dataclass

from verificador_noticias.dominio.entidades.verificacion import (
    AnalisisEnlace,
    CategoriaVeredicto,
    EstadoConsenso,
    NivelConfianza,
    PosturaEvidencia,
    PrediccionModelo,
    ResumenEvidencia,
)

LIMITE_PROBABILIDAD = 1e-4


@dataclass(frozen=True)
class ParametrosFusion:
    peso_contradiccion: float = 1.2
    # Un medio confiable que reporta el mismo hecho es evidencia fuerte de veracidad.
    peso_respaldo: float = 1.5
    tope_puntaje_evidencia: float = 2.5
    ajuste_sin_cobertura: float = 0.3
    ajuste_suplantacion: float = 1.5
    ajuste_sitio_no_confiable: float = 1.5
    ajuste_dominio_reciente: float = 0.6
    ajuste_direccion_ip: float = 0.8
    ajuste_acortador: float = 0.2
    ajuste_enlace_confiable: float = -0.4
    umbral_falsa: float = 0.65
    umbral_verdadera: float = 0.35
    margen_confianza_alta: float = 0.30
    margen_confianza_media: float = 0.15


@dataclass(frozen=True)
class DecisionFusion:
    categoria: CategoriaVeredicto
    probabilidad_falsa: float
    probabilidad_linguistica: float
    nivel_confianza: NivelConfianza
    razones: tuple[str, ...]


def logit(probabilidad: float) -> float:
    acotada = min(max(probabilidad, LIMITE_PROBABILIDAD), 1 - LIMITE_PROBABILIDAD)
    return math.log(acotada / (1 - acotada))


def sigmoide(valor: float) -> float:
    return 1.0 / (1.0 + math.exp(-valor))


def calcular_peso_por_auc(roc_auc_validacion: float) -> float:
    return max(0.0, roc_auc_validacion - 0.5)


def combinar_predicciones(predicciones: list[PrediccionModelo]) -> float:
    suma_pesos = sum(p.peso for p in predicciones)
    if suma_pesos <= 0:
        return 0.5
    puntaje = sum(p.peso * (logit(p.probabilidad_falsa) - logit(p.umbral)) for p in predicciones)
    return sigmoide(puntaje / suma_pesos)


def _ajuste_por_evidencia(
    resumen: ResumenEvidencia, parametros: ParametrosFusion
) -> tuple[float, list[str]]:
    razones: list[str] = []
    contradiccion = min(resumen.puntaje_contradiccion, parametros.tope_puntaje_evidencia)
    respaldo = min(resumen.puntaje_respaldo, parametros.tope_puntaje_evidencia)
    fuentes_contra = [
        e.dominio for e in resumen.evidencias_relevantes if e.postura is PosturaEvidencia.CONTRADICE
    ]
    fuentes_favor = [
        e.dominio for e in resumen.evidencias_relevantes if e.postura is PosturaEvidencia.RESPALDA
    ]
    if resumen.estado is EstadoConsenso.SIN_COBERTURA:
        razones.append("No se encontró cobertura en medios confiables ni en verificadores.")
        return parametros.ajuste_sin_cobertura, razones
    if fuentes_contra:
        razones.append(f"Fuentes que lo desmienten o cuestionan: {', '.join(fuentes_contra[:4])}.")
    if fuentes_favor:
        razones.append(
            f"Fuentes que reportan información coincidente: {', '.join(fuentes_favor[:4])}."
        )
    if resumen.estado is EstadoConsenso.EN_DISPUTA:
        razones.append("Las fuentes consultadas no coinciden entre sí.")
    ajuste = parametros.peso_contradiccion * contradiccion - parametros.peso_respaldo * respaldo
    return ajuste, razones


def _ajuste_por_enlaces(
    enlaces: list[AnalisisEnlace], parametros: ParametrosFusion
) -> tuple[float, list[str]]:
    ajuste, razones = 0.0, []
    for enlace in enlaces:
        if enlace.suplanta_a:
            ajuste += parametros.ajuste_suplantacion
        if enlace.es_satirico_o_no_confiable:
            ajuste += parametros.ajuste_sitio_no_confiable
        if enlace.antiguedad_dias is not None and any("reciente" in a for a in enlace.alertas):
            ajuste += parametros.ajuste_dominio_reciente
        if any("dirección IP" in a for a in enlace.alertas):
            ajuste += parametros.ajuste_direccion_ip
        if any("acortado" in a for a in enlace.alertas):
            ajuste += parametros.ajuste_acortador
        if enlace.es_confiable and not enlace.alertas:
            ajuste += parametros.ajuste_enlace_confiable
            razones.append(
                f"El enlace pertenece a una fuente confiable ({enlace.dominio_registrado})."
            )
        razones.extend(
            f"Enlace {enlace.dominio_registrado}: {alerta}." for alerta in enlace.alertas
        )
    return ajuste, razones


def _nivel_confianza(
    probabilidad: float,
    predicciones: list[PrediccionModelo],
    resumen: ResumenEvidencia,
    parametros: ParametrosFusion,
) -> NivelConfianza:
    margen = abs(probabilidad - 0.5)
    direccion_final = probabilidad >= 0.5
    con_peso = [p for p in predicciones if p.peso > 0]
    acuerdo = (
        sum((p.probabilidad_falsa >= p.umbral) == direccion_final for p in con_peso) / len(con_peso)
        if con_peso
        else 0.0
    )
    if (
        margen >= parametros.margen_confianza_alta
        and resumen.hay_contexto_suficiente
        and resumen.estado is not EstadoConsenso.EN_DISPUTA
        and acuerdo >= 2 / 3
    ):
        return NivelConfianza.ALTA
    if margen >= parametros.margen_confianza_media:
        return NivelConfianza.MEDIA
    return NivelConfianza.BAJA


def fusionar_senales(
    predicciones: list[PrediccionModelo],
    resumen: ResumenEvidencia,
    enlaces: list[AnalisisEnlace],
    parametros: ParametrosFusion = ParametrosFusion(),
) -> DecisionFusion:
    probabilidad_linguistica = combinar_predicciones(predicciones)
    razones = [
        f"Los modelos de lenguaje estiman una probabilidad de {probabilidad_linguistica:.0%} "
        "de que el texto sea falso por su redacción y contenido."
    ]
    ajuste_evidencia, razones_evidencia = _ajuste_por_evidencia(resumen, parametros)
    ajuste_enlaces, razones_enlaces = _ajuste_por_enlaces(enlaces, parametros)
    razones += razones_evidencia + razones_enlaces
    probabilidad = sigmoide(logit(probabilidad_linguistica) + ajuste_evidencia + ajuste_enlaces)
    if probabilidad >= parametros.umbral_falsa:
        categoria = CategoriaVeredicto.PROBABLEMENTE_FALSA
    elif probabilidad <= parametros.umbral_verdadera:
        categoria = CategoriaVeredicto.PROBABLEMENTE_VERDADERA
    else:
        categoria = CategoriaVeredicto.NO_CONCLUYENTE
    return DecisionFusion(
        categoria=categoria,
        probabilidad_falsa=probabilidad,
        probabilidad_linguistica=probabilidad_linguistica,
        nivel_confianza=_nivel_confianza(probabilidad, predicciones, resumen, parametros),
        razones=tuple(razones),
    )
