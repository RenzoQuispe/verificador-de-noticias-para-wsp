"""Presentación del resultado de una verificación en la terminal."""

from verificador_noticias.dominio.entidades.verificacion import (
    CategoriaVeredicto,
    PosturaEvidencia,
    ResultadoAnalisis,
)

NOMBRES_CATEGORIAS = {
    CategoriaVeredicto.PROBABLEMENTE_FALSA: "PROBABLEMENTE FALSA",
    CategoriaVeredicto.PROBABLEMENTE_VERDADERA: "PROBABLEMENTE VERDADERA",
    CategoriaVeredicto.NO_CONCLUYENTE: "NO CONCLUYENTE",
}
NOMBRES_POSTURAS = {
    PosturaEvidencia.RESPALDA: "respalda",
    PosturaEvidencia.CONTRADICE: "contradice",
    PosturaEvidencia.MENCIONA: "menciona",
}


def formatear_resultado(resultado: ResultadoAnalisis) -> str:
    resumen = resultado.resumen_evidencia
    lineas = [
        f"Veredicto: {NOMBRES_CATEGORIAS[resultado.categoria]} "
        f"(confianza {resultado.nivel_confianza.value})",
        f"Probabilidad de falsedad: {resultado.probabilidad_falsa:.0%} "
        f"(solo lenguaje: {resultado.probabilidad_linguistica:.0%})",
        f"Contexto en la web: {resumen.estado.value.replace('_', ' ')} "
        f"(respaldo {resumen.puntaje_respaldo:.2f}, "
        f"contradicción {resumen.puntaje_contradiccion:.2f})",
    ]
    if resultado.desde_cache:
        lineas.append(
            f"Respuesta desde el caché: similitud {resultado.similitud_cache:.2f}, "
            f"consultada {resultado.recurrencias} veces antes"
        )
    lineas.append("Modelos:")
    lineas += [
        f"  {p.nombre}: {p.probabilidad_falsa:.0%} (umbral {p.umbral:.2f}, peso {p.peso:.2f})"
        for p in resultado.predicciones
    ]
    lineas.append("Razones:")
    lineas += [f"  - {razon}" for razon in resultado.razones]
    if resumen.evidencias_relevantes:
        lineas.append("Evidencia encontrada:")
        lineas += [
            f"  [{NOMBRES_POSTURAS[e.postura]}] {e.dominio} (similitud {e.similitud:.2f}): "
            f"{e.resultado.titulo[:90]}"
            for e in resumen.evidencias_relevantes
        ]
    if resultado.terminos_influyentes:
        lineas.append("Términos más influyentes:")
        lineas += [
            f"  {t.termino} ({t.direccion}, {t.modelo})" for t in resultado.terminos_influyentes
        ]
    if resumen.consultas_realizadas:
        lineas.append(f"Consultas realizadas: {' | '.join(resumen.consultas_realizadas)}")
    return "\n".join(lineas)
