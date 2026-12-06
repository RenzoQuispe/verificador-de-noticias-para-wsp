"""Textos que el bot envía por WhatsApp, en español y con el formato de WhatsApp (*negrita*).

Criterios: el veredicto primero y en una línea; la probabilidad solo cuando hay un veredicto
(con "no concluyente" se dice que no se pudo determinar, sin presentar un número como conclusión);
razones y fuentes acotadas; y siempre la aclaración de que es una herramienta experimental.
"""

import re

from verificador_noticias.dominio.entidades.verificacion import (
    CategoriaVeredicto,
    EstadoConsenso,
    NivelConfianza,
    ResultadoAnalisis,
)

LONGITUD_MAXIMA_MENSAJE = 4_000
MAXIMO_RAZONES = 4
MAXIMO_FUENTES = 3
MAXIMO_TERMINOS = 5

ENCABEZADOS = {
    CategoriaVeredicto.PROBABLEMENTE_FALSA: "🔴 *Probablemente FALSA*",
    CategoriaVeredicto.PROBABLEMENTE_VERDADERA: "🟢 *Probablemente VERDADERA*",
    CategoriaVeredicto.NO_CONCLUYENTE: "🟡 *No pude determinarlo*",
}
NOMBRES_CONFIANZA = {
    NivelConfianza.ALTA: "alta",
    NivelConfianza.MEDIA: "media",
    NivelConfianza.BAJA: "baja",
}
DESCRIPCION_CONTEXTO = {
    EstadoConsenso.RESPALDADA: "medios confiables reportan información coincidente",
    EstadoConsenso.CONTRADICHA: "medios o verificadores la desmienten",
    EstadoConsenso.EN_DISPUTA: "las fuentes no coinciden entre sí",
    EstadoConsenso.SIN_COBERTURA: "no encontré cobertura en medios confiables ni en verificadores",
}
AVISO_EXPERIMENTAL = (
    "_Herramienta académica experimental (UNI, CC421). Contrasta siempre con fuentes oficiales "
    "antes de compartir._"
)
MENSAJE_AYUDA = (
    "👋 Soy un verificador experimental de noticias.\n"
    "Reenvíame una noticia, cadena o afirmación (texto o captura) y te diré si parece falsa, "
    "con las fuentes que encuentre.\n\n" + AVISO_EXPERIMENTAL
)
MENSAJE_NO_VERIFICABLE = (
    "No encontré una noticia o afirmación que se pueda verificar en tu mensaje. "
    "Reenvíame el texto de la cadena o noticia que quieres revisar."
)
MENSAJE_LIMITE = (
    "Recibí muchas solicitudes tuyas en poco tiempo. Espera unos minutos y vuelve a intentarlo."
)
MENSAJE_SIN_OCR = (
    "Por ahora no puedo leer imágenes. Copia y pega el texto de la captura para verificarlo."
)
MENSAJE_IMAGEN_SIN_TEXTO = "No pude leer texto en la imagen. ¿Puedes enviarme el texto?"
MENSAJE_GRACIAS = "¡Gracias! Tu respuesta nos ayuda a mejorar el verificador."
MENSAJE_PREGUNTA_UTILIDAD = (
    "¿El análisis fue correcto? Responde 1 (acertó), 2 (error de análisis) o 3 (falta contexto)."
)
MENSAJE_ERROR = "Tuve un problema al analizar tu mensaje. Inténtalo de nuevo en unos minutos."


def acotar_para_mostrar(probabilidad: float) -> float:
    """Un modelo estadístico nunca da certeza: se muestra entre 1 % y 99 %, no 0 % ni 100 %."""
    return min(max(probabilidad, 0.01), 0.99)


def convertir_formato_whatsapp_a_markdown(texto: str) -> str:
    """WhatsApp usa *negrita*, _cursiva_ y saltos simples; Markdown, **negrita**, *cursiva* y
    saltos explícitos. Los guiones bajos dentro de palabras o URLs se conservan."""
    texto = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"**\1**", texto)
    texto = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"*\1*", texto)
    return texto.replace("\n", "  \n")


def formatear_respuesta_whatsapp(
    resultado: ResultadoAnalisis, reenviado_muchas_veces: bool = False
) -> str:
    resumen = resultado.resumen_evidencia
    lineas = [ENCABEZADOS[resultado.categoria]]
    if resultado.categoria is CategoriaVeredicto.NO_CONCLUYENTE:
        lineas.append("Las señales disponibles no alcanzan para un veredicto confiable.")
    else:
        probabilidad = acotar_para_mostrar(resultado.probabilidad_falsa)
        lineas.append(
            f"Probabilidad de que sea falsa: {probabilidad:.0%} "
            f"(confianza {NOMBRES_CONFIANZA[resultado.nivel_confianza]})"
        )
    lineas.append(f"🌐 En internet: {DESCRIPCION_CONTEXTO[resumen.estado]}.")
    if resultado.desde_cache and resultado.recurrencias:
        lineas.append(
            f"🔁 Esta cadena ya me la enviaron {resultado.recurrencias} "
            f"{'vez' if resultado.recurrencias == 1 else 'veces'} antes."
        )
    if reenviado_muchas_veces:
        lineas.append("↪️ WhatsApp marca este mensaje como *reenviado muchas veces*.")

    # La primera razón (probabilidad de los modelos) se omite: ya está resumida arriba.
    razones = [razon for razon in resultado.razones[1:]][:MAXIMO_RAZONES]
    if razones:
        lineas.append("\n*Por qué:*")
        lineas += [f"• {razon}" for razon in razones]

    terminos = [t.termino for t in resultado.terminos_influyentes if t.direccion == "falsa"][
        :MAXIMO_TERMINOS
    ]
    if terminos:
        lineas.append(f"\n*Expresiones que influyeron:* {', '.join(terminos)}")

    if resultado.fuentes:
        lineas.append("\n*Fuentes relacionadas:*")
        lineas += [f"• {url}" for url in resultado.fuentes[:MAXIMO_FUENTES]]

    lineas.append("\n" + AVISO_EXPERIMENTAL)
    texto = "\n".join(lineas)
    return (
        texto
        if len(texto) <= LONGITUD_MAXIMA_MENSAJE
        else texto[: LONGITUD_MAXIMA_MENSAJE - 1] + "…"
    )
