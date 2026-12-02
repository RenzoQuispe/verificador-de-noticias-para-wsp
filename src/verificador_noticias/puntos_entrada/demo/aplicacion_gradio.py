"""Demo web en Gradio: misma lógica que el bot (Gatekeeper, verificador y formato de respuesta).

No guarda mensajes ni retroalimentación: está pensada para la exposición, sin depender de Meta.
Se publica solo en 127.0.0.1 salvo que se indique otra dirección explícitamente.
"""

import gradio as gr
import pandas as pd

from verificador_noticias.aplicacion.formateo_respuesta import (
    MENSAJE_NO_VERIFICABLE,
    formatear_respuesta_whatsapp,
)
from verificador_noticias.configuracion.ajustes import Ajustes
from verificador_noticias.dominio.entidades.verificacion import PosturaEvidencia
from verificador_noticias.inferencia.gatekeeper import ClasificadorGatekeeper, DecisionGatekeeper
from verificador_noticias.puntos_entrada.ensamblaje import construir_verificador

EJEMPLOS = [
    "URGENTE: el MINSA confirma que desde el 15 de diciembre habrá toque de queda en todo Lima. "
    "¡Compártelo antes de que lo borren!",
    "Atención: el agua de mar cura el cáncer, lo confirmó la OMS. Lee la nota completa en "
    "https://elcomercio-pe.com/salud/agua-de-mar",
    "El Gobierno oficializa la creación del Observatorio Turístico Nacional",
]
NOMBRES_POSTURA = {
    PosturaEvidencia.RESPALDA: "respalda",
    PosturaEvidencia.CONTRADICE: "contradice",
    PosturaEvidencia.MENCIONA: "menciona",
}


def construir_demo(ajustes: Ajustes, con_red: bool = True, con_cache: bool = True) -> gr.Blocks:
    ensamblado = construir_verificador(ajustes, con_red=con_red, con_cache=con_cache)
    gatekeeper = ClasificadorGatekeeper.cargar(
        ajustes.aprendizaje.directorio_artefactos / "gatekeeper"
    )

    async def verificar(texto: str) -> tuple[str, str, pd.DataFrame, pd.DataFrame]:
        if not texto.strip():
            return "Escribe o pega una noticia.", "", pd.DataFrame(), pd.DataFrame()
        intencion = gatekeeper.clasificar(texto)
        detalle_gatekeeper = (
            f"**Gatekeeper:** {intencion.decision.value} "
            f"(probabilidad de afirmación verificable {intencion.probabilidad_verificable:.0%}; "
            f"{intencion.motivo})"
        )
        if intencion.decision is DecisionGatekeeper.NO_VERIFICABLE:
            return MENSAJE_NO_VERIFICABLE, detalle_gatekeeper, pd.DataFrame(), pd.DataFrame()
        resultado = await ensamblado.verificador.verificar(texto)
        modelos = pd.DataFrame(
            [
                {
                    "modelo": p.nombre,
                    "probabilidad de falsa": f"{p.probabilidad_falsa:.0%}",
                    "umbral": round(p.umbral, 2),
                    "peso en la fusión": round(p.peso, 2),
                }
                for p in resultado.predicciones
            ]
        )
        evidencia = pd.DataFrame(
            [
                {
                    "fuente": e.dominio,
                    "postura": NOMBRES_POSTURA[e.postura],
                    "similitud": round(e.similitud, 2),
                    "título": e.resultado.titulo,
                    "enlace": e.resultado.url,
                }
                for e in resultado.resumen_evidencia.evidencias_relevantes
            ]
        )
        # WhatsApp usa *negrita*; en Markdown se convierte a **negrita**.
        respuesta = formatear_respuesta_whatsapp(resultado).replace("*", "**").replace("_", "*")
        return respuesta, detalle_gatekeeper, modelos, evidencia

    demo: gr.Blocks
    with gr.Blocks(title="Verificador de noticias") as demo:
        gr.Markdown(
            "# Verificador experimental de noticias\n"
            "Proyecto final CC421 (UNI). Modelos entrenados desde cero, búsqueda en medios y "
            "verificadores, y validación de enlaces."
        )
        entrada = gr.Textbox(label="Noticia, cadena o afirmación", lines=5)
        boton = gr.Button("Verificar", variant="primary")
        respuesta = gr.Markdown(label="Respuesta del bot")
        gatekeeper_md = gr.Markdown()
        with gr.Accordion("Detalle técnico", open=False):
            tabla_modelos = gr.Dataframe(label="Modelos")
            tabla_evidencia = gr.Dataframe(label="Evidencia encontrada")
        gr.Examples(EJEMPLOS, inputs=entrada)
        boton.click(
            verificar,
            inputs=entrada,
            outputs=[respuesta, gatekeeper_md, tabla_modelos, tabla_evidencia],
        )
    return demo
