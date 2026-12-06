"""Servidor web del simulador de WhatsApp para la demo del proyecto.

Reutiliza exactamente el mismo filtro inicial (Gatekeeper), modelos de lenguaje,
verificación externa, análisis de enlaces y formateo de respuesta del bot real.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import (
    ClasificadorPonderado,
    VerificadorAfirmaciones,
)
from verificador_noticias.aplicacion.formateo_respuesta import (
    MENSAJE_IMAGEN_SIN_TEXTO,
    MENSAJE_NO_VERIFICABLE,
    convertir_formato_whatsapp_a_markdown,
    formatear_respuesta_whatsapp,
)
from verificador_noticias.configuracion.ajustes import Ajustes
from verificador_noticias.dominio.entidades.verificacion import PosturaEvidencia
from verificador_noticias.dominio.servicios.motor_decision import calcular_peso_por_auc
from verificador_noticias.inferencia.clasificadores import (
    AdaptadorClasificador,
    ExplicadorLineaBase,
    ExplicadorRamaA,
    calcular_auc_validacion,
)
from verificador_noticias.inferencia.gatekeeper import ClasificadorGatekeeper, DecisionGatekeeper
from verificador_noticias.inferencia.predictores import (
    PredictorLineaBase,
    PredictorNoticias,
    PredictorRamaA,
)
from verificador_noticias.infraestructura.busqueda_web.antiguedad_dominios import (
    ConsultorAntiguedadEncadenado,
)
from verificador_noticias.infraestructura.busqueda_web.catalogo import (
    cargar_catalogo_fuentes,
    cargar_fuentes_rss,
)
from verificador_noticias.infraestructura.busqueda_web.duckduckgo import BuscadorDuckDuckGo
from verificador_noticias.infraestructura.busqueda_web.rss import LectorRssMedios
from verificador_noticias.infraestructura.ocr.tesseract import (
    ExtractorTesseract,
    tesseract_disponible,
)
from verificador_noticias.infraestructura.seguridad.cliente_http_seguro import ClienteHttpSeguro
from verificador_noticias.puntos_entrada.demo.escenarios_demo import (
    CHATS_DEMO,
    serializar_escenarios,
)
from verificador_noticias.puntos_entrada.ensamblaje import CARGADORES_MODELOS, MAXIMO_BYTES_RSS

registrador = logging.getLogger(__name__)

DIRECTORIO_ACTUAL = Path(__file__).resolve().parent
DIRECTORIO_IMAGENES = DIRECTORIO_ACTUAL / "imagenes"
DIRECTORIO_ESTATICOS = DIRECTORIO_ACTUAL / "estaticos"

OPCIONES_MODELO: dict[str, dict[str, str]] = {
    "consenso": {
        "id": "consenso",
        "nombre": "Consenso ponderado (todos)",
        "descripcion": "Combina todos los modelos entrenados según su ROC-AUC de validación.",
    },
    "linea_base_tfidf": {
        "id": "linea_base_tfidf",
        "nombre": "TF-IDF + regresión logística",
        "descripcion": "Clasificador clásico por frecuencia de palabras y bigramas.",
    },
    "rama_a_bigru": {
        "id": "rama_a_bigru",
        "nombre": "Red recurrente + estilo (BiGRU)",
        "descripcion": "Red neuronal bidireccional con atención y rasgos estilométricos.",
    },
    "rama_b_espanol": {
        "id": "rama_b_espanol",
        "nombre": "Transformer bilingüe (español)",
        "descripcion": "Transformer compacto alineado inglés–español y adaptado al español.",
    },
    "rama_b_cero_disparo": {
        "id": "rama_b_cero_disparo",
        "nombre": "Transformer bilingüe (en→es)",
        "descripcion": "Clasificador entrenado solo en inglés y transferido sin datos en español.",
    },
}

NOMBRES_POSTURA = {
    PosturaEvidencia.RESPALDA: "respalda",
    PosturaEvidencia.CONTRADICE: "contradice",
    PosturaEvidencia.MENCIONA: "menciona",
}


class SolicitudRetroalimentacion(BaseModel):
    mensaje_id: str
    valoracion: str


class MotorSimulador:
    """Mantiene en memoria el Gatekeeper, los modelos cargados y los adaptadores de red."""

    def __init__(self, ajustes: Ajustes) -> None:
        artefactos = ajustes.aprendizaje.directorio_artefactos
        self.gatekeeper = ClasificadorGatekeeper.cargar(artefactos / "gatekeeper")
        self.catalogo = cargar_catalogo_fuentes()
        self.predictores: dict[str, PredictorNoticias] = {}
        self.pesos_auc: dict[str, float] = {}
        self.explicadores: dict[str, Any] = {}

        directorio_modelos = artefactos / "modelos"
        directorio_predicciones = artefactos / "predicciones"
        for nombre, cargar in CARGADORES_MODELOS.items():
            ruta = directorio_modelos / nombre
            if not ruta.exists():
                registrador.warning("Modelo %s no disponible en %s", nombre, ruta)
                continue
            predictor = cargar(ruta)
            self.predictores[nombre] = predictor
            auc = calcular_auc_validacion(directorio_predicciones, nombre)
            self.pesos_auc[nombre] = calcular_peso_por_auc(auc) if auc is not None else 0.0
            if isinstance(predictor, PredictorLineaBase):
                self.explicadores[nombre] = ExplicadorLineaBase(predictor)
            elif isinstance(predictor, PredictorRamaA):
                self.explicadores[nombre] = ExplicadorRamaA(predictor)

        self.cliente_general = ClienteHttpSeguro()
        self.cliente_rss = ClienteHttpSeguro(maximo_bytes=MAXIMO_BYTES_RSS)
        self.buscador = BuscadorDuckDuckGo()
        self.lector_rss = LectorRssMedios(cargar_fuentes_rss(), self.cliente_rss)
        self.consultor = ConsultorAntiguedadEncadenado(self.cliente_general)
        self.extractor_ocr = ExtractorTesseract() if tesseract_disponible() else None

    def construir_verificador_para_modo(
        self, modelo_id: str, con_red: bool
    ) -> VerificadorAfirmaciones:
        if modelo_id == "consenso":
            clasificadores = [
                ClasificadorPonderado(AdaptadorClasificador(nombre, pred), self.pesos_auc[nombre])
                for nombre, pred in self.predictores.items()
            ]
            explicadores = list(self.explicadores.values())
        else:
            if modelo_id not in self.predictores:
                raise HTTPException(400, f"El modelo '{modelo_id}' no está disponible.")
            clasificadores = [
                ClasificadorPonderado(
                    AdaptadorClasificador(modelo_id, self.predictores[modelo_id]), 1.0
                )
            ]
            explicadores = [self.explicadores[modelo_id]] if modelo_id in self.explicadores else []

        return VerificadorAfirmaciones(
            clasificadores=clasificadores,
            catalogo=self.catalogo,
            explicadores=explicadores,
            buscador=self.buscador if con_red else None,
            lector_rss=self.lector_rss if con_red else None,
            consultor_antiguedad=self.consultor if con_red else None,
            repositorio_cache=None,
        )

    async def cerrar(self) -> None:
        await self.cliente_general.cerrar()
        await self.cliente_rss.cerrar()


def _buscar_respaldo_ocr(imagen_id: str | None) -> str | None:
    if not imagen_id:
        return None
    for chat in CHATS_DEMO:
        for msg in chat.mensajes:
            if msg.imagen_archivo == imagen_id:
                return msg.texto_ocr_respaldo
    return None


def crear_aplicacion_simulador(
    ajustes: Ajustes, motor_inyectado: MotorSimulador | None = None
) -> FastAPI:
    """Construye la aplicación FastAPI del simulador web de WhatsApp."""
    retroalimentaciones: list[dict[str, str]] = []

    @asynccontextmanager
    async def ciclo_de_vida(aplicacion: FastAPI) -> AsyncIterator[None]:
        motor = motor_inyectado or MotorSimulador(ajustes)
        aplicacion.state.motor = motor
        yield
        if motor_inyectado is None:
            await motor.cerrar()

    aplicacion = FastAPI(
        title="Simulador WhatsApp — Verificador de Noticias",
        lifespan=ciclo_de_vida,
    )
    aplicacion.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @aplicacion.get("/api/salud")
    async def salud() -> dict[str, Any]:
        motor: MotorSimulador = aplicacion.state.motor
        return {
            "estado": "ok",
            "tesseract_disponible": motor.extractor_ocr is not None,
            "modelos_cargados": list(motor.predictores.keys()),
        }

    @aplicacion.get("/api/modelos")
    async def listar_modelos() -> list[dict[str, str]]:
        motor: MotorSimulador = aplicacion.state.motor
        disponibles = [OPCIONES_MODELO["consenso"]]
        for clave in motor.predictores:
            if clave in OPCIONES_MODELO:
                disponibles.append(OPCIONES_MODELO[clave])
        return disponibles

    @aplicacion.get("/api/chats")
    async def listar_chats() -> list[dict[str, object]]:
        return serializar_escenarios("/api/imagenes")

    @aplicacion.get("/api/imagenes/{nombre_archivo}")
    async def obtener_imagen(nombre_archivo: str) -> FileResponse:
        ruta = (DIRECTORIO_IMAGENES / nombre_archivo).resolve()
        if not ruta.is_relative_to(DIRECTORIO_IMAGENES.resolve()) or not ruta.is_file():
            raise HTTPException(404, "Imagen no encontrada")
        return FileResponse(ruta)

    @aplicacion.post("/api/verificar")
    async def verificar(
        texto: Annotated[str, Form()] = "",
        modelo: Annotated[str, Form()] = "consenso",
        con_red: Annotated[bool, Form()] = True,
        imagen_id: Annotated[str | None, Form()] = None,
        imagen: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any]:
        inicio = time.perf_counter()
        motor: MotorSimulador = aplicacion.state.motor
        texto_limpio = texto.strip()
        texto_ocr: str | None = None

        bytes_imagen: bytes | None = None
        if imagen is not None:
            bytes_imagen = await imagen.read()
        elif imagen_id:
            ruta_img = (DIRECTORIO_IMAGENES / imagen_id).resolve()
            if ruta_img.is_relative_to(DIRECTORIO_IMAGENES.resolve()) and ruta_img.is_file():
                bytes_imagen = ruta_img.read_bytes()

        if bytes_imagen is not None:
            if motor.extractor_ocr is not None:
                texto_ocr = await motor.extractor_ocr.extraer_texto(bytes_imagen)
            else:
                texto_ocr = _buscar_respaldo_ocr(imagen_id)
            if not texto_ocr and not texto_limpio:
                return {
                    "verificable": False,
                    "gatekeeper": {
                        "decision": "sin_texto_ocr",
                        "probabilidad_verificable": 0.0,
                        "motivo": "No se pudo extraer texto legible de la imagen.",
                    },
                    "respuesta_whatsapp": MENSAJE_IMAGEN_SIN_TEXTO,
                    "respuesta_markdown": convertir_formato_whatsapp_a_markdown(
                        MENSAJE_IMAGEN_SIN_TEXTO
                    ),
                    "texto_ocr": None,
                    "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1),
                    "predicciones": [],
                    "evidencias": [],
                    "enlaces": [],
                    "terminos_influyentes": [],
                    "razones": [],
                }

        texto_final = " ".join(part for part in (texto_ocr, texto_limpio) if part).strip()
        if not texto_final:
            raise HTTPException(400, "Debe enviar un texto o una imagen con contenido.")

        intencion = motor.gatekeeper.clasificar(texto_final)
        info_gk = {
            "decision": intencion.decision.value,
            "probabilidad_verificable": round(intencion.probabilidad_verificable, 3),
            "motivo": intencion.motivo,
        }
        if intencion.decision is DecisionGatekeeper.NO_VERIFICABLE:
            return {
                "verificable": False,
                "gatekeeper": info_gk,
                "respuesta_whatsapp": MENSAJE_NO_VERIFICABLE,
                "respuesta_markdown": convertir_formato_whatsapp_a_markdown(MENSAJE_NO_VERIFICABLE),
                "texto_ocr": texto_ocr,
                "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1),
                "predicciones": [],
                "evidencias": [],
                "enlaces": [],
                "terminos_influyentes": [],
                "razones": [],
            }

        verificador = motor.construir_verificador_para_modo(modelo, con_red=con_red)
        resultado = await verificador.verificar(texto_final)
        texto_wsp = formatear_respuesta_whatsapp(resultado)

        return {
            "verificable": True,
            "modelo_seleccionado": modelo,
            "con_red": con_red,
            "gatekeeper": info_gk,
            "veredicto": resultado.categoria.value,
            "nivel_confianza": resultado.nivel_confianza.value,
            "probabilidad_falsa": round(resultado.probabilidad_falsa, 3),
            "respuesta_whatsapp": texto_wsp,
            "respuesta_markdown": convertir_formato_whatsapp_a_markdown(texto_wsp),
            "texto_ocr": texto_ocr,
            "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1),
            "predicciones": [
                {
                    "modelo": OPCIONES_MODELO.get(p.nombre, {}).get("nombre", p.nombre),
                    "id": p.nombre,
                    "probabilidad_falsa": round(p.probabilidad_falsa, 3),
                    "umbral": round(p.umbral, 3),
                    "peso": round(p.peso, 3),
                }
                for p in resultado.predicciones
            ],
            "evidencias": [
                {
                    "fuente": e.resultado.fuente,
                    "dominio": e.dominio,
                    "postura": NOMBRES_POSTURA[e.postura],
                    "titulo": e.resultado.titulo,
                    "url": e.resultado.url,
                    "similitud": round(e.similitud, 2),
                }
                for e in resultado.resumen_evidencia.evidencias_relevantes
            ],
            "enlaces": [
                {
                    "dominio": a.dominio_registrado,
                    "confiable": a.es_confiable,
                    "suplanta_a": a.suplanta_a,
                    "alertas": list(a.alertas),
                }
                for a in resultado.analisis_enlaces
            ],
            "terminos_influyentes": [
                {"termino": t.termino, "aporte": round(t.peso, 3)}
                for t in resultado.terminos_influyentes
            ],
            "razones": list(resultado.razones),
        }

    @aplicacion.post("/api/retroalimentacion")
    async def registrar_retroalimentacion(solicitud: SolicitudRetroalimentacion) -> dict[str, Any]:
        retroalimentaciones.append(solicitud.model_dump())
        return {"ok": True, "total_registradas": len(retroalimentaciones)}

    if DIRECTORIO_ESTATICOS.exists():
        assets_dir = DIRECTORIO_ESTATICOS / "assets"
        if assets_dir.exists():
            aplicacion.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @aplicacion.get("/{ruta:path}", include_in_schema=False)
        async def servir_spa(ruta: str) -> FileResponse:
            archivo = (DIRECTORIO_ESTATICOS / ruta).resolve()
            if (
                ruta
                and archivo.is_relative_to(DIRECTORIO_ESTATICOS.resolve())
                and archivo.is_file()
            ):
                return FileResponse(archivo)
            return FileResponse(DIRECTORIO_ESTATICOS / "index.html")

    return aplicacion
