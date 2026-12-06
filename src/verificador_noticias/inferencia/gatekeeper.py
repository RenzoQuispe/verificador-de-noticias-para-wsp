"""Clasificación en producción de mensajes entrantes: ¿amerita verificación?

La salida tiene tres valores. "incierto" existe para no descartar en silencio mensajes cortos o
ambiguos: el bot puede preguntar al usuario si desea que se verifique.
"""

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from verificador_noticias.procesamiento_texto.limpieza import MARCADOR_URL, limpiar_texto

NOMBRE_ARCHIVO_MODELO = "modelo.joblib"
NOMBRE_ARCHIVO_METADATOS = "metadatos.json"
UMBRAL_VERIFICABLE_POR_DEFECTO = 0.6
UMBRAL_NO_VERIFICABLE_POR_DEFECTO = 0.4
PATRON_LETRA = re.compile(r"[^\W\d_]", re.UNICODE)


class DecisionGatekeeper(StrEnum):
    VERIFICABLE = "verificable"
    NO_VERIFICABLE = "no_verificable"
    INCIERTO = "incierto"


@dataclass(frozen=True)
class ResultadoGatekeeper:
    decision: DecisionGatekeeper
    probabilidad_verificable: float
    motivo: str


def decidir(
    probabilidad: float,
    contiene_enlace: bool,
    umbral_verificable: float,
    umbral_no_verificable: float,
) -> ResultadoGatekeeper:
    if probabilidad >= umbral_verificable:
        return ResultadoGatekeeper(
            DecisionGatekeeper.VERIFICABLE, probabilidad, "contiene una afirmación verificable"
        )
    if contiene_enlace:
        # Un enlace siempre merece al menos la validación del dominio.
        return ResultadoGatekeeper(
            DecisionGatekeeper.INCIERTO, probabilidad, "contiene un enlace que puede validarse"
        )
    if probabilidad <= umbral_no_verificable:
        return ResultadoGatekeeper(
            DecisionGatekeeper.NO_VERIFICABLE, probabilidad, "parece charla o mensaje comercial"
        )
    return ResultadoGatekeeper(
        DecisionGatekeeper.INCIERTO, probabilidad, "no es claro si contiene una afirmación"
    )


class ClasificadorGatekeeper:
    def __init__(
        self,
        pipeline: Pipeline,
        umbral_verificable: float = UMBRAL_VERIFICABLE_POR_DEFECTO,
        umbral_no_verificable: float = UMBRAL_NO_VERIFICABLE_POR_DEFECTO,
        metadatos: dict[str, Any] | None = None,
    ) -> None:
        if not 0.0 <= umbral_no_verificable <= umbral_verificable <= 1.0:
            raise ValueError("Los umbrales deben cumplir 0 <= no_verificable <= verificable <= 1.")
        self._pipeline = pipeline
        self.umbral_verificable = umbral_verificable
        self.umbral_no_verificable = umbral_no_verificable
        self.metadatos = metadatos or {}

    def probabilidades_verificable(self, textos: list[str]) -> list[float]:
        return [float(fila[1]) for fila in self._pipeline.predict_proba(textos)]

    def clasificar(self, texto: str) -> ResultadoGatekeeper:
        limpio = limpiar_texto(texto)
        if not PATRON_LETRA.search(limpio.replace(MARCADOR_URL, "")) and MARCADOR_URL not in limpio:
            return ResultadoGatekeeper(
                DecisionGatekeeper.NO_VERIFICABLE, 0.0, "mensaje sin contenido textual"
            )
        probabilidad = self.probabilidades_verificable([texto])[0]
        return decidir(
            probabilidad,
            MARCADOR_URL in limpio,
            self.umbral_verificable,
            self.umbral_no_verificable,
        )

    def guardar(self, directorio: Path) -> None:
        directorio.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, directorio / NOMBRE_ARCHIVO_MODELO)
        metadatos = {
            **self.metadatos,
            "umbral_verificable": self.umbral_verificable,
            "umbral_no_verificable": self.umbral_no_verificable,
        }
        (directorio / NOMBRE_ARCHIVO_METADATOS).write_text(
            json.dumps(metadatos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def cargar(cls, directorio: Path) -> "ClasificadorGatekeeper":
        """Carga un artefacto propio. joblib deserializa código: nunca cargar archivos ajenos."""
        metadatos = json.loads((directorio / NOMBRE_ARCHIVO_METADATOS).read_text(encoding="utf-8"))
        pipeline = joblib.load(directorio / NOMBRE_ARCHIVO_MODELO)
        return cls(
            pipeline,
            umbral_verificable=metadatos["umbral_verificable"],
            umbral_no_verificable=metadatos["umbral_no_verificable"],
            metadatos=metadatos,
        )
