"""Características estilométricas superficiales y estructurales de un texto.

Se calculan sobre el texto limpio (con marcadores, sin pasar a minúsculas) y no dependen de
ningún modelo entrenado, de modo que pueden concatenarse a cualquier rama y explicarse una por
una en la respuesta al usuario. Todas las densidades se normalizan por número de palabras para
que textos de longitudes muy distintas (un mensaje de WhatsApp frente a un artículo) sean
comparables.
"""

import math
import re
from collections import Counter
from dataclasses import astuple, dataclass, fields
from functools import lru_cache
from importlib import resources

import numpy as np
import numpy.typing as npt
import yaml

from verificador_noticias.procesamiento_texto.limpieza import (
    MARCADOR_NUMERO,
    MARCADOR_URL,
    MARCADORES,
    quitar_tildes,
)

VENTANA_MATTR = 50
LONGITUD_MINIMA_PALABRA_EN_MAYUSCULAS = 3

PATRON_PALABRA = re.compile(r"<\w+>|[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
PATRON_SIGNOS_REPETIDOS = re.compile(r"[!¡?¿]{2,}|\.{3,}|…")
PATRON_EMOJI = re.compile(
    "[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\U0000fe0f]"
)
PATRON_ORACION = re.compile(r"[.!?¡¿…\n]+")
# Titulares gancho: empiezan con una cifra ("10 razones…") o terminan en pregunta.
PATRON_TITULAR_CON_CIFRA = re.compile(r"^\s*<numero>\s+\w+")


@dataclass(frozen=True)
class LexiconEstilometrico:
    polaridad_positiva: frozenset[str]
    polaridad_negativa: frozenset[str]
    intensificadores: frozenset[str]
    sensacionalismo_palabras: frozenset[str]
    sensacionalismo_frases: tuple[str, ...]
    segunda_persona: frozenset[str]


def _normalizar_entrada_lexicon(entrada: str) -> str:
    return quitar_tildes(entrada.strip().lower())


@lru_cache(maxsize=1)
def cargar_lexicon_estilometrico() -> LexiconEstilometrico:
    ruta = resources.files("verificador_noticias.procesamiento_texto").joinpath(
        "recursos/lexicon_estilometrico_es.yaml"
    )
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))

    def conjunto(clave: str) -> frozenset[str]:
        return frozenset(_normalizar_entrada_lexicon(entrada) for entrada in datos[clave])

    sensacionalismo = conjunto("sensacionalismo")
    return LexiconEstilometrico(
        polaridad_positiva=conjunto("polaridad_positiva"),
        polaridad_negativa=conjunto("polaridad_negativa"),
        intensificadores=conjunto("intensificadores"),
        sensacionalismo_palabras=frozenset(e for e in sensacionalismo if " " not in e),
        sensacionalismo_frases=tuple(sorted(e for e in sensacionalismo if " " in e)),
        segunda_persona=conjunto("segunda_persona"),
    )


@dataclass(frozen=True)
class CaracteristicasEstilometricas:
    proporcion_mayusculas: float
    proporcion_palabras_en_mayusculas: float
    densidad_exclamaciones: float
    densidad_interrogaciones: float
    densidad_signos_repetidos: float
    longitud_media_palabra: float
    logaritmo_numero_palabras: float
    riqueza_lexica_mattr: float
    proporcion_hapax: float
    densidad_emojis: float
    densidad_urls: float
    densidad_numeros: float
    polaridad: float
    intensidad_emocional: float
    puntaje_sensacionalismo: float
    densidad_segunda_persona: float

    def como_vector(self) -> npt.NDArray[np.float32]:
        return np.asarray(astuple(self), dtype=np.float32)


NOMBRES_CARACTERISTICAS: tuple[str, ...] = tuple(
    campo.name for campo in fields(CaracteristicasEstilometricas)
)
NUMERO_CARACTERISTICAS = len(NOMBRES_CARACTERISTICAS)


def calcular_mattr(palabras: list[str], ventana: int = VENTANA_MATTR) -> float:
    """Moving-Average Type-Token Ratio: riqueza léxica que no decae con la longitud del texto."""
    if not palabras:
        return 0.0
    if len(palabras) <= ventana:
        return len(set(palabras)) / len(palabras)
    conteo = Counter(palabras[:ventana])
    suma_proporciones = len(conteo) / ventana
    for indice in range(ventana, len(palabras)):
        saliente = palabras[indice - ventana]
        conteo[saliente] -= 1
        if conteo[saliente] == 0:
            del conteo[saliente]
        conteo[palabras[indice]] += 1
        suma_proporciones += len(conteo) / ventana
    return suma_proporciones / (len(palabras) - ventana + 1)


def _contar_frases(texto_normalizado: str, frases: tuple[str, ...]) -> int:
    return sum(
        len(re.findall(rf"(?<!\w){re.escape(frase)}(?!\w)", texto_normalizado)) for frase in frases
    )


def extraer_caracteristicas(texto: str) -> CaracteristicasEstilometricas:
    lexicon = cargar_lexicon_estilometrico()
    fichas = PATRON_PALABRA.findall(texto)
    palabras = [ficha for ficha in fichas if ficha not in MARCADORES]
    numero_palabras = len(palabras)
    divisor = max(numero_palabras, 1)

    texto_sin_marcadores = texto
    for marcador in MARCADORES:
        texto_sin_marcadores = texto_sin_marcadores.replace(marcador, " ")
    letras = [caracter for caracter in texto_sin_marcadores if caracter.isalpha()]
    mayusculas = sum(caracter.isupper() for caracter in letras)

    palabras_normalizadas = [quitar_tildes(palabra.lower()) for palabra in palabras]
    texto_normalizado = " ".join(palabras_normalizadas)
    frecuencias = Counter(palabras_normalizadas)

    positivas = sum(frecuencias[palabra] for palabra in lexicon.polaridad_positiva)
    negativas = sum(frecuencias[palabra] for palabra in lexicon.polaridad_negativa)
    intensificadores = sum(frecuencias[palabra] for palabra in lexicon.intensificadores)
    sensacionalistas = sum(frecuencias[palabra] for palabra in lexicon.sensacionalismo_palabras)
    sensacionalistas += _contar_frases(texto_normalizado, lexicon.sensacionalismo_frases)
    oraciones = [oracion for oracion in PATRON_ORACION.split(texto) if oracion.strip()]
    primera_oracion = oraciones[0] if oraciones else ""
    sensacionalistas += int(bool(PATRON_TITULAR_CON_CIFRA.match(primera_oracion)))

    return CaracteristicasEstilometricas(
        proporcion_mayusculas=mayusculas / max(len(letras), 1),
        proporcion_palabras_en_mayusculas=sum(
            palabra.isupper() and len(palabra) >= LONGITUD_MINIMA_PALABRA_EN_MAYUSCULAS
            for palabra in palabras
        )
        / divisor,
        densidad_exclamaciones=(texto.count("!") + texto.count("¡")) / divisor,
        densidad_interrogaciones=(texto.count("?") + texto.count("¿")) / divisor,
        densidad_signos_repetidos=len(PATRON_SIGNOS_REPETIDOS.findall(texto)) / divisor,
        longitud_media_palabra=sum(len(palabra) for palabra in palabras) / divisor,
        logaritmo_numero_palabras=math.log1p(numero_palabras),
        riqueza_lexica_mattr=calcular_mattr(palabras_normalizadas),
        proporcion_hapax=sum(1 for conteo in frecuencias.values() if conteo == 1) / divisor,
        densidad_emojis=len(PATRON_EMOJI.findall(texto)) / divisor,
        densidad_urls=fichas.count(MARCADOR_URL) / divisor,
        densidad_numeros=fichas.count(MARCADOR_NUMERO) / divisor,
        polaridad=(positivas - negativas) / divisor,
        intensidad_emocional=(positivas + negativas + intensificadores) / divisor,
        puntaje_sensacionalismo=sensacionalistas / max(len(oraciones), 1),
        densidad_segunda_persona=sum(frecuencias[palabra] for palabra in lexicon.segunda_persona)
        / divisor,
    )


def extraer_matriz_caracteristicas(textos: list[str]) -> npt.NDArray[np.float32]:
    if not textos:
        return np.zeros((0, NUMERO_CARACTERISTICAS), dtype=np.float32)
    return np.stack([extraer_caracteristicas(texto).como_vector() for texto in textos])
