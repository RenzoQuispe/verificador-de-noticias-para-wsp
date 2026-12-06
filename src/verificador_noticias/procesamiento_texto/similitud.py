"""Huellas y medidas de similitud entre textos, sin modelos entrenados.

Se usan para deduplicar datos, para el caché de cadenas repetidas y para comparar una afirmación
con la evidencia externa. Todas trabajan sobre texto limpio, en minúsculas y sin tildes, de modo
que variaciones de formato típicas de WhatsApp (mayúsculas, tildes, emojis) no cambian el valor.
"""

import hashlib
import math
import re
from collections import Counter

from verificador_noticias.procesamiento_texto.limpieza import limpiar_texto, quitar_tildes

PATRON_PALABRA = re.compile(r"<\w+>|\w+")


def normalizar_para_comparar(texto: str) -> str:
    return quitar_tildes(limpiar_texto(texto, convertir_a_minusculas=True))


def calcular_huella_texto(texto: str) -> str:
    """SHA-256 del texto sin tildes, mayúsculas ni signos: detecta duplicados exactos."""
    normalizado = re.sub(r"\W+", " ", quitar_tildes(texto).lower()).strip()
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()


def extraer_palabras(texto: str) -> list[str]:
    return PATRON_PALABRA.findall(normalizar_para_comparar(texto))


def extraer_shingles(texto: str, tamano: int = 3) -> set[tuple[str, ...]]:
    """Secuencias contiguas de `tamano` palabras."""
    palabras = extraer_palabras(texto)
    return {tuple(palabras[i : i + tamano]) for i in range(max(0, len(palabras) - tamano + 1))}


def calcular_contencion(consulta: str, candidato: str, tamano: int = 3) -> float:
    """Fracción de las secuencias de la consulta presentes en el candidato.

    Es asimétrica a propósito: una cadena recortada o con texto añadido sigue contenida en la
    versión completa ya verificada.
    """
    secuencias_consulta = extraer_shingles(consulta, tamano)
    if not secuencias_consulta:
        return 0.0
    return len(secuencias_consulta & extraer_shingles(candidato, tamano)) / len(secuencias_consulta)


def similitud_coseno_palabras(
    texto_a: str, texto_b: str, palabras_ignoradas: frozenset[str] = frozenset()
) -> float:
    """Coseno entre frecuencias de palabras; rápido y sin vocabulario entrenado."""
    frecuencias_a = Counter(p for p in extraer_palabras(texto_a) if p not in palabras_ignoradas)
    frecuencias_b = Counter(p for p in extraer_palabras(texto_b) if p not in palabras_ignoradas)
    if not frecuencias_a or not frecuencias_b:
        return 0.0
    producto = sum(
        frecuencias_a[p] * frecuencias_b[p] for p in frecuencias_a.keys() & frecuencias_b.keys()
    )
    norma_a = math.sqrt(sum(v * v for v in frecuencias_a.values()))
    norma_b = math.sqrt(sum(v * v for v in frecuencias_b.values()))
    return producto / (norma_a * norma_b)
