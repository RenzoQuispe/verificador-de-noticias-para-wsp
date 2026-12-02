"""Extracción de palabras clave y entidades por reglas y listas de nombres.

No usa modelos preentrenados de reconocimiento de entidades: combina listas curadas
(`recursos/entidades_es.yaml`), patrones de mayúsculas para nombres propios y expresiones
regulares para fechas y cifras. Basta para construir consultas de búsqueda y explicar al usuario
qué se verificó.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import yaml

from verificador_noticias.procesamiento_texto.estilometria import cargar_lexicon_estilometrico
from verificador_noticias.procesamiento_texto.limpieza import (
    MARCADORES,
    PATRON_URL,
    limpiar_texto,
    normalizar_unicode,
    quitar_tildes,
)

MAXIMO_PALABRAS_CLAVE = 8
LONGITUD_MINIMA_PALABRA_CLAVE = 3
# Secuencias de palabras con mayúscula inicial, opcionalmente unidas por "de", "del" o "la".
PATRON_NOMBRE_PROPIO = re.compile(
    r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de\s+|del\s+|la\s+|de\s+la\s+)?[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+"
)
PATRON_SIGLA = re.compile(r"\b[A-ZÁÉÍÓÚÑ]{3,6}\b")
ARTICULOS_INICIALES = ("el ", "la ", "los ", "las ", "un ", "una ", "en ", "de ")
PATRON_CIFRA = re.compile(
    r"(?:S/\s?|US\$\s?|\$\s?)?\d+(?:[.,]\d+)*(?:\s?%|\s(?:soles|millones|mil|personas|casos|muertos))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ListasEntidades:
    instituciones: tuple[str, ...]
    lugares: tuple[str, ...]
    cargos: tuple[str, ...]
    meses: frozenset[str]
    palabras_vacias: frozenset[str]
    verbos_genericos: frozenset[str]


@dataclass
class EntidadesExtraidas:
    palabras_clave: list[str] = field(default_factory=list)
    # Palabras clave sin lugares ni cargos: identifican el hecho y miden la relevancia de la
    # evidencia ("toque", "queda") mejor que términos genéricos como "lima".
    palabras_distintivas: list[str] = field(default_factory=list)
    personas: list[str] = field(default_factory=list)
    instituciones: list[str] = field(default_factory=list)
    lugares: list[str] = field(default_factory=list)
    fechas: list[str] = field(default_factory=list)
    cifras: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)


def _normalizar(texto: str) -> str:
    return quitar_tildes(texto.lower()).strip()


@lru_cache(maxsize=1)
def cargar_listas_entidades() -> ListasEntidades:
    ruta = resources.files("verificador_noticias.procesamiento_texto").joinpath(
        "recursos/entidades_es.yaml"
    )
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    # YAML 1.1 convierte "no", "si" u "on" en booleanos si no van entre comillas.
    no_textuales = [
        (clave, valor)
        for clave, valores in datos.items()
        if isinstance(valores, list)
        for valor in valores
        if not isinstance(valor, str)
    ]
    if no_textuales:
        raise ValueError(
            f"Entradas no textuales en entidades_es.yaml (use comillas): {no_textuales}"
        )

    # Las frases más largas primero, para que "ministerio de salud" gane a "salud".
    def ordenar(valores: list[str]) -> tuple[str, ...]:
        return tuple(sorted({_normalizar(v) for v in valores}, key=len, reverse=True))

    return ListasEntidades(
        instituciones=ordenar(datos["instituciones"]),
        lugares=ordenar(datos["lugares"]),
        cargos=ordenar(datos["cargos"]),
        meses=frozenset(_normalizar(m) for m in datos["meses"]),
        palabras_vacias=frozenset(_normalizar(p) for p in datos["palabras_vacias"]),
        verbos_genericos=frozenset(_normalizar(p) for p in datos["verbos_genericos"]),
    )


def _buscar_en_lista(texto_normalizado: str, lista: tuple[str, ...]) -> list[str]:
    encontradas: list[str] = []
    for entrada in lista:
        if re.search(rf"(?<!\w){re.escape(entrada)}(?!\w)", texto_normalizado) and not any(
            entrada in mayor for mayor in encontradas
        ):
            encontradas.append(entrada)
    return encontradas


def _patron_fecha(meses: frozenset[str]) -> re.Pattern[str]:
    nombres = "|".join(sorted(meses))
    return re.compile(
        rf"\b\d{{1,2}}\s+de\s+(?:{nombres})(?:\s+de(?:l)?\s+\d{{4}})?\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b",
        re.IGNORECASE,
    )


def extraer_entidades(texto: str) -> EntidadesExtraidas:
    listas = cargar_listas_entidades()
    original = normalizar_unicode(texto)
    urls = [coincidencia.group(0).rstrip(".,;)") for coincidencia in PATRON_URL.finditer(original)]
    sin_urls = PATRON_URL.sub(" ", original)
    normalizado = _normalizar(sin_urls)

    instituciones = _buscar_en_lista(normalizado, listas.instituciones)
    # Palabras gritadas ("URGENTE", "ALERTA") no son siglas ni sirven como términos de búsqueda.
    lexicon = cargar_lexicon_estilometrico()
    palabras_de_frases_gancho = {
        palabra for frase in lexicon.sensacionalismo_frases for palabra in frase.split()
    }
    excluidas = (
        listas.palabras_vacias
        | lexicon.sensacionalismo_palabras
        | lexicon.intensificadores
        | frozenset(palabras_de_frases_gancho)
    )
    instituciones += [
        sigla
        for sigla in dict.fromkeys(PATRON_SIGLA.findall(sin_urls))
        if _normalizar(sigla) not in instituciones and _normalizar(sigla) not in excluidas
    ]
    lugares = _buscar_en_lista(normalizado, listas.lugares)
    nombres_conocidos = set(instituciones) | set(lugares)
    personas = [
        nombre
        for nombre in dict.fromkeys(PATRON_NOMBRE_PROPIO.findall(sin_urls))
        if not _normalizar(nombre).startswith(ARTICULOS_INICIALES)
        and _normalizar(nombre) not in nombres_conocidos
        and not any(_normalizar(nombre).startswith(lugar) for lugar in lugares)
    ]
    fechas = list(dict.fromkeys(m.group(0) for m in _patron_fecha(listas.meses).finditer(sin_urls)))
    cifras = list(dict.fromkeys(m.group(0).strip() for m in PATRON_CIFRA.finditer(sin_urls)))

    limpio = limpiar_texto(sin_urls, convertir_a_minusculas=True)
    palabras = [
        palabra
        for palabra in re.findall(r"[^\W\d_]+", quitar_tildes(limpio))
        if len(palabra) >= LONGITUD_MINIMA_PALABRA_CLAVE
        and palabra not in excluidas
        and palabra not in listas.verbos_genericos
        and palabra not in listas.meses
        and f"<{palabra}>" not in MARCADORES
    ]
    frecuencias = Counter(palabras)
    # Las palabras que forman parte de entidades ya detectadas tienen prioridad en las consultas.
    palabras_entidades = {
        p for entidad in instituciones + lugares + personas for p in _normalizar(entidad).split()
    }
    palabras_clave = sorted(
        frecuencias, key=lambda p: (p in palabras_entidades, frecuencias[p], len(p)), reverse=True
    )[:MAXIMO_PALABRAS_CLAVE]
    palabras_genericas = {p for lugar in lugares for p in lugar.split()} | set(listas.cargos)
    palabras_distintivas = [p for p in palabras_clave if p not in palabras_genericas]

    return EntidadesExtraidas(
        palabras_clave=palabras_clave,
        palabras_distintivas=palabras_distintivas or palabras_clave,
        personas=personas,
        instituciones=instituciones,
        lugares=lugares,
        fechas=fechas,
        cifras=cifras,
        urls=urls,
    )
