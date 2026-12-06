"""Limpieza y normalización de texto, idéntica en entrenamiento e inferencia.

Los datasets llegan con convenciones distintas: el corpus español de entrenamiento reemplazó los
números por `*NUMBER*` y repite el titular como primera línea del texto, mientras que el test de
FakeDeS conserva los dígitos y separa el titular. Si no se unifican, un modelo aprende a
reconocer el marcador `*NUMBER*` en lugar del contenido. Por eso todas las cifras, enlaces,
correos, teléfonos y menciones se sustituyen por los mismos marcadores en cualquier origen.
"""

import html
import re
import unicodedata

MARCADOR_NUMERO = "<numero>"
MARCADOR_URL = "<url>"
MARCADOR_CORREO = "<correo>"
MARCADOR_TELEFONO = "<telefono>"
MARCADOR_MENCION = "<mencion>"
MARCADORES = (MARCADOR_NUMERO, MARCADOR_URL, MARCADOR_CORREO, MARCADOR_TELEFONO, MARCADOR_MENCION)

# Marcadores que el corpus español original ya trae sustituidos.
EQUIVALENCIAS_MARCADORES_CORPUS = {
    "*NUMBER*": MARCADOR_NUMERO,
    "*URL*": MARCADOR_URL,
    "*PHONE*": MARCADOR_TELEFONO,
    "*EMAIL*": MARCADOR_CORREO,
}

PATRON_MARCADORES_CORPUS = re.compile(r"\*(?:NUMBER|URL|PHONE|EMAIL)\*")
# Excluye los marcadores propios para que limpiar un texto ya limpio no los borre (idempotencia).
PATRON_ETIQUETA_HTML = re.compile(
    r"<(?!(?:numero|url|correo|telefono|mencion)>)\s*/?\s*[a-zA-Z][^<>]{0,200}>"
)
PATRON_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PATRON_CORREO = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PATRON_TELEFONO = re.compile(r"(?<![\w<])\+?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,4}(?![\w>])")
PATRON_MENCION = re.compile(r"(?<!\w)@\w{2,}")
# Cifras con separadores de miles o decimales ("1.500", "3,5", "2026") y porcentajes.
PATRON_NUMERO = re.compile(r"(?<![\w<])\d+(?:[.,]\d+)*(?![\w>])")
PATRON_CARACTERES_INVISIBLES = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
PATRON_ESPACIOS_HORIZONTALES = re.compile(r"[ \t\f\v]+")
PATRON_SALTOS_MULTIPLES = re.compile(r"\n{3,}")

AGENCIAS_DE_NOTICIAS = (
    "EFE",
    "AFP",
    "Reuters",
    "AP",
    "Europa Press",
    "Notimex",
    "ANSA",
    "DPA",
    "Xinhua",
    "Andina",
)
# Firmas de agencia al inicio del cuerpo, por ejemplo "MADRID (EFE).-" o "(Reuters) -". Son un
# atajo conocido: en algunos corpus solo las noticias verdaderas llevan firma de agencia.
PATRON_FIRMA_AGENCIA = re.compile(
    r"^\s*(?:[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ.,\s]{0,60})?\(\s*(?:"
    + "|".join(re.escape(agencia) for agencia in AGENCIAS_DE_NOTICIAS)
    + r")\s*\)\s*[.\-–—:]*\s*",
)


def quitar_tildes(texto: str) -> str:
    """Elimina diacríticos conservando la ñ como n; útil para comparar con lexicones."""
    descompuesto = unicodedata.normalize("NFD", texto)
    return "".join(caracter for caracter in descompuesto if unicodedata.category(caracter) != "Mn")


def normalizar_unicode(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto)
    texto = PATRON_CARACTERES_INVISIBLES.sub("", texto)
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    # Caracteres de control distintos del salto de línea y el tabulador.
    return "".join(
        caracter
        for caracter in texto
        if caracter in "\n\t" or unicodedata.category(caracter) != "Cc"
    )


def eliminar_html(texto: str) -> str:
    """Decodifica entidades antes de quitar etiquetas: si se hiciera al revés, "&lt;p&gt;" (HTML
    escapado, frecuente en RSS) se convertiría en "<p>" después de la limpieza. Se decodifica dos
    veces para cubrir contenido escapado dos veces ("&amp;lt;p&amp;gt;")."""
    return PATRON_ETIQUETA_HTML.sub(" ", html.unescape(html.unescape(texto)))


def reemplazar_entidades_por_marcadores(texto: str) -> str:
    """El orden importa: enlaces y correos antes que teléfonos, y teléfonos antes que cifras."""
    texto = PATRON_MARCADORES_CORPUS.sub(
        lambda coincidencia: f" {EQUIVALENCIAS_MARCADORES_CORPUS[coincidencia.group(0)]} ", texto
    )
    texto = PATRON_URL.sub(f" {MARCADOR_URL} ", texto)
    texto = PATRON_CORREO.sub(f" {MARCADOR_CORREO} ", texto)
    texto = PATRON_TELEFONO.sub(
        lambda coincidencia: _clasificar_secuencia_numerica(coincidencia.group(0)), texto
    )
    texto = PATRON_MENCION.sub(f" {MARCADOR_MENCION} ", texto)
    return PATRON_NUMERO.sub(f" {MARCADOR_NUMERO} ", texto)


def _clasificar_secuencia_numerica(secuencia: str) -> str:
    """Solo se considera teléfono si tiene entre 7 y 15 dígitos; si no, se deja para cifras."""
    cantidad_digitos = sum(caracter.isdigit() for caracter in secuencia)
    if 7 <= cantidad_digitos <= 15 and not re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", secuencia):
        return f" {MARCADOR_TELEFONO} "
    return secuencia


def eliminar_firma_de_agencia(texto: str) -> str:
    return PATRON_FIRMA_AGENCIA.sub("", texto, count=1)


def normalizar_espacios(texto: str) -> str:
    lineas = [PATRON_ESPACIOS_HORIZONTALES.sub(" ", linea).strip() for linea in texto.split("\n")]
    return PATRON_SALTOS_MULTIPLES.sub("\n\n", "\n".join(lineas)).strip()


def limpiar_texto(texto: str | None, convertir_a_minusculas: bool = False) -> str:
    """Pipeline completo de limpieza; conserva mayúsculas por defecto para la estilometría."""
    if not texto:
        return ""
    texto = normalizar_unicode(str(texto))
    texto = eliminar_html(texto)
    texto = reemplazar_entidades_por_marcadores(texto)
    texto = normalizar_espacios(texto)
    return texto.lower() if convertir_a_minusculas else texto


def _clave_comparacion(texto: str) -> str:
    return re.sub(r"\W+", "", quitar_tildes(texto).lower())


def separar_titular_y_cuerpo(titular: str | None, texto: str | None) -> tuple[str, str]:
    """Quita el titular del inicio del cuerpo cuando el dataset lo repite como primera línea."""
    titular_limpio = limpiar_texto(titular)
    cuerpo_limpio = limpiar_texto(texto)
    if not titular_limpio or not cuerpo_limpio:
        return titular_limpio, cuerpo_limpio

    primera_linea, _, resto = cuerpo_limpio.partition("\n")
    if _clave_comparacion(primera_linea) == _clave_comparacion(titular_limpio):
        cuerpo_limpio = resto.strip()
    return titular_limpio, eliminar_firma_de_agencia(cuerpo_limpio)


def componer_texto_entrada(titular: str, cuerpo: str) -> str:
    """Formato único de entrada a los modelos: titular, salto de línea y cuerpo."""
    return "\n".join(parte for parte in (titular, cuerpo) if parte)
