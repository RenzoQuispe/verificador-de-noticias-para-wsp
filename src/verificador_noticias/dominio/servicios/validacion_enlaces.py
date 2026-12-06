"""Validación de enlaces: fuente confiable, suplantación (typosquatting) y alertas del dominio.

Las reglas de suplantación cubren los trucos más comunes en cadenas de WhatsApp:
    - mismo nombre con otra terminación:        elcomercio.com    frente a elcomercio.pe
    - nombre real con añadidos:                 elcomercio-pe.com, rpp-noticias.net
    - una o dos letras cambiadas u homoglifos:  e1comercio.pe, rqp.pe, eIcomercio.pe
    - el dominio real como subdominio:          elcomercio.pe.noticias-hoy.com
"""

import ipaddress
import re
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

import tldextract

from verificador_noticias.dominio.entidades.verificacion import AnalisisEnlace

DIAS_DOMINIO_RECIENTE = 180
LONGITUD_MINIMA_PARA_DISTANCIA = 5
# Sustituciones visuales habituales; "rn" se lee como "m" en muchas tipografías.
HOMOGLIFOS = {
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "rn": "m",
    "vv": "w",
    "i": "l",
}

# Instancia sin descargas: usa la lista de sufijos públicos incluida en el paquete.
_EXTRACTOR_DOMINIOS = tldextract.TLDExtract(suffix_list_urls=())


@dataclass(frozen=True)
class CatalogoFuentes:
    """Conocimiento curado sobre fuentes; lo carga la infraestructura desde un YAML."""

    confiabilidad_por_dominio: dict[str, float]
    verificadores: frozenset[str]
    no_confiables: dict[str, str]
    acortadores: frozenset[str]
    confiabilidad_desconocida: float = 0.3

    def confiabilidad(self, dominio: str) -> float:
        if dominio in self.no_confiables:
            return 0.0
        return self.confiabilidad_por_dominio.get(dominio, self.confiabilidad_desconocida)

    def es_verificador(self, dominio: str) -> bool:
        return dominio in self.verificadores


@dataclass(frozen=True)
class PartesDominio:
    registrado: str
    nombre_base: str
    sufijo: str
    subdominio: str


def extraer_partes_dominio(url_o_dominio: str) -> PartesDominio:
    texto = url_o_dominio if "://" in url_o_dominio else f"http://{url_o_dominio}"
    anfitrion = (urlsplit(texto).hostname or "").lower().rstrip(".")
    partes = _EXTRACTOR_DOMINIOS(anfitrion)
    registrado = f"{partes.domain}.{partes.suffix}" if partes.suffix else partes.domain
    return PartesDominio(registrado, partes.domain, partes.suffix, partes.subdomain)


def distancia_edicion(primera: str, segunda: str) -> int:
    """Distancia de Levenshtein con programación dinámica en dos filas."""
    if len(primera) < len(segunda):
        primera, segunda = segunda, primera
    anterior = list(range(len(segunda) + 1))
    for indice_primera, caracter_primera in enumerate(primera, start=1):
        actual = [indice_primera]
        for indice_segunda, caracter_segunda in enumerate(segunda, start=1):
            actual.append(
                min(
                    anterior[indice_segunda] + 1,
                    actual[indice_segunda - 1] + 1,
                    anterior[indice_segunda - 1] + (caracter_primera != caracter_segunda),
                )
            )
        anterior = actual
    return anterior[-1]


def normalizar_homoglifos(nombre: str) -> str:
    resultado = nombre.lower()
    for original, reemplazo in HOMOGLIFOS.items():
        resultado = resultado.replace(original, reemplazo)
    return resultado


def detectar_suplantacion(partes: PartesDominio, catalogo: CatalogoFuentes) -> str | None:
    """Devuelve el dominio confiable que se intenta imitar, si lo hay."""
    if partes.registrado in catalogo.confiabilidad_por_dominio:
        return None
    nombre = partes.nombre_base.lower()
    for dominio_confiable in catalogo.confiabilidad_por_dominio:
        confiable = extraer_partes_dominio(dominio_confiable)
        base_confiable = confiable.nombre_base.lower()
        if len(base_confiable) < LONGITUD_MINIMA_PARA_DISTANCIA:
            # Nombres cortos (rpp, bbc) solo se comparan por igualdad o como prefijo con guion.
            if nombre == base_confiable or nombre.startswith(f"{base_confiable}-"):
                return dominio_confiable
            continue
        if nombre == base_confiable:
            return dominio_confiable
        fragmentos = re.split(r"[-_.]", nombre)
        if base_confiable in fragmentos or nombre.replace("-", "").startswith(base_confiable):
            return dominio_confiable
        if base_confiable in partes.subdominio.split("."):
            return dominio_confiable
        limite = 1 if len(base_confiable) < 9 else 2
        if (
            distancia_edicion(normalizar_homoglifos(nombre), normalizar_homoglifos(base_confiable))
            <= limite
        ):
            return dominio_confiable
    return None


def _es_direccion_ip(anfitrion: str) -> bool:
    try:
        ipaddress.ip_address(anfitrion.strip("[]"))
    except ValueError:
        return False
    return True


def analizar_enlace(
    url: str,
    catalogo: CatalogoFuentes,
    fecha_creacion: date | None,
    fuente_antiguedad: str | None,
    hoy: date,
) -> AnalisisEnlace:
    partes = extraer_partes_dominio(url)
    anfitrion = (urlsplit(url if "://" in url else f"http://{url}").hostname or "").lower()
    alertas: list[str] = []
    suplanta_a = detectar_suplantacion(partes, catalogo)
    if suplanta_a:
        alertas.append(f"el dominio imita a {suplanta_a}")
    motivo_no_confiable = catalogo.no_confiables.get(partes.registrado)
    if motivo_no_confiable:
        alertas.append(f"sitio identificado como {motivo_no_confiable}")
    if partes.registrado in catalogo.acortadores:
        alertas.append("enlace acortado que oculta el destino real")
    if _es_direccion_ip(anfitrion):
        alertas.append("el enlace apunta a una dirección IP en lugar de un dominio")
    if "xn--" in anfitrion:
        alertas.append("dominio con caracteres internacionales que pueden imitar letras latinas")
    if url.lower().startswith("http://"):
        alertas.append("conexión sin cifrar (http)")
    antiguedad_dias = (hoy - fecha_creacion).days if fecha_creacion else None
    if antiguedad_dias is not None and antiguedad_dias < DIAS_DOMINIO_RECIENTE:
        alertas.append(f"dominio muy reciente ({antiguedad_dias} días)")
    return AnalisisEnlace(
        url=url,
        dominio_registrado=partes.registrado,
        es_confiable=catalogo.confiabilidad(partes.registrado) >= 0.7,
        es_verificador=catalogo.es_verificador(partes.registrado),
        suplanta_a=suplanta_a,
        es_satirico_o_no_confiable=motivo_no_confiable is not None,
        antiguedad_dias=antiguedad_dias,
        fuente_antiguedad=fuente_antiguedad,
        alertas=tuple(alertas),
    )
