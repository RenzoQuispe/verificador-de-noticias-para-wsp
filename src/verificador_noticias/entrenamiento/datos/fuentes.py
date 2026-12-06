"""Registro y descarga reproducible de los conjuntos de datos públicos.

Cada fuente se descarga en su propio directorio dentro de `datos/crudos/` y su suma SHA-256 se
registra en un manifiesto. Si una descarga posterior no coincide con el manifiesto, se rechaza:
así los experimentos quedan atados a una versión exacta de los datos.
"""

import hashlib
import json
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import httpx

registrador = logging.getLogger(__name__)

NOMBRE_MANIFIESTO = "manifiesto_descargas.json"
SEGUNDOS_LIMITE_DESCARGA = 120.0
TAMANO_BLOQUE_BYTES = 1 << 16
# Límite por archivo extraído; los corpus usados pesan menos de 20 MB descomprimidos.
TAMANO_MAXIMO_MIEMBRO_BYTES = 500 * 1024 * 1024


@dataclass(frozen=True)
class FuenteDatos:
    nombre: str
    descripcion: str
    licencia: str
    archivos: dict[str, str]
    # Para archivos .zip: miembros a extraer (ruta dentro del zip -> nombre de destino).
    miembros_a_extraer: dict[str, dict[str, str]] = field(default_factory=dict)


FUENTES_DISPONIBLES: dict[str, FuenteDatos] = {
    "corpus_espanol": FuenteDatos(
        nombre="corpus_espanol",
        descripcion="Spanish Fake News Corpus (Posadas-Durán et al.) y test de FakeDeS 2021",
        licencia="CC BY 4.0 (ver LICENSE.txt del repositorio original)",
        archivos={
            "train.xlsx": "https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/master/train.xlsx",
            "development.xlsx": "https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/master/development.xlsx",
            "test.xlsx": "https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/master/test.xlsx",
            "LICENSE.txt": "https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/master/LICENSE.txt",
        },
    ),
    "liar": FuenteDatos(
        nombre="liar",
        descripcion="LIAR (Wang, 2017): 12 836 declaraciones de PolitiFact con seis niveles",
        licencia="Uso académico según el artículo original (ACL 2017)",
        archivos={"liar_dataset.zip": "https://sites.cs.ucsb.edu/~william/data/liar_dataset.zip"},
        miembros_a_extraer={
            "liar_dataset.zip": {
                "train.tsv": "train.tsv",
                "valid.tsv": "valid.tsv",
                "test.tsv": "test.tsv",
            }
        },
    ),
    "news_commentary": FuenteDatos(
        nombre="news_commentary",
        descripcion="Corpus paralelo inglés-español News-Commentary v16 (OPUS)",
        licencia="Uso de investigación (OPUS / WMT)",
        archivos={
            "en-es.txt.zip": "https://object.pouta.csc.fi/OPUS-News-Commentary/v16/moses/en-es.txt.zip"
        },
        miembros_a_extraer={
            "en-es.txt.zip": {
                "News-Commentary.en-es.en": "news_commentary.en",
                "News-Commentary.en-es.es": "news_commentary.es",
            }
        },
    ),
    "tatoeba": FuenteDatos(
        nombre="tatoeba",
        descripcion="Oraciones conversacionales inglés-español de Tatoeba (OPUS v2023-04-12)",
        licencia="CC BY 2.0 FR",
        archivos={
            "en-es.txt.zip": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/en-es.txt.zip"
        },
        miembros_a_extraer={
            "en-es.txt.zip": {"Tatoeba.en-es.en": "tatoeba.en", "Tatoeba.en-es.es": "tatoeba.es"}
        },
    ),
}


def calcular_sha256(ruta_archivo: Path) -> str:
    resumen = hashlib.sha256()
    with ruta_archivo.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(TAMANO_BLOQUE_BYTES), b""):
            resumen.update(bloque)
    return resumen.hexdigest()


def leer_manifiesto(directorio_crudos: Path) -> dict[str, str]:
    ruta = directorio_crudos / NOMBRE_MANIFIESTO
    if not ruta.exists():
        return {}
    contenido: dict[str, str] = json.loads(ruta.read_text(encoding="utf-8"))
    return contenido


def guardar_manifiesto(directorio_crudos: Path, manifiesto: dict[str, str]) -> None:
    ruta = directorio_crudos / NOMBRE_MANIFIESTO
    ruta.write_text(json.dumps(manifiesto, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def extraer_miembros_zip(ruta_zip: Path, miembros: dict[str, str], destino: Path) -> None:
    """Extrae solo los miembros esperados, buscándolos por nombre de archivo.

    Se escribe cada miembro con un nombre de destino fijo en lugar de usar `extractall`, de modo
    que un zip manipulado no pueda escribir fuera del directorio de destino.
    """
    with zipfile.ZipFile(ruta_zip) as archivo_zip:
        nombres_por_base = {PurePosixPath(nombre).name: nombre for nombre in archivo_zip.namelist()}
        for nombre_miembro, nombre_destino in miembros.items():
            if nombre_miembro not in nombres_por_base:
                raise FileNotFoundError(f"El archivo {ruta_zip.name} no contiene {nombre_miembro}")
            informacion = archivo_zip.getinfo(nombres_por_base[nombre_miembro])
            if informacion.file_size > TAMANO_MAXIMO_MIEMBRO_BYTES:
                raise ValueError(f"{nombre_miembro} excede el tamaño máximo permitido")
            # Copia por bloques con límite real: el tamaño declarado en el zip puede ser falso.
            bytes_escritos = 0
            with (
                archivo_zip.open(informacion) as origen,
                (destino / nombre_destino).open("wb") as salida,
            ):
                for bloque in iter(lambda: origen.read(TAMANO_BLOQUE_BYTES), b""):
                    bytes_escritos += len(bloque)
                    if bytes_escritos > TAMANO_MAXIMO_MIEMBRO_BYTES:
                        raise ValueError(f"{nombre_miembro} excede el tamaño máximo permitido")
                    salida.write(bloque)


def descargar_fuente(fuente: FuenteDatos, directorio_crudos: Path, cliente: httpx.Client) -> None:
    destino = directorio_crudos / fuente.nombre
    destino.mkdir(parents=True, exist_ok=True)
    manifiesto = leer_manifiesto(directorio_crudos)

    for nombre_archivo, url in fuente.archivos.items():
        ruta_archivo = destino / nombre_archivo
        clave_manifiesto = f"{fuente.nombre}/{nombre_archivo}"
        if not ruta_archivo.exists():
            registrador.info("Descargando %s desde %s", clave_manifiesto, url)
            ruta_temporal = ruta_archivo.with_suffix(ruta_archivo.suffix + ".parcial")
            with cliente.stream("GET", url) as respuesta:
                respuesta.raise_for_status()
                with ruta_temporal.open("wb") as archivo:
                    for bloque in respuesta.iter_bytes(TAMANO_BLOQUE_BYTES):
                        archivo.write(bloque)
            ruta_temporal.rename(ruta_archivo)

        suma_calculada = calcular_sha256(ruta_archivo)
        suma_esperada = manifiesto.get(clave_manifiesto)
        if suma_esperada is not None and suma_esperada != suma_calculada:
            raise ValueError(
                f"La suma SHA-256 de {clave_manifiesto} no coincide con el manifiesto; "
                "los datos cambiaron y los experimentos dejarían de ser reproducibles."
            )
        manifiesto[clave_manifiesto] = suma_calculada

        if nombre_archivo in fuente.miembros_a_extraer:
            extraer_miembros_zip(ruta_archivo, fuente.miembros_a_extraer[nombre_archivo], destino)

    guardar_manifiesto(directorio_crudos, manifiesto)
    registrador.info("Fuente %s lista en %s", fuente.nombre, destino)


def descargar_fuentes(nombres: list[str], directorio_crudos: Path) -> None:
    desconocidas = sorted(set(nombres) - FUENTES_DISPONIBLES.keys())
    if desconocidas:
        raise ValueError(f"Fuentes desconocidas: {', '.join(desconocidas)}")
    directorio_crudos.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=SEGUNDOS_LIMITE_DESCARGA, follow_redirects=True) as cliente:
        for nombre in nombres:
            descargar_fuente(FUENTES_DISPONIBLES[nombre], directorio_crudos, cliente)
