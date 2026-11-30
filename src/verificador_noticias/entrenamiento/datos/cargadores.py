"""Cargadores que llevan cada dataset a un esquema tabular común.

Columnas del esquema común:
    id_registro, titular, cuerpo, texto, etiqueta, idioma, conjunto_origen, tema, fuente

`etiqueta` sigue la convención del informe: 1 = noticia falsa, 0 = noticia verídica.
`fuente` se conserva solo para análisis de errores y auditoría de atajos; nunca debe usarse como
entrada de un modelo, porque en el corpus español identifica casi por sí sola la clase.
"""

import logging
import unicodedata
from pathlib import Path

import pandas as pd

from verificador_noticias.procesamiento_texto.limpieza import (
    componer_texto_entrada,
    limpiar_texto,
    quitar_tildes,
    separar_titular_y_cuerpo,
)

registrador = logging.getLogger(__name__)

ETIQUETA_FALSA = 1
ETIQUETA_VERIDICA = 0
COLUMNAS_ESQUEMA = (
    "id_registro",
    "titular",
    "cuerpo",
    "texto",
    "etiqueta",
    "idioma",
    "conjunto_origen",
    "tema",
    "fuente",
)

# El train usa "Fake"/"True"; el test de FakeDeS usa booleanos donde True significa verídica.
ETIQUETAS_CORPUS_ESPANOL: dict[object, int] = {
    "fake": ETIQUETA_FALSA,
    "true": ETIQUETA_VERIDICA,
    False: ETIQUETA_FALSA,
    True: ETIQUETA_VERIDICA,
}
TEMAS_UNIFICADOS = {
    "politics": "politica",
    "politica": "politica",
    "entertainment": "entretenimiento",
    "society": "sociedad",
    "sociedad": "sociedad",
    "sport": "deporte",
    "deporte": "deporte",
    "science": "ciencia",
    "ciencia": "ciencia",
    "health": "salud",
    "economy": "economia",
    "security": "seguridad",
    "education": "educacion",
    "covid-19": "covid19",
    "internacional": "internacional",
    "ambiental": "ambiente",
}

# LIAR: seis niveles de veracidad. "half-true" es ambiguo y se excluye por defecto.
ETIQUETAS_LIAR: dict[str, int | None] = {
    "pants-fire": ETIQUETA_FALSA,
    "false": ETIQUETA_FALSA,
    "barely-true": ETIQUETA_FALSA,
    "half-true": None,
    "mostly-true": ETIQUETA_VERIDICA,
    "true": ETIQUETA_VERIDICA,
}
COLUMNAS_LIAR = (
    "id_declaracion",
    "etiqueta_original",
    "declaracion",
    "temas",
    "orador",
    "cargo",
    "estado",
    "partido",
    "pants_fire",
    "false",
    "barely_true",
    "half_true",
    "mostly_true",
    "contexto",
)
ETIQUETAS_CASOS_PERU = {"falsa": ETIQUETA_FALSA, "verdadera": ETIQUETA_VERIDICA}


def contar_palabras(serie: pd.Series) -> pd.Series:
    return serie.map(lambda texto: len(str(texto).split())).astype("int64")


def _normalizar_tema(tema: object) -> str:
    clave = quitar_tildes(str(tema).strip().lower())
    return TEMAS_UNIFICADOS.get(clave, clave or "desconocido")


def _mapear_etiqueta_corpus_espanol(valor: object) -> int:
    clave = valor.strip().lower() if isinstance(valor, str) else valor
    if clave not in ETIQUETAS_CORPUS_ESPANOL:
        raise ValueError(f"Etiqueta desconocida en el corpus español: {valor!r}")
    return ETIQUETAS_CORPUS_ESPANOL[clave]


def _construir_registros(
    datos: pd.DataFrame, idioma: str, conjunto_origen: str, prefijo_id: str
) -> pd.DataFrame:
    """Aplica limpieza, separa titular y cuerpo, y compone el texto de entrada."""
    partes = [
        separar_titular_y_cuerpo(
            None if pd.isna(titular) else str(titular), None if pd.isna(cuerpo) else str(cuerpo)
        )
        for titular, cuerpo in zip(datos["titular"], datos["cuerpo"], strict=True)
    ]
    resultado = pd.DataFrame(
        {
            "id_registro": [f"{prefijo_id}_{identificador}" for identificador in datos["id"]],
            "titular": [titular for titular, _ in partes],
            "cuerpo": [cuerpo for _, cuerpo in partes],
            "etiqueta": datos["etiqueta"].astype("int64").to_numpy(),
            "idioma": idioma,
            "conjunto_origen": conjunto_origen,
            "tema": datos["tema"].map(_normalizar_tema).to_numpy(),
            "fuente": datos["fuente"].fillna("").astype(str).str.strip().to_numpy(),
        }
    )
    resultado["texto"] = [
        componer_texto_entrada(titular, cuerpo)
        for titular, cuerpo in zip(resultado["titular"], resultado["cuerpo"], strict=True)
    ]
    vacios = resultado["texto"].str.len() == 0
    if vacios.any():
        registrador.warning("Se descartan %d registros vacíos de %s", vacios.sum(), conjunto_origen)
    return resultado.loc[~vacios, list(COLUMNAS_ESQUEMA)].reset_index(drop=True)


def _leer_excel_corpus_espanol(ruta: Path) -> pd.DataFrame:
    datos = pd.read_excel(ruta)
    datos.columns = [str(columna).strip().lower() for columna in datos.columns]
    datos = datos.rename(
        columns={
            "category": "etiqueta",
            "topic": "tema",
            "topics": "tema",
            "source": "fuente",
            "headline": "titular",
            "text": "cuerpo",
        }
    )
    faltantes = {"id", "etiqueta", "tema", "fuente", "titular", "cuerpo"} - set(datos.columns)
    if faltantes:
        raise ValueError(f"{ruta.name} no tiene las columnas esperadas: {sorted(faltantes)}")
    datos["etiqueta"] = datos["etiqueta"].map(_mapear_etiqueta_corpus_espanol)
    return datos


def cargar_corpus_espanol(directorio: Path) -> dict[str, pd.DataFrame]:
    """Devuelve 'desarrollo' (train + development, 971 noticias) y 'prueba_fakedes' (572)."""
    desarrollo = pd.concat(
        [
            _leer_excel_corpus_espanol(directorio / "train.xlsx").assign(
                id=lambda d: "tr" + d["id"].astype(str)
            ),
            _leer_excel_corpus_espanol(directorio / "development.xlsx").assign(
                id=lambda d: "dv" + d["id"].astype(str)
            ),
        ],
        ignore_index=True,
    )
    prueba = _leer_excel_corpus_espanol(directorio / "test.xlsx")
    return {
        "desarrollo": _construir_registros(desarrollo, "es", "corpus_espanol", "es"),
        "prueba_fakedes": _construir_registros(prueba, "es", "fakedes_2021_test", "fakedes"),
    }


def cargar_liar(directorio: Path, excluir_medio_verdadero: bool = True) -> dict[str, pd.DataFrame]:
    """Carga los tres splits oficiales de LIAR con etiquetas binarias."""
    resultado: dict[str, pd.DataFrame] = {}
    for nombre_split, nombre_archivo in (
        ("entrenamiento", "train.tsv"),
        ("validacion", "valid.tsv"),
        ("prueba", "test.tsv"),
    ):
        datos = pd.read_csv(
            directorio / nombre_archivo,
            sep="\t",
            header=None,
            names=list(COLUMNAS_LIAR),
            quoting=3,
            dtype=str,
            keep_default_na=False,
        )
        mapeo = dict(ETIQUETAS_LIAR)
        if not excluir_medio_verdadero:
            mapeo["half-true"] = ETIQUETA_VERIDICA
        desconocidas = set(datos["etiqueta_original"]) - mapeo.keys()
        if desconocidas:
            raise ValueError(f"Etiquetas desconocidas en LIAR: {sorted(desconocidas)}")
        datos["etiqueta"] = datos["etiqueta_original"].map(mapeo)
        datos = datos.dropna(subset=["etiqueta"])
        tabla = pd.DataFrame(
            {
                "id": datos["id_declaracion"].str.replace(".json", "", regex=False),
                "titular": "",
                "cuerpo": datos["declaracion"],
                "etiqueta": datos["etiqueta"].astype("int64"),
                "tema": datos["temas"].str.split(",").str[0].fillna(""),
                "fuente": datos["orador"],
            }
        )
        resultado[nombre_split] = _construir_registros(tabla, "en", f"liar_{nombre_split}", "liar")
    return resultado


def cargar_casos_peru(ruta_csv: Path) -> pd.DataFrame:
    """Casos locales verificados por el equipo; formato documentado en datos/README.md."""
    datos = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
    requeridas = {"id", "titular", "texto", "etiqueta", "fuente_verificacion", "tema"}
    faltantes = requeridas - set(datos.columns)
    if faltantes:
        raise ValueError(f"{ruta_csv.name} no tiene las columnas: {sorted(faltantes)}")
    etiquetas = datos["etiqueta"].str.strip().str.lower()
    desconocidas = set(etiquetas) - ETIQUETAS_CASOS_PERU.keys()
    if desconocidas:
        raise ValueError(f"Etiquetas no válidas en casos Perú: {sorted(desconocidas)}")
    tabla = pd.DataFrame(
        {
            "id": datos["id"],
            "titular": datos["titular"],
            "cuerpo": datos["texto"],
            "etiqueta": etiquetas.map(ETIQUETAS_CASOS_PERU).astype("int64"),
            "tema": datos["tema"],
            "fuente": datos["fuente_verificacion"],
        }
    )
    return _construir_registros(tabla, "es", "casos_peru", "peru")


def cargar_corpus_paralelo(
    ruta_ingles: Path,
    ruta_espanol: Path,
    longitud_minima_palabras: int = 4,
    longitud_maxima_palabras: int = 80,
) -> pd.DataFrame:
    """Pares de oraciones alineadas línea a línea, limpias y sin duplicados."""
    lineas_ingles = ruta_ingles.read_text(encoding="utf-8").splitlines()
    lineas_espanol = ruta_espanol.read_text(encoding="utf-8").splitlines()
    if len(lineas_ingles) != len(lineas_espanol):
        raise ValueError("Los archivos del corpus paralelo no tienen el mismo número de líneas.")
    pares = pd.DataFrame(
        {
            "texto_en": [limpiar_texto(linea) for linea in lineas_ingles],
            "texto_es": [limpiar_texto(linea) for linea in lineas_espanol],
        }
    )
    palabras_en = contar_palabras(pares["texto_en"])
    palabras_es = contar_palabras(pares["texto_es"])
    validos = (
        palabras_en.between(longitud_minima_palabras, longitud_maxima_palabras)
        & palabras_es.between(longitud_minima_palabras, longitud_maxima_palabras)
        # Pares con longitudes muy dispares suelen ser alineaciones erróneas.
        & ((palabras_en / palabras_es.clip(lower=1)).between(0.5, 2.0))
    )
    return pares.loc[validos].drop_duplicates().reset_index(drop=True)


def cargar_oraciones_monolingues(ruta: Path, maximo: int | None = None) -> list[str]:
    """Oraciones de un lado de un corpus OPUS (por ejemplo, Tatoeba en español)."""
    lineas = (
        unicodedata.normalize("NFC", linea).strip()
        for linea in ruta.read_text(encoding="utf-8").splitlines()
    )
    unicas = list(dict.fromkeys(linea for linea in lineas if linea))
    return unicas[:maximo] if maximo is not None else unicas
