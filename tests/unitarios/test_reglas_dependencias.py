"""Verifica que las capas respeten la dirección de dependencias de la arquitectura hexagonal."""

import ast
from pathlib import Path

import pytest

RAIZ_PAQUETE = Path(__file__).resolve().parents[2] / "src" / "verificador_noticias"

# El dominio y la aplicación deben poder probarse sin infraestructura ni bibliotecas pesadas.
IMPORTACIONES_PROHIBIDAS_POR_CAPA: dict[str, set[str]] = {
    "dominio": {
        "fastapi",
        "sqlalchemy",
        "asyncpg",
        "redis",
        "httpx",
        "torch",
        "mlflow",
        "ddgs",
        "feedparser",
        "trafilatura",
        "pytesseract",
        "verificador_noticias.infraestructura",
        "verificador_noticias.puntos_entrada",
        "verificador_noticias.aplicacion",
        "verificador_noticias.entrenamiento",
    },
    "aplicacion": {
        "fastapi",
        "sqlalchemy",
        "asyncpg",
        "redis",
        "httpx",
        "mlflow",
        "verificador_noticias.infraestructura",
        "verificador_noticias.puntos_entrada",
        "verificador_noticias.entrenamiento",
        "torch",
        "verificador_noticias.inferencia",
    },
    "inferencia": {
        "fastapi",
        "sqlalchemy",
        "redis",
        "mlflow",
        "verificador_noticias.entrenamiento",
        "verificador_noticias.infraestructura",
        "verificador_noticias.puntos_entrada",
    },
}


def obtener_modulos_importados(ruta_archivo: Path) -> set[str]:
    arbol = ast.parse(ruta_archivo.read_text(encoding="utf-8"))
    modulos: set[str] = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            modulos.update(alias.name for alias in nodo.names)
        elif isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.level == 0:
            modulos.add(nodo.module)
    return modulos


def es_importacion_prohibida(modulo: str, prohibidos: set[str]) -> bool:
    return any(
        modulo == prohibido or modulo.startswith(prohibido + ".") for prohibido in prohibidos
    )


@pytest.mark.parametrize("capa", sorted(IMPORTACIONES_PROHIBIDAS_POR_CAPA))
def test_capa_no_importa_dependencias_prohibidas(capa: str) -> None:
    prohibidos = IMPORTACIONES_PROHIBIDAS_POR_CAPA[capa]
    violaciones = [
        f"{ruta.relative_to(RAIZ_PAQUETE)} importa {modulo}"
        for ruta in (RAIZ_PAQUETE / capa).rglob("*.py")
        for modulo in obtener_modulos_importados(ruta)
        if es_importacion_prohibida(modulo, prohibidos)
    ]

    assert not violaciones, "Violaciones de la arquitectura:\n" + "\n".join(violaciones)


PAQUETE_REFERENCIA_PREENTRENADA = "referencia_preentrenada"
MODULOS_CON_PESOS_EXTERNOS = {"transformers", "huggingface_hub", "sentence_transformers", "timm"}
# Solo la raíz de composición puede ensamblar el modelo de referencia junto a las demás ramas.
PAQUETES_QUE_PUEDEN_IMPORTAR_REFERENCIA = {PAQUETE_REFERENCIA_PREENTRENADA, "puntos_entrada"}


def buscar_usos_de_pesos_preentrenados(ruta_archivo: Path) -> list[str]:
    arbol = ast.parse(ruta_archivo.read_text(encoding="utf-8"))
    usos = [
        f"importa {modulo}"
        for modulo in obtener_modulos_importados(ruta_archivo)
        if es_importacion_prohibida(modulo, MODULOS_CON_PESOS_EXTERNOS)
    ]
    # tokenizers.Tokenizer.from_pretrained también descarga artefactos externos.
    usos.extend(
        f"llama from_pretrained en la línea {nodo.lineno}"
        for nodo in ast.walk(arbol)
        if isinstance(nodo, ast.Attribute) and nodo.attr == "from_pretrained"
    )
    return usos


def test_solo_la_referencia_preentrenada_carga_pesos_externos() -> None:
    violaciones = [
        f"{ruta.relative_to(RAIZ_PAQUETE)} {uso}"
        for ruta in RAIZ_PAQUETE.rglob("*.py")
        if ruta.relative_to(RAIZ_PAQUETE).parts[0] != PAQUETE_REFERENCIA_PREENTRENADA
        for uso in buscar_usos_de_pesos_preentrenados(ruta)
    ]

    assert not violaciones, "Uso de pesos preentrenados fuera de la referencia:\n" + "\n".join(
        violaciones
    )


def test_ramas_desde_cero_no_importan_la_referencia_preentrenada() -> None:
    modulo_referencia = f"verificador_noticias.{PAQUETE_REFERENCIA_PREENTRENADA}"
    violaciones = [
        f"{ruta.relative_to(RAIZ_PAQUETE)} importa {modulo}"
        for ruta in RAIZ_PAQUETE.rglob("*.py")
        if ruta.relative_to(RAIZ_PAQUETE).parts[0] not in PAQUETES_QUE_PUEDEN_IMPORTAR_REFERENCIA
        for modulo in obtener_modulos_importados(ruta)
        if es_importacion_prohibida(modulo, {modulo_referencia})
    ]

    assert not violaciones, "Dependencia indebida del modelo de referencia:\n" + "\n".join(
        violaciones
    )
