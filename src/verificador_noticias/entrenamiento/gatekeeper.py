"""Construcción del conjunto con supervisión distante, entrenamiento y evaluación del Gatekeeper.

Medidas contra atajos (el modelo debe aprender "contiene una afirmación verificable", no
"parece un titular" o "viene de tal corpus"):
1. Fuentes heterogéneas en ambas clases, incluidos negativos y positivos difíciles.
2. Balance de clases dentro de cada rango de longitud, para que la longitud no prediga la clase.
3. Las mismas perturbaciones de formato (minúsculas, sin tildes, emojis) en ambas clases.
4. Validación por grupos: plantillas, documentos y bloques de oraciones completos quedan de un
   solo lado, de modo que se mide la generalización a formulaciones nunca vistas.
"""

import logging
import random
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from verificador_noticias.entrenamiento.datos.cargadores import contar_palabras
from verificador_noticias.inferencia.gatekeeper import (
    UMBRAL_NO_VERIFICABLE_POR_DEFECTO,
    UMBRAL_VERIFICABLE_POR_DEFECTO,
    ClasificadorGatekeeper,
    DecisionGatekeeper,
)
from verificador_noticias.modelos.gatekeeper import construir_pipeline_gatekeeper
from verificador_noticias.procesamiento_texto.limpieza import (
    MARCADOR_NUMERO,
    limpiar_texto,
    quitar_tildes,
)

registrador = logging.getLogger(__name__)

ETIQUETA_VERIFICABLE = 1
ETIQUETA_NO_VERIFICABLE = 0
LIMITES_RANGOS_LONGITUD = (0, 4, 8, 15, 30, 60, 10_000)
VALORES_REGULARIZACION = (0.5, 1.0, 2.0, 4.0)
EMOJIS_PERTURBACION = ("😱", "😂", "🙏", "👀", "‼️", "😡", "🤔", "👍")
PROBABILIDAD_MINUSCULAS_SIN_TILDES = 0.3
PROBABILIDAD_EMOJIS = 0.15
ORACIONES_POR_BLOQUE_NEWS_COMMENTARY = 20
PATRON_NOMBRE_PROPIO_INTERNO = re.compile(r"\s[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+")
PATRON_RELLENO = re.compile(r"\{(\w+)\}")


@dataclass
class FuentesGatekeeper:
    """Textos de origen ya limpios. Los del corpus deben venir solo del split de entrenamiento."""

    titulares_corpus: list[tuple[str, str]] = field(default_factory=list)
    cuerpos_corpus: list[tuple[str, str]] = field(default_factory=list)
    oraciones_news_commentary_es: list[str] = field(default_factory=list)
    oraciones_tatoeba_es: list[str] = field(default_factory=list)


def _leer_recurso_yaml(nombre_archivo: str) -> dict[str, Any]:
    ruta = resources.files("verificador_noticias.entrenamiento").joinpath(
        f"recursos/{nombre_archivo}"
    )
    contenido: dict[str, Any] = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    return contenido


def cargar_plantillas() -> dict[str, Any]:
    return _leer_recurso_yaml("plantillas_gatekeeper.yaml")


def cargar_mensajes_control() -> tuple[list[str], list[int]]:
    datos = _leer_recurso_yaml("mensajes_control_gatekeeper.yaml")
    textos = [*datos["verificables"], *datos["no_verificables"]]
    etiquetas = [ETIQUETA_VERIFICABLE] * len(datos["verificables"]) + [
        ETIQUETA_NO_VERIFICABLE
    ] * len(datos["no_verificables"])
    return textos, etiquetas


def expandir_plantilla(
    plantilla: str, rellenos: dict[str, list[str]], generador: random.Random, cantidad: int
) -> list[str]:
    huecos = PATRON_RELLENO.findall(plantilla)
    if not huecos:
        return [plantilla]
    resultado: set[str] = set()
    for _ in range(cantidad * 4):
        if len(resultado) >= cantidad:
            break
        resultado.add(
            PATRON_RELLENO.sub(lambda hueco: generador.choice(rellenos[hueco.group(1)]), plantilla)
        )
    return sorted(resultado)


def _primera_oracion(cuerpo: str) -> str:
    return re.split(r"(?<=[.!?])\s+", cuerpo.strip(), maxsplit=1)[0]


def _primer_parrafo(cuerpo: str, minimo_palabras: int = 40, maximo_palabras: int = 90) -> str:
    palabras = cuerpo.split()
    return " ".join(palabras[:maximo_palabras]) if len(palabras) >= minimo_palabras else ""


def _parece_afirmacion(oracion: str) -> bool:
    """Heurística para quedarse con oraciones de News-Commentary que contienen hechos."""
    cantidad_palabras = len(oracion.split())
    tiene_hecho = MARCADOR_NUMERO in oracion or bool(PATRON_NOMBRE_PROPIO_INTERNO.search(oracion))
    return 8 <= cantidad_palabras <= 40 and tiene_hecho and oracion.rstrip().endswith(".")


def _perturbar_formato(texto: str, generador: random.Random) -> str:
    if generador.random() < PROBABILIDAD_MINUSCULAS_SIN_TILDES:
        texto = quitar_tildes(texto.lower())
    if generador.random() < PROBABILIDAD_EMOJIS:
        texto = (
            f"{texto} {''.join(generador.choices(EMOJIS_PERTURBACION, k=generador.randint(1, 3)))}"
        )
    return texto


def construir_conjunto_gatekeeper(
    fuentes: FuentesGatekeeper,
    plantillas: dict[str, Any],
    semilla: int,
    ejemplos_por_plantilla: int = 25,
    maximo_oraciones_tatoeba: int = 3_000,
    maximo_compuestos_tatoeba: int = 800,
    maximo_oraciones_news_commentary: int = 1_500,
) -> pd.DataFrame:
    generador = random.Random(semilla)
    filas: list[tuple[str, int, str, str]] = []

    def agregar(texto: str, etiqueta: int, origen: str, grupo: str) -> None:
        if texto.strip():
            filas.append((texto.strip(), etiqueta, origen, grupo))

    for identificador, titular in fuentes.titulares_corpus:
        agregar(titular, ETIQUETA_VERIFICABLE, "titular_corpus", f"corpus_{identificador}")
    for identificador, cuerpo in fuentes.cuerpos_corpus:
        agregar(
            _primera_oracion(cuerpo),
            ETIQUETA_VERIFICABLE,
            "oracion_corpus",
            f"corpus_{identificador}",
        )
        agregar(
            _primer_parrafo(cuerpo),
            ETIQUETA_VERIFICABLE,
            "parrafo_corpus",
            f"corpus_{identificador}",
        )

    afirmaciones = [
        (indice, oracion)
        for indice, oracion in enumerate(fuentes.oraciones_news_commentary_es)
        if _parece_afirmacion(oracion)
    ]
    for indice, oracion in generador.sample(
        afirmaciones, min(maximo_oraciones_news_commentary, len(afirmaciones))
    ):
        bloque = indice // ORACIONES_POR_BLOQUE_NEWS_COMMENTARY
        agregar(oracion, ETIQUETA_VERIFICABLE, "news_commentary", f"news_commentary_{bloque}")

    oraciones_tatoeba = generador.sample(
        fuentes.oraciones_tatoeba_es, len(fuentes.oraciones_tatoeba_es)
    )
    individuales = oraciones_tatoeba[:maximo_oraciones_tatoeba]
    # Los compuestos usan oraciones distintas de las individuales: ningún texto se comparte
    # entre grupos de validación y de entrenamiento.
    reserva_compuestos = oraciones_tatoeba[maximo_oraciones_tatoeba:]
    for indice, oracion in enumerate(individuales):
        agregar(oracion, ETIQUETA_NO_VERIFICABLE, "tatoeba", f"tatoeba_{indice}")
    posicion = 0
    for indice in range(maximo_compuestos_tatoeba):
        cantidad = generador.randint(2, 5)
        if posicion + cantidad > len(reserva_compuestos):
            break
        agregar(
            " ".join(reserva_compuestos[posicion : posicion + cantidad]),
            ETIQUETA_NO_VERIFICABLE,
            "tatoeba_compuesto",
            f"tatoeba_compuesto_{indice}",
        )
        posicion += cantidad

    categorias_plantillas = {
        "positivos_cadenas": ETIQUETA_VERIFICABLE,
        "positivos_afirmaciones_cortas": ETIQUETA_VERIFICABLE,
        "negativos_charla": ETIQUETA_NO_VERIFICABLE,
        "negativos_spam_comercial": ETIQUETA_NO_VERIFICABLE,
        "negativos_dificiles": ETIQUETA_NO_VERIFICABLE,
    }
    for categoria, etiqueta in categorias_plantillas.items():
        for indice, plantilla in enumerate(plantillas[categoria]):
            for texto in expandir_plantilla(
                plantilla, plantillas["rellenos"], generador, ejemplos_por_plantilla
            ):
                agregar(texto, etiqueta, categoria, f"{categoria}_{indice}")

    conjunto = pd.DataFrame(filas, columns=["texto", "etiqueta", "origen", "grupo"])
    conjunto["texto"] = [
        limpiar_texto(_perturbar_formato(texto, generador)) for texto in conjunto["texto"]
    ]
    conjunto = conjunto[conjunto["texto"].str.len() > 0].drop_duplicates(subset="texto")
    return balancear_por_longitud(conjunto, semilla)


def muestrear_ponderado_sin_reemplazo(
    pesos: np.ndarray, cantidad: int, generador: np.random.Generator
) -> np.ndarray:
    """Algoritmo de Efraimidis-Spirakis: conserva las `cantidad` claves u^(1/peso) mayores."""
    claves = np.log(generador.random(len(pesos))) / pesos
    return np.argsort(-claves, kind="stable")[:cantidad]


def balancear_por_longitud(conjunto: pd.DataFrame, semilla: int) -> pd.DataFrame:
    """Submuestrea la clase mayoritaria dentro de cada rango de longitud en palabras.

    La probabilidad de conservar un ejemplo es inversa a la frecuencia de su origen en el rango,
    para no perder los orígenes escasos (plantillas difíciles) frente a los abundantes (Tatoeba).
    """
    generador = np.random.default_rng(semilla)
    longitudes = contar_palabras(conjunto["texto"])
    rangos = pd.cut(longitudes, bins=list(LIMITES_RANGOS_LONGITUD), right=False)
    partes = []
    for _, grupo_rango in conjunto.groupby(rangos, observed=True):
        conteos = grupo_rango["etiqueta"].value_counts()
        if len(conteos) < 2:
            continue
        minimo = int(conteos.min())
        for etiqueta in conteos.index:
            clase = grupo_rango[grupo_rango["etiqueta"] == etiqueta]
            pesos = 1.0 / clase["origen"].map(clase["origen"].value_counts()).to_numpy()
            partes.append(clase.iloc[muestrear_ponderado_sin_reemplazo(pesos, minimo, generador)])
    balanceado: pd.DataFrame = (
        pd.concat(partes).sample(frac=1.0, random_state=semilla).reset_index(drop=True)
    )
    registrador.info(
        "Conjunto del Gatekeeper: %d ejemplos balanceados por longitud (%s)",
        len(balanceado),
        balanceado["origen"].value_counts().to_dict(),
    )
    return balanceado


def calcular_metricas(
    etiquetas: list[int] | np.ndarray | pd.Series,
    probabilidades: list[float] | np.ndarray,
    prefijo: str,
) -> dict[str, float]:
    """Métricas binarias con umbral 0.5 y cobertura de la zona de decisión con tres salidas."""
    etiquetas_arreglo = np.asarray(etiquetas)
    probabilidades_arreglo = np.asarray(probabilidades)
    predicciones = (probabilidades_arreglo >= 0.5).astype(int)
    decididos = (probabilidades_arreglo >= UMBRAL_VERIFICABLE_POR_DEFECTO) | (
        probabilidades_arreglo <= UMBRAL_NO_VERIFICABLE_POR_DEFECTO
    )
    exactitud_decididos = (
        float((predicciones[decididos] == etiquetas_arreglo[decididos]).mean())
        if decididos.any()
        else 0.0
    )
    return {
        f"{prefijo}_f1_macro": float(
            f1_score(etiquetas_arreglo, predicciones, average="macro", zero_division=0)
        ),
        f"{prefijo}_precision_verificable": float(
            precision_score(etiquetas_arreglo, predicciones, zero_division=0)
        ),
        f"{prefijo}_exhaustividad_verificable": float(
            recall_score(etiquetas_arreglo, predicciones, zero_division=0)
        ),
        f"{prefijo}_cobertura_sin_incierto": float(decididos.mean()),
        f"{prefijo}_exactitud_en_decididos": exactitud_decididos,
    }


def calcular_pesos_por_origen(conjunto: pd.DataFrame) -> np.ndarray:
    """Cada origen aporta el mismo peso total dentro de su clase, y ambas clases pesan igual."""
    pesos = np.zeros(len(conjunto), dtype=np.float64)
    for _, clase in conjunto.groupby("etiqueta"):
        frecuencia_origen = clase["origen"].map(clase["origen"].value_counts()).to_numpy()
        cantidad_origenes = clase["origen"].nunique()
        posiciones = conjunto.index.get_indexer(clase.index)
        pesos[posiciones] = 1.0 / (frecuencia_origen * cantidad_origenes)
    return pesos * len(conjunto) / pesos.sum()


def _ajustar(pipeline: Any, datos: pd.DataFrame) -> Any:
    from verificador_noticias.modelos.gatekeeper import NOMBRE_PASO_CLASIFICADOR

    return pipeline.fit(
        datos["texto"].tolist(),
        datos["etiqueta"].to_numpy(),
        **{f"{NOMBRE_PASO_CLASIFICADOR}__sample_weight": calcular_pesos_por_origen(datos)},
    )


def seleccionar_regularizacion(
    entrenamiento: pd.DataFrame, semilla: int, numero_pliegues_internos: int = 3
) -> float:
    """Validación cruzada interna por grupos; criterio: F1 macro ponderado por origen."""
    divisor = StratifiedGroupKFold(
        n_splits=numero_pliegues_internos, shuffle=True, random_state=semilla
    )
    pliegues = list(
        divisor.split(entrenamiento, entrenamiento["etiqueta"], groups=entrenamiento["grupo"])
    )
    mejor_regularizacion, mejor_f1 = VALORES_REGULARIZACION[0], -1.0
    for regularizacion in VALORES_REGULARIZACION:
        puntajes = []
        for indices_ajuste, indices_evaluacion in pliegues:
            ajuste = entrenamiento.iloc[indices_ajuste].reset_index(drop=True)
            evaluacion = entrenamiento.iloc[indices_evaluacion].reset_index(drop=True)
            pipeline = _ajustar(construir_pipeline_gatekeeper(semilla, regularizacion), ajuste)
            probabilidades = pipeline.predict_proba(evaluacion["texto"].tolist())[:, 1]
            puntajes.append(
                f1_score(
                    evaluacion["etiqueta"],
                    (probabilidades >= 0.5).astype(int),
                    average="macro",
                    sample_weight=calcular_pesos_por_origen(evaluacion),
                )
            )
        f1_promedio = float(np.mean(puntajes))
        registrador.info(
            "Gatekeeper C=%.2f: F1 macro ponderado por origen (validación interna) = %.4f",
            regularizacion,
            f1_promedio,
        )
        if f1_promedio > mejor_f1:
            mejor_regularizacion, mejor_f1 = regularizacion, f1_promedio
    return mejor_regularizacion


@dataclass(frozen=True)
class ResultadoEntrenamientoGatekeeper:
    clasificador: ClasificadorGatekeeper
    metricas: dict[str, float]
    parametros: dict[str, object]


def entrenar_gatekeeper(
    conjunto: pd.DataFrame, semilla: int, mensajes_reales: pd.DataFrame | None = None
) -> ResultadoEntrenamientoGatekeeper:
    divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    indices_entrenamiento, indices_validacion = next(
        divisor.split(conjunto, conjunto["etiqueta"], groups=conjunto["grupo"])
    )
    entrenamiento = conjunto.iloc[indices_entrenamiento].reset_index(drop=True)
    # El pliegue externo de validación no participa en la selección de hiperparámetros, para que
    # las métricas reportadas sean una estimación independiente.
    validacion = conjunto.iloc[indices_validacion].reset_index(drop=True)
    mejor_regularizacion = seleccionar_regularizacion(entrenamiento, semilla)

    pipeline_validado = _ajustar(
        construir_pipeline_gatekeeper(semilla, mejor_regularizacion), entrenamiento
    )
    metricas = calcular_metricas(
        validacion["etiqueta"],
        pipeline_validado.predict_proba(validacion["texto"].tolist())[:, 1],
        "validacion_grupos",
    )
    for origen, filas in validacion.groupby("origen"):
        probabilidades_origen = pipeline_validado.predict_proba(filas["texto"].tolist())[:, 1]
        predicciones = (probabilidades_origen >= 0.5).astype(int)
        metricas[f"validacion_exactitud_{origen}"] = float(
            (predicciones == filas["etiqueta"]).mean()
        )
        # Error crítico: decisión firme en la dirección equivocada (fuera de la zona "incierto").
        es_positivo = int(filas["etiqueta"].iloc[0]) == ETIQUETA_VERIFICABLE
        errores_criticos = (
            probabilidades_origen <= UMBRAL_NO_VERIFICABLE_POR_DEFECTO
            if es_positivo
            else probabilidades_origen >= UMBRAL_VERIFICABLE_POR_DEFECTO
        )
        metricas[f"validacion_error_critico_{origen}"] = float(errores_criticos.mean())

    # El modelo final se reentrena con todos los datos sintéticos usando la regularización elegida.
    pipeline_final = _ajustar(
        construir_pipeline_gatekeeper(semilla, mejor_regularizacion), conjunto
    )
    parametros: dict[str, object] = {
        "regularizacion_inversa": mejor_regularizacion,
        "ejemplos_entrenamiento": len(conjunto),
        "semilla": semilla,
    }
    clasificador = ClasificadorGatekeeper(pipeline_final, metadatos={"parametros": parametros})

    textos_control, etiquetas_control = cargar_mensajes_control()
    metricas.update(
        calcular_metricas(
            etiquetas_control, clasificador.probabilidades_verificable(textos_control), "control"
        )
    )
    if mensajes_reales is not None and not mensajes_reales.empty:
        metricas.update(
            calcular_metricas(
                mensajes_reales["etiqueta"],
                clasificador.probabilidades_verificable(mensajes_reales["texto"].tolist()),
                "mensajes_reales",
            )
        )
    clasificador.metadatos["metricas"] = metricas
    return ResultadoEntrenamientoGatekeeper(clasificador, metricas, parametros)


def cargar_mensajes_reales(ruta_csv: Path) -> pd.DataFrame | None:
    """Mensajes reales etiquetados por el equipo: columnas id, texto, etiqueta."""
    if not ruta_csv.exists():
        return None
    datos = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
    mapeo = {
        DecisionGatekeeper.VERIFICABLE.value: ETIQUETA_VERIFICABLE,
        DecisionGatekeeper.NO_VERIFICABLE.value: ETIQUETA_NO_VERIFICABLE,
    }
    etiquetas = datos["etiqueta"].str.strip().str.lower()
    desconocidas = set(etiquetas) - mapeo.keys()
    if desconocidas:
        raise ValueError(f"Etiquetas no válidas en {ruta_csv.name}: {sorted(desconocidas)}")
    return pd.DataFrame({"texto": datos["texto"], "etiqueta": etiquetas.map(mapeo).astype(int)})
