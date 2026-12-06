"""Orquestación de experimentos: entrenar, guardar artefactos, predecir y registrar.

Cada experimento termina escribiendo sus predicciones en el formato común, de modo que la tabla
comparativa se construye siempre con el mismo código para todos los modelos.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from verificador_noticias.dominio.puertos.registro_experimentos import (
    RegistroExperimentos,
    RegistroExperimentosNulo,
)
from verificador_noticias.entrenamiento.evaluacion.latencia import medir_latencia
from verificador_noticias.entrenamiento.evaluacion.metricas import (
    calcular_metricas_clasificacion,
    elegir_umbral_por_f1,
    f1_macro,
)
from verificador_noticias.entrenamiento.evaluacion.predicciones import (
    MetadatosModelo,
    guardar_metadatos_modelo,
    guardar_predicciones,
)
from verificador_noticias.entrenamiento.rama_a import CANDIDATAS_RAMA_A, entrenar_rama_a
from verificador_noticias.entrenamiento.rama_b import (
    ConfiguracionPreentrenamiento,
    ResultadoPreentrenamiento,
    ajustar_clasificador_rama_b,
    extraer_solo_titular,
    preentrenar_codificador_bilingue,
)
from verificador_noticias.inferencia.predictores import (
    NOMBRE_CONFIGURACION,
    PredictorLineaBase,
    guardar_artefacto_neuronal,
)
from verificador_noticias.modelos.rama_b import ConfiguracionRamaB
from verificador_noticias.procesamiento_texto.tokenizacion import TokenizadorPropio

registrador = logging.getLogger(__name__)

CONJUNTOS_ESPANOL = (
    "entrenamiento",
    "validacion",
    "prueba_interna",
    "prueba_fakedes",
    "prueba_peru",
)
CONJUNTOS_EVALUADOS = ("validacion", "prueba_interna", "prueba_fakedes", "prueba_peru")
METRICAS_REGISTRADAS = ("f1_macro", "f1_falsa", "f1_veridica", "roc_auc", "ece", "exactitud")
VALORES_REGULARIZACION_LINEA_BASE = (0.25, 1.0, 4.0, 16.0)
# Las declaraciones de LIAR caben en 64 fichas; las noticias usan titular e inicio en 128.
LONGITUD_ENTRADA_LIAR = 64
LONGITUD_ENTRADA_NOTICIAS = 128
FuncionPrediccion = Callable[[list[str]], npt.NDArray[np.float64]]


def cargar_conjuntos_espanol(directorio_procesados: Path) -> dict[str, pd.DataFrame]:
    conjuntos = {}
    for nombre in CONJUNTOS_ESPANOL:
        ruta = directorio_procesados / "espanol" / f"{nombre}.parquet"
        if ruta.exists():
            conjuntos[nombre] = pd.read_parquet(ruta)
    return conjuntos


def evaluar_y_guardar(
    metadatos: MetadatosModelo,
    conjuntos: dict[str, pd.DataFrame],
    funcion_prediccion: FuncionPrediccion,
    directorio_predicciones: Path,
    registro: RegistroExperimentos,
    columna_texto: str = "texto",
) -> dict[str, dict[str, Any]]:
    """Predice cada conjunto, guarda predicciones y registra las métricas principales."""
    directorio_modelo = directorio_predicciones / metadatos.nombre
    # Se retiran predicciones de ejecuciones anteriores para que la comparación no mezcle versiones.
    for archivo_previo in directorio_modelo.glob("*.parquet"):
        archivo_previo.unlink()
    resultados = {}
    for nombre_conjunto, datos in conjuntos.items():
        probabilidades = funcion_prediccion(datos[columna_texto].tolist())
        guardar_predicciones(
            directorio_modelo,
            nombre_conjunto,
            datos["id_registro"].tolist(),
            datos["etiqueta"].to_numpy(),
            probabilidades,
        )
        metricas = calcular_metricas_clasificacion(
            datos["etiqueta"].to_numpy(), probabilidades, metadatos.umbral
        )
        resultados[nombre_conjunto] = metricas
        registro.registrar_metricas(
            {f"{nombre_conjunto}_{clave}": metricas[clave] for clave in METRICAS_REGISTRADAS}
        )
        registrador.info(
            "%s en %s: F1 macro %.4f, ROC-AUC %.4f, ECE %.4f",
            metadatos.nombre,
            nombre_conjunto,
            metricas["f1_macro"],
            metricas["roc_auc"],
            metricas["ece"],
        )
    if "prueba_fakedes" in conjuntos:
        metadatos.latencia = medir_latencia(
            funcion_prediccion, conjuntos["prueba_fakedes"][columna_texto].tolist()
        )
        registro.registrar_metricas(
            {f"latencia_{clave}": valor for clave, valor in metadatos.latencia.items()}
        )
    guardar_metadatos_modelo(directorio_modelo, metadatos)
    return resultados


def ejecutar_modelo_sklearn(
    nombre: str,
    descripcion: str,
    constructor: Callable[[float, int], Any],
    conjuntos: dict[str, pd.DataFrame],
    semilla: int,
    directorio_artefactos_modelo: Path,
    directorio_predicciones: Path,
    registro: RegistroExperimentos,
) -> dict[str, dict[str, Any]]:
    """Selecciona C y umbral con la validación; el modelo se ajusta solo con entrenamiento."""
    entrenamiento, validacion = conjuntos["entrenamiento"], conjuntos["validacion"]
    # C y umbral se eligen conjuntamente: cada C se juzga con su propio mejor umbral de validación.
    mejor_pipeline, mejor_f1, mejor_regularizacion, umbral = None, -1.0, 0.0, 0.5
    etiquetas_validacion = validacion["etiqueta"].to_numpy()
    for regularizacion in VALORES_REGULARIZACION_LINEA_BASE:
        pipeline = constructor(regularizacion, semilla).fit(
            entrenamiento["texto"].tolist(), entrenamiento["etiqueta"].to_numpy()
        )
        probabilidades = pipeline.predict_proba(validacion["texto"].tolist())[:, 1]
        umbral_candidato = elegir_umbral_por_f1(etiquetas_validacion, probabilidades)
        f1 = f1_macro(etiquetas_validacion, probabilidades, umbral_candidato)
        if f1 > mejor_f1:
            mejor_pipeline, mejor_f1 = pipeline, f1
            mejor_regularizacion, umbral = regularizacion, umbral_candidato
    if mejor_pipeline is None:
        raise RuntimeError("No se pudo ajustar ningún modelo de la línea base.")
    predictor = PredictorLineaBase(mejor_pipeline, umbral)
    predictor.guardar(
        directorio_artefactos_modelo,
        {"nombre": nombre, "regularizacion_inversa": mejor_regularizacion},
    )
    registro.registrar_parametros(
        {"regularizacion_inversa": mejor_regularizacion, "umbral": umbral}
    )
    metadatos = MetadatosModelo(
        nombre=nombre,
        familia="linea_base",
        idioma_entrenamiento="es",
        umbral=umbral,
        descripcion=descripcion,
        parametros={"regularizacion_inversa": mejor_regularizacion},
    )
    evaluados = {
        nombre_conjunto: conjuntos[nombre_conjunto]
        for nombre_conjunto in CONJUNTOS_EVALUADOS
        if nombre_conjunto in conjuntos
    }
    return evaluar_y_guardar(
        metadatos, evaluados, predictor.predecir, directorio_predicciones, registro
    )


def ejecutar_rama_a(
    conjuntos: dict[str, pd.DataFrame],
    tokenizador: TokenizadorPropio,
    semilla: int,
    directorio_artefactos_modelo: Path,
    directorio_predicciones: Path,
    registro: RegistroExperimentos,
) -> dict[str, dict[str, Any]]:
    resultados_candidatas = {}
    for nombre_candidata, (
        ajustes_modelo,
        configuracion_entrenamiento,
    ) in CANDIDATAS_RAMA_A.items():
        registrador.info("Rama A, candidata %s", nombre_candidata)
        resultados_candidatas[nombre_candidata] = entrenar_rama_a(
            conjuntos["entrenamiento"],
            conjuntos["validacion"],
            tokenizador,
            semilla,
            RegistroExperimentosNulo(),
            configuracion_entrenamiento,
            ajustes_modelo,
        )
        registro.registrar_metricas(
            {
                f"candidata_{nombre_candidata}_perdida_validacion": resultados_candidatas[
                    nombre_candidata
                ].entrenamiento.mejor_perdida_validacion
            }
        )
    candidata_elegida = min(
        resultados_candidatas,
        key=lambda nombre: resultados_candidatas[nombre].entrenamiento.mejor_perdida_validacion,
    )
    registrador.info("Rama A: candidata elegida por pérdida de validación: %s", candidata_elegida)
    registro.registrar_parametros({"candidata_elegida": candidata_elegida})
    resultado = resultados_candidatas[candidata_elegida]
    predictor = resultado.predictor
    guardar_artefacto_neuronal(
        directorio_artefactos_modelo,
        predictor.modelo,
        tokenizador,
        {
            "tipo": "rama_a",
            "configuracion_modelo": predictor.modelo.configuracion.como_diccionario(),
            "normalizador_estilometria": predictor.normalizador.como_diccionario(),
            "umbral": predictor.umbral,
            "mejor_epoca": resultado.entrenamiento.mejor_epoca,
            "semilla": semilla,
        },
    )
    registro.registrar_parametros(
        {"umbral": predictor.umbral, "mejor_epoca": resultado.entrenamiento.mejor_epoca}
    )
    metadatos = MetadatosModelo(
        nombre="rama_a_bigru",
        familia="rama_a",
        idioma_entrenamiento="es",
        umbral=predictor.umbral,
        descripcion="BiGRU con atención y estilometría, desde cero en español",
        parametros={"mejor_epoca": resultado.entrenamiento.mejor_epoca},
    )
    evaluados = {
        nombre_conjunto: conjuntos[nombre_conjunto]
        for nombre_conjunto in CONJUNTOS_EVALUADOS
        if nombre_conjunto in conjuntos
    }
    return evaluar_y_guardar(
        metadatos, evaluados, predictor.predecir, directorio_predicciones, registro
    )


NOMBRE_ESTADO_CODIFICADOR = "codificador.pt"


def ejecutar_preentrenamiento_rama_b(
    tokenizador: TokenizadorPropio,
    pares: pd.DataFrame,
    textos_monolingues_ingles: list[str],
    semilla: int,
    pasos: int,
    directorio_codificador: Path,
    registro: RegistroExperimentos,
) -> ResultadoPreentrenamiento:
    configuracion_modelo = ConfiguracionRamaB(tamano_vocabulario=tokenizador.tamano_vocabulario)
    resultado = preentrenar_codificador_bilingue(
        tokenizador,
        pares,
        textos_monolingues_ingles,
        configuracion_modelo,
        ConfiguracionPreentrenamiento(pasos=pasos),
        semilla,
        registro,
    )
    directorio_codificador.mkdir(parents=True, exist_ok=True)
    torch.save(
        resultado.codificador.state_dict(), directorio_codificador / NOMBRE_ESTADO_CODIFICADOR
    )
    (directorio_codificador / NOMBRE_CONFIGURACION).write_text(
        json.dumps(
            {
                "configuracion_modelo": configuracion_modelo.como_diccionario(),
                "metricas_recuperacion": resultado.metricas_recuperacion,
                "segundos_por_paso": resultado.segundos_por_paso,
                "pasos": pasos,
                "semilla": semilla,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    registro.registrar_metricas(
        {f"final_{k}": v for k, v in resultado.metricas_recuperacion.items()}
    )
    registro.registrar_metricas({"segundos_por_paso": resultado.segundos_por_paso})
    return resultado


def ejecutar_ajuste_rama_b(
    modo: str,
    tokenizador: TokenizadorPropio,
    directorio_codificador: Path,
    conjuntos_espanol: dict[str, pd.DataFrame],
    conjuntos_liar: dict[str, pd.DataFrame],
    pares: pd.DataFrame,
    semilla: int,
    directorio_artefactos_modelos: Path,
    directorio_predicciones: Path,
    registro: RegistroExperimentos,
) -> dict[str, dict[str, Any]]:
    """modo "cero_disparo": ajuste con LIAR; modo "espanol": adaptación supervisada en español."""
    configuracion_guardada = json.loads(
        (directorio_codificador / NOMBRE_CONFIGURACION).read_text(encoding="utf-8")
    )
    configuracion_modelo = ConfiguracionRamaB(**configuracion_guardada["configuracion_modelo"])
    estado = torch.load(
        directorio_codificador / NOMBRE_ESTADO_CODIFICADOR, map_location="cpu", weights_only=True
    )
    if modo == "cero_disparo":
        entrenamiento, validacion = conjuntos_liar["entrenamiento"], conjuntos_liar["validacion"]
        longitud_entrenamiento, idioma = LONGITUD_ENTRADA_LIAR, "en"
        descripcion = (
            "Transformer desde cero, ajustado con LIAR (inglés), evaluado sin datos españoles"
        )
    elif modo == "espanol":
        entrenamiento, validacion = (
            conjuntos_espanol["entrenamiento"],
            conjuntos_espanol["validacion"],
        )
        longitud_entrenamiento, idioma = LONGITUD_ENTRADA_NOTICIAS, "es"
        descripcion = "Transformer desde cero, adaptación supervisada con el train en español"
    else:
        raise ValueError(f"Modo de ajuste desconocido: {modo}")

    resultado = ajustar_clasificador_rama_b(
        estado,
        configuracion_modelo,
        tokenizador,
        entrenamiento,
        validacion,
        longitud_entrenamiento,
        LONGITUD_ENTRADA_NOTICIAS,
        pares,
        semilla,
        registro,
    )
    predictor = resultado.predictor
    nombre = f"rama_b_{modo}"
    guardar_artefacto_neuronal(
        directorio_artefactos_modelos / nombre,
        predictor.modelo,
        tokenizador,
        {
            "tipo": "rama_b",
            "configuracion_modelo": configuracion_modelo.como_diccionario(),
            "longitud_entrada": predictor.longitud_entrada,
            "umbral": predictor.umbral,
            "mejor_epoca": resultado.entrenamiento.mejor_epoca,
            "modo": modo,
            "semilla": semilla,
        },
    )
    registro.registrar_parametros(
        {"umbral": predictor.umbral, "mejor_epoca": resultado.entrenamiento.mejor_epoca}
    )
    evaluados = {
        nombre_conjunto: conjuntos_espanol[nombre_conjunto]
        for nombre_conjunto in CONJUNTOS_EVALUADOS
        if nombre_conjunto in conjuntos_espanol
    }
    if modo == "cero_disparo":
        evaluados |= {
            "liar_validacion": conjuntos_liar["validacion"],
            "liar_prueba": conjuntos_liar["prueba"],
        }
    metadatos = MetadatosModelo(
        nombre=nombre,
        familia="rama_b",
        idioma_entrenamiento=idioma,
        umbral=predictor.umbral,
        descripcion=descripcion,
        parametros={"mejor_epoca": resultado.entrenamiento.mejor_epoca},
    )
    resultados = evaluar_y_guardar(
        metadatos, evaluados, predictor.predecir, directorio_predicciones, registro
    )

    if modo == "cero_disparo":
        # Variante de entrada predefinida, reportada sin elegir con datos españoles.
        variantes = {
            nombre_conjunto: datos.assign(texto_solo_titular=extraer_solo_titular(datos))
            for nombre_conjunto, datos in evaluados.items()
            if datos["idioma"].iloc[0] == "es"
        }
        metadatos_variante = MetadatosModelo(
            nombre=f"{nombre}_solo_titular",
            familia="rama_b",
            idioma_entrenamiento=idioma,
            umbral=predictor.umbral,
            descripcion=f"{descripcion}; entrada: solo titular",
        )
        evaluar_y_guardar(
            metadatos_variante,
            variantes,
            predictor.predecir,
            directorio_predicciones,
            RegistroExperimentosNulo(),
            columna_texto="texto_solo_titular",
        )
    return resultados
