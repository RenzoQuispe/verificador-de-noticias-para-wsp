"""Línea de comandos del proyecto: `uv run verificador <comando>`.

Comandos de la Fase 2:
    descargar-datos         descarga los datasets públicos y verifica sus sumas SHA-256
    preparar-datos          limpia, deduplica y particiona los datasets
    entrenar-tokenizadores  entrena desde cero los tokenizadores de la Rama A y la Rama B
    entrenar-gatekeeper     construye el conjunto del Gatekeeper, lo entrena y lo evalúa

Comandos de la Fase 3:
    entrenar-lineas-base    TF-IDF + regresión logística y los controles de longitud y estilometría
    entrenar-rama-a         BiGRU con atención y estilometría, desde cero en español
    preentrenar-rama-b      preentrenamiento bilingüe propio (TLM + contrastiva + MLM)
    entrenar-rama-b         ajuste del clasificador: cero disparo (LIAR) o adaptación en español
    entrenar-referencia-xlmr  techo de referencia XLM-R (requiere el extra "referencia" y GPU)
    evaluar-comparacion     tabla comparativa, brechas de transferencia y gráficos
    diagnosticar-transferencia  separa la brecha de idioma de la brecha de dominio (Rama B)
    seleccionar-errores     20 casos de error para el análisis cualitativo del informe

Comandos de la Fase 4:
    verificar               verifica un texto de punta a punta (modelos, web, enlaces y caché)

Comandos de la Fase 5:
    api                     servidor del webhook de WhatsApp (FastAPI + uvicorn)
    trabajador              consume la cola, verifica y responde por WhatsApp
    demo                    demo web en Gradio (requiere el extra "demo")
    exportar-aprendizaje-activo  CSV con los análisis que los usuarios marcaron como errores
    depurar-datos           elimina análisis y cachés más antiguos que la retención configurada
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from verificador_noticias.configuracion.ajustes import Ajustes, obtener_ajustes
from verificador_noticias.configuracion.registro import configurar_registro
from verificador_noticias.dominio.puertos.registro_experimentos import (
    RegistroExperimentos,
    RegistroExperimentosNulo,
)
from verificador_noticias.entrenamiento.datos.cargadores import cargar_oraciones_monolingues
from verificador_noticias.entrenamiento.datos.fuentes import FUENTES_DISPONIBLES, descargar_fuentes
from verificador_noticias.entrenamiento.datos.preparacion import preparar_conjuntos
from verificador_noticias.entrenamiento.evaluacion.analisis_errores import (
    CONJUNTOS_ANALIZADOS,
    MODELOS_ANALIZADOS,
    extraer_textos,
    seleccionar_casos_error,
)
from verificador_noticias.entrenamiento.evaluacion.diagnostico_transferencia import (
    diagnosticar_transferencia,
)
from verificador_noticias.entrenamiento.evaluacion.informe import generar_informe_comparativo
from verificador_noticias.entrenamiento.evaluacion.predicciones import cargar_modelo_evaluado
from verificador_noticias.entrenamiento.experimentos import (
    cargar_conjuntos_espanol,
    ejecutar_ajuste_rama_b,
    ejecutar_modelo_sklearn,
    ejecutar_preentrenamiento_rama_b,
    ejecutar_rama_a,
)
from verificador_noticias.entrenamiento.gatekeeper import (
    FuentesGatekeeper,
    cargar_mensajes_reales,
    cargar_plantillas,
    construir_conjunto_gatekeeper,
    entrenar_gatekeeper,
)
from verificador_noticias.entrenamiento.reproducibilidad import fijar_semillas
from verificador_noticias.entrenamiento.tokenizadores import (
    entrenar_tokenizador_bpe,
    entrenar_tokenizador_unigram_compartido,
)
from verificador_noticias.inferencia.predictores import PredictorRamaB
from verificador_noticias.modelos.linea_base import (
    construir_pipeline_control_longitud,
    construir_pipeline_solo_estilometria,
    construir_pipeline_tfidf,
)
from verificador_noticias.procesamiento_texto.limpieza import limpiar_texto
from verificador_noticias.procesamiento_texto.tokenizacion import TokenizadorPropio

registrador = logging.getLogger("verificador_noticias.cli")


def _crear_registro_experimentos(ajustes: Ajustes, sin_mlflow: bool) -> RegistroExperimentos:
    if sin_mlflow:
        return RegistroExperimentosNulo()
    # Importación diferida: el resto de comandos no requiere el cliente de MLflow.
    from verificador_noticias.infraestructura.seguimiento.registro_mlflow import (
        RegistroExperimentosMlflow,
    )

    return RegistroExperimentosMlflow(
        ajustes.mlflow.uri_seguimiento, ajustes.mlflow.nombre_experimento
    )


def _rutas(ajustes: Ajustes) -> dict[str, Path]:
    datos = ajustes.aprendizaje.directorio_datos
    artefactos = ajustes.aprendizaje.directorio_artefactos
    return {
        "crudos": datos / "crudos",
        "procesados": datos / "procesados",
        "etiquetado": datos / "etiquetado",
        "tokenizadores": artefactos / "tokenizadores",
        "gatekeeper": artefactos / "gatekeeper",
        "modelos": artefactos / "modelos",
        "predicciones": artefactos / "predicciones",
        "evaluacion": artefactos / "evaluacion",
        "analisis": datos / "analisis",
    }


def comando_descargar_datos(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    descargar_fuentes(argumentos.fuentes, _rutas(ajustes)["crudos"])


def comando_preparar_datos(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    resumen = preparar_conjuntos(
        rutas["crudos"], rutas["procesados"], ajustes.aprendizaje.semilla_global
    )
    registrador.info("Preparación completada: %s", json.dumps(resumen, ensure_ascii=False))


def comando_entrenar_tokenizadores(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    semilla = ajustes.aprendizaje.semilla_global
    entrenamiento_espanol = pd.read_parquet(
        rutas["procesados"] / "espanol" / "entrenamiento.parquet"
    )
    tokenizador_rama_a = entrenar_tokenizador_bpe(
        entrenamiento_espanol["texto"].tolist(), semilla=semilla
    )
    tokenizador_rama_a.guardar(rutas["tokenizadores"] / "rama_a")

    entrenamiento_liar = pd.read_parquet(rutas["procesados"] / "liar" / "entrenamiento.parquet")
    paralelo = pd.read_parquet(rutas["procesados"] / "paralelo" / "news_commentary.parquet")
    tokenizador_rama_b = entrenar_tokenizador_unigram_compartido(
        {
            "en": [*entrenamiento_liar["texto"], *paralelo["texto_en"]],
            "es": paralelo["texto_es"].tolist(),
        },
        semilla=semilla,
    )
    tokenizador_rama_b.guardar(rutas["tokenizadores"] / "rama_b")
    registrador.info(
        "Tokenizadores guardados: Rama A con %d fichas, Rama B con %d fichas",
        tokenizador_rama_a.tamano_vocabulario,
        tokenizador_rama_b.tamano_vocabulario,
    )


def comando_entrenar_gatekeeper(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    semilla = ajustes.aprendizaje.semilla_global
    entrenamiento_espanol = pd.read_parquet(
        rutas["procesados"] / "espanol" / "entrenamiento.parquet"
    )
    paralelo = pd.read_parquet(rutas["procesados"] / "paralelo" / "news_commentary.parquet")
    fuentes = FuentesGatekeeper(
        titulares_corpus=list(
            zip(entrenamiento_espanol["id_registro"], entrenamiento_espanol["titular"], strict=True)
        ),
        cuerpos_corpus=list(
            zip(entrenamiento_espanol["id_registro"], entrenamiento_espanol["cuerpo"], strict=True)
        ),
        oraciones_news_commentary_es=paralelo["texto_es"].tolist(),
        oraciones_tatoeba_es=[
            limpiar_texto(oracion)
            for oracion in cargar_oraciones_monolingues(rutas["crudos"] / "tatoeba" / "tatoeba.es")
        ],
    )
    conjunto = construir_conjunto_gatekeeper(fuentes, cargar_plantillas(), semilla)
    mensajes_reales = cargar_mensajes_reales(rutas["etiquetado"] / "gatekeeper_mensajes_reales.csv")
    if mensajes_reales is None:
        registrador.warning(
            "Sin mensajes reales etiquetados: se evalúa solo con validación por grupos y control"
        )

    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    with registro.iniciar_ejecucion("gatekeeper"):
        resultado = entrenar_gatekeeper(conjunto, semilla, mensajes_reales)
        resultado.clasificador.guardar(rutas["gatekeeper"])
        registro.registrar_etiquetas({"componente": "gatekeeper", "fase": "2"})
        registro.registrar_parametros(resultado.parametros)
        registro.registrar_metricas(resultado.metricas)
        registro.registrar_artefactos(rutas["gatekeeper"])
    for nombre, valor in sorted(resultado.metricas.items()):
        registrador.info("%s = %.4f", nombre, valor)


MODELOS_SKLEARN = {
    "linea_base_tfidf": (
        "TF-IDF de unigramas y bigramas con regresión logística (línea base del informe)",
        construir_pipeline_tfidf,
    ),
    "control_longitud": (
        "Control de atajos: regresión logística sobre la longitud del texto",
        construir_pipeline_control_longitud,
    ),
    "control_estilometria": (
        "Control de atajos: regresión logística sobre los 16 rasgos estilométricos",
        construir_pipeline_solo_estilometria,
    ),
}


def comando_entrenar_lineas_base(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos = cargar_conjuntos_espanol(rutas["procesados"])
    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    for nombre, (descripcion, constructor) in MODELOS_SKLEARN.items():
        with registro.iniciar_ejecucion(nombre):
            registro.registrar_etiquetas(
                {"componente": nombre, "fase": "3", "familia": "linea_base"}
            )
            ejecutar_modelo_sklearn(
                nombre,
                descripcion,
                constructor,
                conjuntos,
                ajustes.aprendizaje.semilla_global,
                rutas["modelos"] / nombre,
                rutas["predicciones"],
                registro,
            )


def comando_entrenar_rama_a(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos = cargar_conjuntos_espanol(rutas["procesados"])
    tokenizador = TokenizadorPropio.cargar(rutas["tokenizadores"] / "rama_a")
    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    with registro.iniciar_ejecucion("rama_a_bigru"):
        registro.registrar_etiquetas(
            {"componente": "rama_a_bigru", "fase": "3", "familia": "rama_a"}
        )
        ejecutar_rama_a(
            conjuntos,
            tokenizador,
            ajustes.aprendizaje.semilla_global,
            rutas["modelos"] / "rama_a_bigru",
            rutas["predicciones"],
            registro,
        )


def _cargar_liar_y_paralelo(rutas: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    conjuntos_liar = {
        nombre: pd.read_parquet(rutas["procesados"] / "liar" / f"{nombre}.parquet")
        for nombre in ("entrenamiento", "validacion", "prueba")
    }
    pares = pd.read_parquet(rutas["procesados"] / "paralelo" / "news_commentary.parquet")
    return conjuntos_liar, pares


def comando_preentrenar_rama_b(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos_liar, pares = _cargar_liar_y_paralelo(rutas)
    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    with registro.iniciar_ejecucion("rama_b_preentrenamiento"):
        registro.registrar_etiquetas(
            {"componente": "rama_b_preentrenamiento", "fase": "3", "familia": "rama_b"}
        )
        resultado = ejecutar_preentrenamiento_rama_b(
            TokenizadorPropio.cargar(rutas["tokenizadores"] / "rama_b"),
            pares,
            conjuntos_liar["entrenamiento"]["texto"].tolist(),
            ajustes.aprendizaje.semilla_global,
            argumentos.pasos,
            rutas["modelos"] / "rama_b_codificador",
            registro,
        )
    registrador.info(
        "Preentrenamiento: %.3f s por paso, recuperación final %s",
        resultado.segundos_por_paso,
        resultado.metricas_recuperacion,
    )


def comando_entrenar_rama_b(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos_liar, pares = _cargar_liar_y_paralelo(rutas)
    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    for modo in argumentos.modos:
        with registro.iniciar_ejecucion(f"rama_b_{modo}"):
            registro.registrar_etiquetas(
                {"componente": f"rama_b_{modo}", "fase": "3", "familia": "rama_b"}
            )
            ejecutar_ajuste_rama_b(
                modo,
                TokenizadorPropio.cargar(rutas["tokenizadores"] / "rama_b"),
                rutas["modelos"] / "rama_b_codificador",
                cargar_conjuntos_espanol(rutas["procesados"]),
                conjuntos_liar,
                pares,
                ajustes.aprendizaje.semilla_global,
                rutas["modelos"],
                rutas["predicciones"],
                registro,
            )


def comando_entrenar_referencia_xlmr(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    # Importación diferida: transformers solo se instala con el extra "referencia".
    from verificador_noticias.referencia_preentrenada.xlmr import ejecutar_referencia_xlmr

    rutas = _rutas(ajustes)
    for modo in argumentos.modos:
        ejecutar_referencia_xlmr(
            modo, rutas["procesados"], rutas["predicciones"], ajustes.aprendizaje.semilla_global
        )


def comando_evaluar_comparacion(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    registro = _crear_registro_experimentos(ajustes, argumentos.sin_mlflow)
    with registro.iniciar_ejecucion("comparacion_modelos"):
        registro.registrar_etiquetas({"componente": "comparacion", "fase": "3"})
        resumen = generar_informe_comparativo(
            rutas["predicciones"], rutas["evaluacion"], ajustes.aprendizaje.semilla_global
        )
        registro.registrar_artefactos(rutas["evaluacion"])
    registrador.info("Informe comparativo en %s", rutas["evaluacion"])
    print(resumen)


def comando_seleccionar_errores(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos = cargar_conjuntos_espanol(rutas["procesados"])
    modelos = {}
    for nombre in MODELOS_ANALIZADOS:
        directorio = rutas["predicciones"] / nombre
        if not directorio.exists():
            registrador.warning("Sin predicciones de %s: se omite del análisis", nombre)
            continue
        modelos[nombre] = cargar_modelo_evaluado(directorio)
    seleccionados, con_texto = [], []
    for conjunto in CONJUNTOS_ANALIZADOS:
        predicciones = {
            nombre: (metadatos.umbral, tablas[conjunto])
            for nombre, (metadatos, tablas) in modelos.items()
        }
        casos = seleccionar_casos_error(
            predicciones, conjuntos[conjunto], argumentos.casos_por_tipo, argumentos.maximo_por_tema
        )
        casos.insert(0, "conjunto", conjunto)
        seleccionados.append(casos)
        con_texto.append(extraer_textos(casos, conjuntos[conjunto]))
    tabla = pd.concat(seleccionados, ignore_index=True)
    rutas["evaluacion"].mkdir(parents=True, exist_ok=True)
    tabla.to_csv(rutas["evaluacion"] / "casos_error.csv", index=False)
    # Los extractos de texto quedan en datos/ (no versionado): los datasets no se redistribuyen.
    rutas["analisis"].mkdir(parents=True, exist_ok=True)
    pd.concat(con_texto, ignore_index=True).to_csv(
        rutas["analisis"] / "casos_error_con_texto.csv", index=False
    )
    print(tabla.groupby(["conjunto", "tipo_error"]).size().to_string())


def comando_diagnosticar_transferencia(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    rutas = _rutas(ajustes)
    conjuntos_liar, pares = _cargar_liar_y_paralelo(rutas)
    predictor = PredictorRamaB.cargar(rutas["modelos"] / "rama_b_cero_disparo")
    resultado = diagnosticar_transferencia(
        predictor,
        pares,
        conjuntos_liar["prueba"],
        cargar_conjuntos_espanol(rutas["procesados"])["prueba_fakedes"],
        ajustes.aprendizaje.semilla_global,
    )
    rutas["evaluacion"].mkdir(parents=True, exist_ok=True)
    (rutas["evaluacion"] / "diagnostico_transferencia.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


async def _verificar_texto(
    ajustes: Ajustes, texto: str, con_red: bool, con_cache: bool
) -> tuple[str, dict[str, Any]]:
    # Importación diferida: la verificación carga modelos y clientes de red que el resto no usa.
    from verificador_noticias.infraestructura.persistencia.serializacion import (
        resultado_a_diccionario,
    )
    from verificador_noticias.puntos_entrada.cli.formato import formatear_resultado
    from verificador_noticias.puntos_entrada.ensamblaje import construir_verificador

    ensamblado = construir_verificador(ajustes, con_red=con_red, con_cache=con_cache)
    try:
        resultado = await ensamblado.verificador.verificar(texto)
    finally:
        await ensamblado.cerrar()
    return formatear_resultado(resultado), resultado_a_diccionario(resultado)


def comando_verificar(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    texto_formateado, diccionario = asyncio.run(
        _verificar_texto(
            ajustes, argumentos.texto, not argumentos.sin_red, not argumentos.sin_cache
        )
    )
    print(
        json.dumps(diccionario, indent=2, ensure_ascii=False)
        if argumentos.json
        else texto_formateado
    )


def comando_api(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    import uvicorn

    from verificador_noticias.puntos_entrada.api.aplicacion import crear_aplicacion

    # Solo en 127.0.0.1 por defecto: el acceso público pasa por el túnel HTTPS (ver docs).
    uvicorn.run(
        crear_aplicacion(ajustes), host=argumentos.host, port=argumentos.puerto, log_config=None
    )


def comando_trabajador(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    from verificador_noticias.puntos_entrada.trabajadores.trabajador import ejecutar_trabajador

    asyncio.run(ejecutar_trabajador(ajustes))


def comando_demo(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    from verificador_noticias.puntos_entrada.demo.aplicacion_gradio import construir_demo

    construir_demo(
        ajustes, con_red=not argumentos.sin_red, con_cache=not argumentos.sin_cache
    ).launch(server_name=argumentos.host, server_port=argumentos.puerto)


def comando_simulador(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    import uvicorn

    from verificador_noticias.puntos_entrada.demo.simulador_web import crear_aplicacion_simulador

    uvicorn.run(
        crear_aplicacion_simulador(ajustes),
        host=argumentos.host,
        port=argumentos.puerto,
        log_config=None,
    )


async def _con_repositorio_analisis(ajustes: Ajustes, accion: str) -> Any:
    from verificador_noticias.dominio.entidades.mensajeria import TipoRetroalimentacion
    from verificador_noticias.infraestructura.persistencia.repositorio_analisis import (
        RepositorioAnalisisPostgres,
    )
    from verificador_noticias.infraestructura.persistencia.sesion import (
        crear_fabrica_sesiones,
        crear_motor,
    )

    motor = crear_motor(ajustes.postgres)
    repositorio = RepositorioAnalisisPostgres(crear_fabrica_sesiones(motor))
    try:
        if accion == "exportar":
            return await repositorio.exportar_aprendizaje_activo(
                [TipoRetroalimentacion.ERROR_ANALISIS, TipoRetroalimentacion.FALTA_CONTEXTO]
            )
        limite = datetime.now(UTC) - timedelta(days=ajustes.privacidad.dias_retencion_mensajes)
        return await repositorio.depurar_anteriores_a(limite)
    finally:
        await motor.dispose()


def comando_exportar_aprendizaje_activo(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    filas = asyncio.run(_con_repositorio_analisis(ajustes, "exportar"))
    argumentos.salida.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(argumentos.salida, index=False)
    registrador.info("Exportados %d casos para reetiquetar en %s", len(filas), argumentos.salida)


def comando_depurar_datos(argumentos: argparse.Namespace, ajustes: Ajustes) -> None:
    eliminados = asyncio.run(_con_repositorio_analisis(ajustes, "depurar"))
    registrador.info(
        "Retención de %d días: eliminados %s",
        ajustes.privacidad.dias_retencion_mensajes,
        eliminados,
    )


def construir_analizador() -> argparse.ArgumentParser:
    analizador = argparse.ArgumentParser(
        prog="verificador", description="Herramientas de datos y entrenamiento del verificador."
    )
    subcomandos = analizador.add_subparsers(dest="comando", required=True)

    descargar = subcomandos.add_parser("descargar-datos", help="Descarga los datasets públicos")
    descargar.add_argument(
        "--fuentes", nargs="+", default=list(FUENTES_DISPONIBLES), choices=list(FUENTES_DISPONIBLES)
    )
    descargar.set_defaults(funcion=comando_descargar_datos)

    subcomandos.add_parser("preparar-datos", help="Limpia y particiona los datos").set_defaults(
        funcion=comando_preparar_datos
    )
    subcomandos.add_parser(
        "entrenar-tokenizadores", help="Entrena los tokenizadores desde cero"
    ).set_defaults(funcion=comando_entrenar_tokenizadores)

    gatekeeper = subcomandos.add_parser("entrenar-gatekeeper", help="Entrena el Gatekeeper")
    gatekeeper.add_argument("--sin-mlflow", action="store_true", help="No registrar en MLflow")
    gatekeeper.set_defaults(funcion=comando_entrenar_gatekeeper)

    for nombre_comando, funcion, ayuda in (
        ("entrenar-lineas-base", comando_entrenar_lineas_base, "Línea base TF-IDF y controles"),
        ("entrenar-rama-a", comando_entrenar_rama_a, "Rama A: BiGRU con atención"),
    ):
        subcomando = subcomandos.add_parser(nombre_comando, help=ayuda)
        subcomando.add_argument("--sin-mlflow", action="store_true", help="No registrar en MLflow")
        subcomando.set_defaults(funcion=funcion)

    preentrenar = subcomandos.add_parser("preentrenar-rama-b", help="Preentrenamiento bilingüe")
    preentrenar.add_argument("--pasos", type=int, default=3_000, help="Pasos de optimización")
    preentrenar.add_argument("--sin-mlflow", action="store_true", help="No registrar en MLflow")
    preentrenar.set_defaults(funcion=comando_preentrenar_rama_b)

    rama_b = subcomandos.add_parser("entrenar-rama-b", help="Ajuste del clasificador de la Rama B")
    rama_b.add_argument(
        "--modos",
        nargs="+",
        default=["cero_disparo", "espanol"],
        choices=["cero_disparo", "espanol"],
    )
    rama_b.add_argument("--sin-mlflow", action="store_true", help="No registrar en MLflow")
    rama_b.set_defaults(funcion=comando_entrenar_rama_b)

    referencia = subcomandos.add_parser("entrenar-referencia-xlmr", help="Techo XLM-R (Colab)")
    referencia.add_argument(
        "--modos",
        nargs="+",
        default=["espanol", "cero_disparo"],
        choices=["espanol", "cero_disparo"],
    )
    referencia.set_defaults(funcion=comando_entrenar_referencia_xlmr)

    comparacion = subcomandos.add_parser("evaluar-comparacion", help="Tabla comparativa y gráficos")
    comparacion.add_argument("--sin-mlflow", action="store_true", help="No registrar en MLflow")
    comparacion.set_defaults(funcion=comando_evaluar_comparacion)

    subcomandos.add_parser(
        "diagnosticar-transferencia", help="Brecha de idioma frente a brecha de dominio"
    ).set_defaults(funcion=comando_diagnosticar_transferencia)

    errores = subcomandos.add_parser(
        "seleccionar-errores", help="Casos de error para el análisis cualitativo"
    )
    errores.add_argument("--casos-por-tipo", type=int, default=5)
    errores.add_argument("--maximo-por-tema", type=int, default=2)
    errores.set_defaults(funcion=comando_seleccionar_errores)

    verificar = subcomandos.add_parser("verificar", help="Verifica un texto de punta a punta")
    verificar.add_argument("texto", help="Noticia, afirmación o cadena a verificar")
    verificar.add_argument("--sin-red", action="store_true", help="No buscar en internet")
    verificar.add_argument("--sin-cache", action="store_true", help="No usar PostgreSQL")
    verificar.add_argument("--json", action="store_true", help="Salida en JSON")
    verificar.set_defaults(funcion=comando_verificar)

    api = subcomandos.add_parser("api", help="Servidor del webhook de WhatsApp")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--puerto", type=int, default=8000)
    api.set_defaults(funcion=comando_api)

    subcomandos.add_parser(
        "trabajador", help="Consume la cola y responde por WhatsApp"
    ).set_defaults(funcion=comando_trabajador)

    demo = subcomandos.add_parser("demo", help="Demo web en Gradio")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--puerto", type=int, default=7860)
    demo.add_argument("--sin-red", action="store_true", help="No buscar en internet")
    demo.add_argument("--sin-cache", action="store_true", help="No usar PostgreSQL")
    demo.set_defaults(funcion=comando_demo)

    simulador = subcomandos.add_parser("simulador", help="Simulador web tipo WhatsApp")
    simulador.add_argument("--host", default="127.0.0.1")
    simulador.add_argument("--puerto", type=int, default=8080)
    simulador.set_defaults(funcion=comando_simulador)

    exportar = subcomandos.add_parser(
        "exportar-aprendizaje-activo", help="CSV de análisis marcados como error"
    )
    exportar.add_argument(
        "--salida", type=Path, default=Path("datos/etiquetado/aprendizaje_activo.csv")
    )
    exportar.set_defaults(funcion=comando_exportar_aprendizaje_activo)

    subcomandos.add_parser("depurar-datos", help="Aplica la política de retención").set_defaults(
        funcion=comando_depurar_datos
    )
    return analizador


def main(argumentos_linea: list[str] | None = None) -> int:
    argumentos = construir_analizador().parse_args(argumentos_linea)
    ajustes = obtener_ajustes()
    configurar_registro(ajustes.nivel_registro, ajustes.registro_formato_json)
    fijar_semillas(ajustes.aprendizaje.semilla_global)
    torch.set_num_threads(ajustes.aprendizaje.hilos_torch)
    argumentos.funcion(argumentos, ajustes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
