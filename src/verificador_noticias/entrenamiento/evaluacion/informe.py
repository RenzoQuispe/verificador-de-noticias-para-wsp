"""Informe comparativo: tablas (CSV y Markdown) y figuras para el informe final.

Figuras (fondo claro, pensadas para el documento impreso y las diapositivas):
    f1_por_modelo_<conjunto>.png       F1 macro con IC 95 % por bootstrap y la marca del control
                                       de longitud, que delimita cuánto explican los atajos
    confiabilidad_<conjunto>.png       diagrama de confiabilidad de los modelos principales
    matrices_confusion_<conjunto>.png  matrices de confusión en múltiplos pequeños
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from verificador_noticias.entrenamiento.evaluacion.comparacion import (
    calcular_brechas_transferencia,
    construir_tabla_comparativa,
)
from verificador_noticias.entrenamiento.evaluacion.metricas import (
    calcular_curva_confiabilidad,
)
from verificador_noticias.entrenamiento.evaluacion.predicciones import (
    cargar_modelo_evaluado,
)

# Tokens de la paleta de referencia validada (modo claro).
SUPERFICIE = "#fcfcfb"
TINTA_PRIMARIA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
REJILLA = "#e4e3df"
SERIE_PRINCIPAL = "#2a78d6"
SERIE_CONTROL = "#9a9893"
# Orden categórico fijo (validado: CVD ΔE 9.1 adyacente); cada modelo conserva siempre su color.
COLORES_MODELOS_PRINCIPALES = {
    "linea_base_tfidf": "#2a78d6",
    "rama_a_bigru": "#eb6834",
    "rama_b_cero_disparo": "#1baf7a",
    "xlmr_espanol": "#eda100",
}
MARCADORES_MODELOS_PRINCIPALES = {
    "linea_base_tfidf": "o",
    "rama_a_bigru": "s",
    "rama_b_cero_disparo": "^",
    "xlmr_espanol": "D",
}
NOMBRES_LEGIBLES = {
    "linea_base_tfidf": "TF-IDF + reg. logística",
    "control_longitud": "Control: solo longitud",
    "control_estilometria": "Control: solo estilometría",
    "rama_a_bigru": "Rama A: BiGRU + atención",
    "rama_b_cero_disparo": "Rama B: cero disparo (EN→ES)",
    "rama_b_cero_disparo_solo_titular": "Rama B: cero disparo, solo titular",
    "rama_b_espanol": "Rama B: adaptación en español",
    "xlmr_espanol": "XLM-R: ajuste en español",
    "xlmr_cero_disparo": "XLM-R: cero disparo (EN→ES)",
}
NOMBRES_CONJUNTOS = {
    "prueba_interna": "Prueba interna (corpus 2018)",
    "prueba_fakedes": "FakeDeS 2021 (fuera de dominio)",
    "prueba_peru": "Casos Perú",
}
COLUMNAS_RESUMEN = [
    "modelo",
    "f1_macro",
    "f1_macro_ic95_inferior",
    "f1_macro_ic95_superior",
    "f1_falsa",
    "f1_veridica",
    "roc_auc",
    "ece",
    "latencia_p50_ms",
]


def _estilo_ejes(ejes: Axes) -> None:
    ejes.set_facecolor(SUPERFICIE)
    for lado in ("top", "right"):
        ejes.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ejes.spines[lado].set_color(REJILLA)
    ejes.tick_params(colors=TINTA_SECUNDARIA, labelsize=9)
    ejes.grid(color=REJILLA, linewidth=0.8)
    ejes.set_axisbelow(True)


def graficar_f1_por_modelo(tabla: pd.DataFrame, conjunto: str, ruta: Path) -> None:
    datos = tabla[tabla["conjunto"] == conjunto].sort_values("f1_macro")
    if datos.empty:
        return
    figura, ejes = plt.subplots(figsize=(7.5, 0.45 * len(datos) + 1.4), facecolor=SUPERFICIE)
    _estilo_ejes(ejes)
    ejes.grid(axis="y", visible=False)
    posiciones = np.arange(len(datos))
    es_control = datos["familia"].eq("linea_base") & datos["modelo"].str.startswith("control")
    colores = np.where(es_control, SERIE_CONTROL, SERIE_PRINCIPAL)
    errores = np.vstack(
        [
            datos["f1_macro"] - datos["f1_macro_ic95_inferior"],
            datos["f1_macro_ic95_superior"] - datos["f1_macro"],
        ]
    )
    for posicion, (_, fila), color, error_inferior, error_superior in zip(
        posiciones, datos.iterrows(), colores, errores[0], errores[1], strict=True
    ):
        ejes.errorbar(
            fila["f1_macro"],
            posicion,
            xerr=[[error_inferior], [error_superior]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2,
            capsize=0,
            markersize=8,
            markeredgecolor=SUPERFICIE,
            markeredgewidth=2,
        )
        ejes.annotate(
            f"{fila['f1_macro']:.3f}",
            (fila["f1_macro_ic95_superior"], posicion),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TINTA_SECUNDARIA,
        )
    control = datos[datos["modelo"] == "control_longitud"]
    if not control.empty:
        valor_control = float(control["f1_macro"].iloc[0])
        ejes.axvline(valor_control, color=SERIE_CONTROL, linewidth=1.2, linestyle=(0, (4, 3)))
        ejes.annotate(
            "nivel del control de longitud",
            xy=(valor_control, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(5, -2),
            textcoords="offset points",
            fontsize=8,
            color=TINTA_SECUNDARIA,
            va="top",
        )
    ejes.set_yticks(
        posiciones, [NOMBRES_LEGIBLES.get(m, m) for m in datos["modelo"]], color=TINTA_PRIMARIA
    )
    ejes.set_xlim(0.3, 1.0)
    # Franja libre sobre la última fila para la etiqueta de la línea de control.
    ejes.set_ylim(-0.6, len(datos) - 0.05)
    ejes.set_xlabel("F1 macro (IC 95 % por bootstrap)", color=TINTA_SECUNDARIA, fontsize=9)
    ejes.set_title(
        f"F1 macro por modelo\n{NOMBRES_CONJUNTOS.get(conjunto, conjunto)}",
        loc="left",
        color=TINTA_PRIMARIA,
        fontsize=11,
        fontweight="bold",
    )
    figura.tight_layout()
    figura.savefig(ruta, dpi=200, facecolor=SUPERFICIE)
    plt.close(figura)


def graficar_confiabilidad(directorio_predicciones: Path, conjunto: str, ruta: Path) -> None:
    figura, ejes = plt.subplots(figsize=(5.6, 5.0), facecolor=SUPERFICIE)
    _estilo_ejes(ejes)
    ejes.plot([0.5, 1.0], [0.5, 1.0], color=SERIE_CONTROL, linewidth=1.2, linestyle=(0, (4, 3)))
    ejes.annotate(
        "calibración perfecta", (0.84, 0.80), fontsize=8, color=TINTA_SECUNDARIA, rotation=38
    )
    hay_series = False
    for modelo, color in COLORES_MODELOS_PRINCIPALES.items():
        directorio_modelo = directorio_predicciones / modelo
        if not (directorio_modelo / f"{conjunto}.parquet").exists():
            continue
        _, predicciones = cargar_modelo_evaluado(directorio_modelo)
        tabla = predicciones[conjunto]
        puntos = calcular_curva_confiabilidad(tabla["etiqueta"], tabla["probabilidad_falsa"])
        confianzas = [punto["confianza_media"] for punto in puntos]
        exactitudes = [punto["exactitud"] for punto in puntos]
        ejes.plot(
            confianzas,
            exactitudes,
            color=color,
            linewidth=2,
            marker=MARCADORES_MODELOS_PRINCIPALES[modelo],
            markersize=7,
            markeredgecolor=SUPERFICIE,
            markeredgewidth=1.5,
            label=NOMBRES_LEGIBLES[modelo],
        )
        hay_series = True
    if not hay_series:
        plt.close(figura)
        return
    ejes.set_xlim(0.5, 1.0)
    ejes.set_ylim(0.2, 1.02)
    ejes.set_xlabel("Confianza media del intervalo", color=TINTA_SECUNDARIA, fontsize=9)
    ejes.set_ylabel("Exactitud observada", color=TINTA_SECUNDARIA, fontsize=9)
    ejes.set_title(
        f"Diagrama de confiabilidad\n{NOMBRES_CONJUNTOS.get(conjunto, conjunto)}",
        loc="left",
        color=TINTA_PRIMARIA,
        fontsize=11,
        fontweight="bold",
    )
    leyenda = ejes.legend(frameon=False, fontsize=8.5, loc="lower right")
    for texto in leyenda.get_texts():
        texto.set_color(TINTA_PRIMARIA)
    figura.tight_layout()
    figura.savefig(ruta, dpi=200, facecolor=SUPERFICIE)
    plt.close(figura)


def graficar_matrices_confusion(tabla: pd.DataFrame, conjunto: str, ruta: Path) -> None:
    datos = tabla[(tabla["conjunto"] == conjunto) & ~tabla["modelo"].str.startswith("control")]
    if datos.empty:
        return
    columnas = min(4, len(datos))
    filas = int(np.ceil(len(datos) / columnas))
    figura, ejes_matriz = plt.subplots(
        filas,
        columnas,
        figsize=(2.6 * columnas, 2.6 * filas + 0.6),
        facecolor=SUPERFICIE,
        squeeze=False,
    )
    mapa = matplotlib.colors.LinearSegmentedColormap.from_list(
        "azul_secuencial", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95"]
    )
    for ejes, (_, fila) in zip(ejes_matriz.ravel(), datos.iterrows(), strict=False):
        matriz = np.asarray(fila["matriz_confusion"], dtype=float)
        proporciones = matriz / matriz.sum(axis=1, keepdims=True).clip(min=1)
        ejes.imshow(proporciones, cmap=mapa, vmin=0, vmax=1)
        for real in range(2):
            for predicha in range(2):
                ejes.text(
                    predicha,
                    real,
                    f"{int(matriz[real, predicha])}\n({proporciones[real, predicha]:.0%})",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#ffffff" if proporciones[real, predicha] > 0.55 else TINTA_PRIMARIA,
                )
        ejes.set_xticks([0, 1], ["verídica", "falsa"], fontsize=8, color=TINTA_SECUNDARIA)
        ejes.set_yticks([0, 1], ["verídica", "falsa"], fontsize=8, color=TINTA_SECUNDARIA)
        ejes.set_title(
            NOMBRES_LEGIBLES.get(fila["modelo"], fila["modelo"]), fontsize=8.5, color=TINTA_PRIMARIA
        )
        for lado in ejes.spines.values():
            lado.set_visible(False)
    for ejes in ejes_matriz.ravel()[len(datos) :]:
        ejes.axis("off")
    figura.suptitle(
        f"Matrices de confusión: {NOMBRES_CONJUNTOS.get(conjunto, conjunto)}\n"
        "filas: clase real · columnas: clase predicha",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TINTA_PRIMARIA,
        fontweight="bold",
    )
    figura.tight_layout()
    figura.savefig(ruta, dpi=200, facecolor=SUPERFICIE)
    plt.close(figura)


def _tabla_markdown(datos: pd.DataFrame) -> str:
    encabezado = "| " + " | ".join(datos.columns) + " |"
    separador = "| " + " | ".join("---" for _ in datos.columns) + " |"
    filas = [
        "| "
        + " | ".join(f"{valor:.3f}" if isinstance(valor, float) else str(valor) for valor in fila)
        + " |"
        for fila in datos.itertuples(index=False)
    ]
    return "\n".join([encabezado, separador, *filas])


def generar_informe_comparativo(
    directorio_predicciones: Path, directorio_salida: Path, semilla: int
) -> str:
    directorio_salida.mkdir(parents=True, exist_ok=True)
    tabla = construir_tabla_comparativa(directorio_predicciones, semilla)
    brechas = calcular_brechas_transferencia(tabla)
    tabla.to_csv(directorio_salida / "tabla_comparativa.csv", index=False)
    brechas.to_csv(directorio_salida / "brechas_transferencia.csv", index=False)

    secciones = ["# Comparación de modelos\n"]
    for conjunto in [c for c in NOMBRES_CONJUNTOS if c in set(tabla["conjunto"])]:
        graficar_f1_por_modelo(tabla, conjunto, directorio_salida / f"f1_por_modelo_{conjunto}.png")
        graficar_confiabilidad(
            directorio_predicciones, conjunto, directorio_salida / f"confiabilidad_{conjunto}.png"
        )
        graficar_matrices_confusion(
            tabla, conjunto, directorio_salida / f"matrices_confusion_{conjunto}.png"
        )
        resumen = tabla[tabla["conjunto"] == conjunto].sort_values("f1_macro", ascending=False)[
            COLUMNAS_RESUMEN
        ]
        secciones += [f"## {NOMBRES_CONJUNTOS[conjunto]}\n", _tabla_markdown(resumen), ""]
    if not brechas.empty:
        secciones += [
            "## Brecha de transferencia (adaptación en español − cero disparo)\n",
            _tabla_markdown(brechas),
            "",
        ]
    texto = "\n".join(secciones)
    (directorio_salida / "resumen.md").write_text(texto, encoding="utf-8")
    return texto
