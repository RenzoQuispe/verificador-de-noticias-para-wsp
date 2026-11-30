import pandas as pd
import pytest

from verificador_noticias.entrenamiento.datos.particiones import (
    agrupar_casi_duplicados,
    calcular_huella_texto,
    dividir_estratificado_por_grupos,
    filtrar_coincidencias_con_referencia,
)


def crear_datos_sinteticos(cantidad: int = 200) -> pd.DataFrame:
    temas = ["politica", "salud", "deporte", "ciencia"]
    textos = [
        f"Noticia número {indice} sobre {temas[indice % 4]}: "
        + " ".join(f"palabra{indice}_{j}" for j in range(30))
        for indice in range(cantidad)
    ]
    # Dos copias casi idénticas que deben quedar siempre en el mismo conjunto.
    textos[1] = textos[0] + " fin."
    return pd.DataFrame(
        {
            "texto": textos,
            "etiqueta": [indice % 2 for indice in range(cantidad)],
            "tema": [temas[indice % 4] for indice in range(cantidad)],
        }
    )


def test_huella_ignora_mayusculas_tildes_y_signos() -> None:
    assert calcular_huella_texto("¡Atención, MINSA!") == calcular_huella_texto("atencion minsa")
    assert calcular_huella_texto("texto a") != calcular_huella_texto("texto b")


def test_agrupa_textos_casi_duplicados() -> None:
    grupos = agrupar_casi_duplicados(
        [
            "El ministro renunció hoy por la mañana tras el escándalo",
            "El ministro renunció hoy por la mañana tras el escándalo.",
            "Un tema completamente diferente sobre fútbol peruano",
        ]
    )

    assert grupos[0] == grupos[1] != grupos[2]


def test_particion_es_disjunta_proporcional_y_reproducible() -> None:
    datos = crear_datos_sinteticos()

    particion = dividir_estratificado_por_grupos(datos, semilla=42)
    repeticion = dividir_estratificado_por_grupos(datos, semilla=42)

    total = len(datos)
    assert (
        len(particion.entrenamiento) + len(particion.validacion) + len(particion.prueba_interna)
        == total
    )
    assert len(particion.prueba_interna) / total == pytest.approx(0.15, abs=0.04)
    assert len(particion.validacion) / total == pytest.approx(0.15, abs=0.04)
    assert set(particion.entrenamiento["grupo"]).isdisjoint(particion.prueba_interna["grupo"])
    assert particion.prueba_interna["texto"].tolist() == repeticion.prueba_interna["texto"].tolist()
    conjunto_de_copias = [
        nombre
        for nombre, parte in vars(particion).items()
        if parte["texto"].str.startswith("Noticia número 0 ").any()
    ]
    assert len(conjunto_de_copias) == 1


def test_filtrar_coincidencias_elimina_exactos_y_casi_duplicados() -> None:
    referencia = pd.DataFrame(
        {"texto": ["El congreso aprobó la ley de presupuesto para el próximo año"]}
    )
    evaluacion = pd.DataFrame(
        {
            "texto": [
                "El Congreso aprobó la ley de presupuesto para el próximo año!",
                "Una noticia totalmente nueva sobre el clima en Puno",
            ]
        }
    )

    filtrado = filtrar_coincidencias_con_referencia(evaluacion, referencia)

    assert filtrado["texto"].tolist() == ["Una noticia totalmente nueva sobre el clima en Puno"]
