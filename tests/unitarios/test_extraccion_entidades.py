from verificador_noticias.procesamiento_texto.extraccion_entidades import extraer_entidades


def test_extrae_instituciones_lugares_personas_fechas_y_enlaces() -> None:
    entidades = extraer_entidades(
        "URGENTE: el MINSA confirma que desde el 15 de diciembre habrá toque de queda en Arequipa. "
        "Lo dijo la ministra María Elena Torres. Más info: https://bit.ly/abc"
    )

    assert "minsa" in entidades.instituciones
    assert "URGENTE" not in entidades.instituciones
    assert entidades.lugares == ["arequipa"]
    assert entidades.personas == ["María Elena Torres"]
    assert entidades.fechas == ["15 de diciembre"]
    assert entidades.urls == ["https://bit.ly/abc"]


def test_palabras_clave_excluyen_ganchos_verbos_genericos_y_meses() -> None:
    entidades = extraer_entidades(
        "URGENTE: el MINSA confirma que desde el 15 de diciembre habrá toque de queda "
        "en todo Lima. ¡Compártelo antes de que lo borren! Lee la nota completa"
    )

    assert set(entidades.palabras_clave) == {"minsa", "lima", "toque", "queda"}
    assert "lima" not in entidades.palabras_distintivas
    assert {"toque", "queda"} <= set(entidades.palabras_distintivas)


def test_nombres_propios_no_incluyen_articulos_ni_instituciones() -> None:
    entidades = extraer_entidades(
        "El Congreso aprobó que Pedro Castillo reciba S/ 600, según la ONPE"
    )

    assert entidades.personas == ["Pedro Castillo"]
    assert {"congreso", "onpe"} <= set(entidades.instituciones)
    assert "S/ 600" in entidades.cifras


def test_texto_sin_contenido_no_falla() -> None:
    entidades = extraer_entidades("😂😂")

    assert entidades.palabras_clave == [] and entidades.urls == []
