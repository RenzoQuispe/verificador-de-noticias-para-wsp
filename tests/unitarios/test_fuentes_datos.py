import zipfile
from pathlib import Path

import httpx
import pytest

from verificador_noticias.entrenamiento.datos.fuentes import (
    FuenteDatos,
    descargar_fuente,
    extraer_miembros_zip,
    leer_manifiesto,
)


def test_extrae_solo_miembros_esperados_con_nombre_fijo(tmp_path: Path) -> None:
    ruta_zip = tmp_path / "datos.zip"
    with zipfile.ZipFile(ruta_zip, "w") as archivo_zip:
        archivo_zip.writestr("carpeta/train.tsv", "contenido")
        archivo_zip.writestr("../../fuera.txt", "malicioso")
    destino = tmp_path / "destino"
    destino.mkdir()

    extraer_miembros_zip(ruta_zip, {"train.tsv": "entrenamiento.tsv"}, destino)

    assert (destino / "entrenamiento.tsv").read_text() == "contenido"
    assert not (tmp_path / "fuera.txt").exists()
    with pytest.raises(FileNotFoundError):
        extraer_miembros_zip(ruta_zip, {"inexistente.tsv": "x"}, destino)


def crear_cliente_simulado(contenido: bytes) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=contenido))
    )


def test_descarga_registra_suma_y_rechaza_cambios_posteriores(tmp_path: Path) -> None:
    fuente = FuenteDatos(
        nombre="prueba", descripcion="", licencia="", archivos={"a.txt": "https://x/a.txt"}
    )

    with crear_cliente_simulado(b"version 1") as cliente:
        descargar_fuente(fuente, tmp_path, cliente)
    assert "prueba/a.txt" in leer_manifiesto(tmp_path)

    (tmp_path / "prueba" / "a.txt").write_bytes(b"version 2 alterada")
    with (
        crear_cliente_simulado(b"irrelevante") as cliente,
        pytest.raises(ValueError, match="no coincide"),
    ):
        descargar_fuente(fuente, tmp_path, cliente)
