"""OCR de capturas con Tesseract (opcional).

Tesseract usa sus propios modelos preentrenados: queda fuera del experimento "desde cero" y solo
sirve para convertir capturas en texto antes del análisis. Requiere el binario del sistema:
`sudo apt install tesseract-ocr tesseract-ocr-spa`.
"""

import asyncio
import io
import logging
import shutil

import pytesseract
from PIL import Image, UnidentifiedImageError

registrador = logging.getLogger(__name__)

# Protección contra imágenes diseñadas para agotar memoria (bombas de descompresión).
Image.MAX_IMAGE_PIXELS = 25_000_000
LONGITUD_MINIMA_TEXTO = 10


def tesseract_disponible() -> bool:
    return shutil.which("tesseract") is not None


class ExtractorTesseract:
    def __init__(self, idioma: str = "spa") -> None:
        self.idioma = idioma

    def _extraer(self, imagen: bytes) -> str | None:
        try:
            with Image.open(io.BytesIO(imagen)) as abierta:
                texto = pytesseract.image_to_string(abierta.convert("RGB"), lang=self.idioma)
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            pytesseract.TesseractError,
        ) as error:
            registrador.warning("OCR no disponible para la imagen: %s", type(error).__name__)
            return None
        texto = " ".join(texto.split())
        return texto if len(texto) >= LONGITUD_MINIMA_TEXTO else None

    async def extraer_texto(self, imagen: bytes) -> str | None:
        return await asyncio.to_thread(self._extraer, imagen)
