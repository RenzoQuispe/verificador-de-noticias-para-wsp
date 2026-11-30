"""Carga y uso de los tokenizadores propios entrenados desde cero.

Cada tokenizador se guarda como `tokenizer.json` (formato de la librería tokenizers) junto a
`metadatos.json`, que registra cómo y con qué datos se entrenó para poder reproducirlo.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from tokenizers import Tokenizer

from verificador_noticias.procesamiento_texto.limpieza import MARCADORES

FICHA_RELLENO = "[PAD]"
FICHA_DESCONOCIDA = "[UNK]"
FICHA_CLASIFICACION = "[CLS]"
FICHA_SEPARACION = "[SEP]"
FICHA_MASCARA = "[MASK]"
# El orden fija los identificadores: [PAD] siempre es 0, lo que simplifica las capas de embedding.
FICHAS_ESPECIALES: tuple[str, ...] = (
    FICHA_RELLENO,
    FICHA_DESCONOCIDA,
    FICHA_CLASIFICACION,
    FICHA_SEPARACION,
    FICHA_MASCARA,
    *MARCADORES,
)

NOMBRE_ARCHIVO_TOKENIZADOR = "tokenizer.json"
NOMBRE_ARCHIVO_METADATOS = "metadatos.json"


@dataclass(frozen=True)
class LoteCodificado:
    identificadores: npt.NDArray[np.int64]
    mascara_atencion: npt.NDArray[np.int64]


class TokenizadorPropio:
    def __init__(self, tokenizador: Tokenizer, metadatos: dict[str, Any]) -> None:
        self._tokenizador = tokenizador
        self.metadatos = metadatos
        identificador_relleno = tokenizador.token_to_id(FICHA_RELLENO)
        if identificador_relleno != 0:
            raise ValueError("El tokenizador debe reservar el identificador 0 para [PAD].")

    @property
    def tamano_vocabulario(self) -> int:
        return int(self._tokenizador.get_vocab_size())

    @property
    def identificador_relleno(self) -> int:
        return 0

    def identificador_de(self, ficha: str) -> int:
        identificador = self._tokenizador.token_to_id(ficha)
        if identificador is None:
            raise KeyError(f"La ficha {ficha!r} no existe en el vocabulario.")
        return int(identificador)

    def segmentar(self, texto: str) -> list[str]:
        return list(self._tokenizador.encode(texto).tokens)

    def codificar_fichas(self, textos: list[str], longitud_maxima: int) -> list[list[int]]:
        """Identificadores sin fichas especiales ni relleno, truncados a `longitud_maxima`."""
        return [
            list(codificacion.ids[:longitud_maxima])
            for codificacion in self._tokenizador.encode_batch(textos)
        ]

    def codificar_lote(
        self, textos: list[str], longitud_maxima: int, agregar_ficha_clasificacion: bool = True
    ) -> LoteCodificado:
        """Codifica, trunca y rellena a `longitud_maxima`; [CLS] opcional al inicio."""
        identificador_clasificacion = self.identificador_de(FICHA_CLASIFICACION)
        espacio_contenido = longitud_maxima - int(agregar_ficha_clasificacion)
        identificadores = np.zeros((len(textos), longitud_maxima), dtype=np.int64)
        mascara = np.zeros((len(textos), longitud_maxima), dtype=np.int64)
        for fila, codificacion in enumerate(self._tokenizador.encode_batch(textos)):
            secuencia = list(codificacion.ids[:espacio_contenido])
            if agregar_ficha_clasificacion:
                secuencia = [identificador_clasificacion, *secuencia]
            identificadores[fila, : len(secuencia)] = secuencia
            mascara[fila, : len(secuencia)] = 1
        return LoteCodificado(identificadores=identificadores, mascara_atencion=mascara)

    def guardar(self, directorio: Path) -> None:
        directorio.mkdir(parents=True, exist_ok=True)
        self._tokenizador.save(str(directorio / NOMBRE_ARCHIVO_TOKENIZADOR))
        (directorio / NOMBRE_ARCHIVO_METADATOS).write_text(
            json.dumps(self.metadatos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def cargar(cls, directorio: Path) -> "TokenizadorPropio":
        tokenizador = Tokenizer.from_file(str(directorio / NOMBRE_ARCHIVO_TOKENIZADOR))
        metadatos = json.loads((directorio / NOMBRE_ARCHIVO_METADATOS).read_text(encoding="utf-8"))
        return cls(tokenizador, metadatos)
