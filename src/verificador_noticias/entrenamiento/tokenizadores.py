"""Entrenamiento desde cero de los tokenizadores de cada rama.

Rama A: BPE monolingüe entrenado solo con el split de entrenamiento en español.
Rama B: Unigram (algoritmo de SentencePiece) compartido entre inglés y español, entrenado con
LIAR y con ambos lados del corpus paralelo. No ve ningún texto del corpus español de noticias,
para que la evaluación cero disparo sobre español no se beneficie de su vocabulario.
"""

import hashlib
import random
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from verificador_noticias.procesamiento_texto.tokenizacion import (
    FICHA_DESCONOCIDA,
    FICHAS_ESPECIALES,
    TokenizadorPropio,
)

TAMANO_VOCABULARIO_RAMA_A = 8_000
TAMANO_VOCABULARIO_RAMA_B = 16_000
FRECUENCIA_MINIMA_BPE = 2
LONGITUD_MAXIMA_PIEZA_UNIGRAM = 16
# Garantiza que ningún carácter habitual del español o del inglés termine como [UNK], aunque
# sea poco frecuente en el corpus de entrenamiento.
ALFABETO_INICIAL = list(
    "abcdefghijklmnñopqrstuvwxyzáéíóúüàèìòùç0123456789.,;:!?¡¿\"'()[]{}-–—_/\\*&%$#@+=<>«»“”‘’…"
)


def calcular_huella_corpus(textos: Iterable[str]) -> str:
    """SHA-256 del corpus de entrenamiento para rastrear con qué datos exactos se entrenó."""
    resumen = hashlib.sha256()
    for texto in textos:
        resumen.update(texto.encode("utf-8"))
        resumen.update(b"\x00")
    return resumen.hexdigest()


def _crear_normalizador(quitar_tildes: bool) -> normalizers.Normalizer:
    pasos: list[normalizers.Normalizer] = [normalizers.NFKC(), normalizers.Lowercase()]
    if quitar_tildes:
        pasos += [normalizers.NFD(), normalizers.StripAccents(), normalizers.NFC()]
    return normalizers.Sequence(pasos)


def _metadatos_base(
    nombre: str, algoritmo: str, textos: list[str], tamano_vocabulario: int, semilla: int
) -> dict[str, Any]:
    return {
        "nombre": nombre,
        "algoritmo": algoritmo,
        "tamano_vocabulario_objetivo": tamano_vocabulario,
        "numero_textos_entrenamiento": len(textos),
        "huella_corpus_sha256": calcular_huella_corpus(textos),
        "semilla": semilla,
        "fecha_entrenamiento": datetime.now(tz=UTC).isoformat(),
        "fichas_especiales": list(FICHAS_ESPECIALES),
    }


def entrenar_tokenizador_bpe(
    textos: list[str],
    tamano_vocabulario: int = TAMANO_VOCABULARIO_RAMA_A,
    semilla: int = 42,
    nombre: str = "rama_a_bpe_es",
) -> TokenizadorPropio:
    """BPE con pre-tokenización Metaspace (estilo SentencePiece); los marcadores quedan atómicos.

    No se usa prefijo de continuación ("##"): con él, el alfabeto inicial solo cubre caracteres al
    inicio de palabra y los caracteres raros dentro de una palabra terminarían como [UNK].
    """
    tokenizador = Tokenizer(models.BPE(unk_token=FICHA_DESCONOCIDA))
    tokenizador.normalizer = _crear_normalizador(quitar_tildes=False)
    tokenizador.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizador.decoder = decoders.Metaspace()
    entrenador = trainers.BpeTrainer(
        vocab_size=tamano_vocabulario,
        min_frequency=FRECUENCIA_MINIMA_BPE,
        special_tokens=list(FICHAS_ESPECIALES),
        initial_alphabet=ALFABETO_INICIAL,
        show_progress=False,
    )
    # El entrenador BPE es determinista para un mismo orden de textos.
    tokenizador.train_from_iterator(textos, trainer=entrenador)
    metadatos = _metadatos_base(nombre, "bpe", textos, tamano_vocabulario, semilla)
    return TokenizadorPropio(tokenizador, metadatos)


def intercalar_por_idioma(textos_por_idioma: dict[str, list[str]], semilla: int) -> Iterator[str]:
    """Baraja cada idioma y los alterna para que el vocabulario no quede sesgado al inglés."""
    generador = random.Random(semilla)
    colas = {
        idioma: generador.sample(textos, len(textos))
        for idioma, textos in textos_por_idioma.items()
    }
    maximo = max((len(cola) for cola in colas.values()), default=0)
    for indice in range(maximo):
        for idioma in sorted(colas):
            if indice < len(colas[idioma]):
                yield colas[idioma][indice]


def entrenar_tokenizador_unigram_compartido(
    textos_por_idioma: dict[str, list[str]],
    tamano_vocabulario: int = TAMANO_VOCABULARIO_RAMA_B,
    semilla: int = 42,
    quitar_tildes: bool = False,
    nombre: str = "rama_b_unigram_en_es",
) -> TokenizadorPropio:
    """Unigram con pre-tokenización Metaspace, equivalente a SentencePiece."""
    textos = list(intercalar_por_idioma(textos_por_idioma, semilla))
    tokenizador = Tokenizer(models.Unigram())
    tokenizador.normalizer = _crear_normalizador(quitar_tildes=quitar_tildes)
    tokenizador.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizador.decoder = decoders.Metaspace()
    entrenador = trainers.UnigramTrainer(
        vocab_size=tamano_vocabulario,
        special_tokens=list(FICHAS_ESPECIALES),
        unk_token=FICHA_DESCONOCIDA,
        max_piece_length=LONGITUD_MAXIMA_PIEZA_UNIGRAM,
        initial_alphabet=ALFABETO_INICIAL,
        show_progress=False,
    )
    tokenizador.train_from_iterator(textos, trainer=entrenador)
    metadatos = _metadatos_base(nombre, "unigram", textos, tamano_vocabulario, semilla)
    metadatos["numero_textos_por_idioma"] = {
        idioma: len(lista) for idioma, lista in textos_por_idioma.items()
    }
    metadatos["quitar_tildes"] = quitar_tildes
    return TokenizadorPropio(tokenizador, metadatos)
