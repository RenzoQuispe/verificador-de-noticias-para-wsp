"""Rama B: Transformer Encoder compacto bilingüe entrenado desde cero.

La representación de un texto es el promedio enmascarado de los estados de la última capa. Ese
mismo vector se alinea entre idiomas durante el preentrenamiento (pérdida contrastiva) y es la
entrada del clasificador, de modo que un clasificador ajustado en inglés opera sobre un espacio
en el que las oraciones equivalentes en español quedan próximas.
"""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from verificador_noticias.modelos.capas import promedio_enmascarado


@dataclass(frozen=True)
class ConfiguracionRamaB:
    tamano_vocabulario: int
    dimension_modelo: int = 256
    numero_capas: int = 3
    numero_cabezas: int = 4
    dimension_red_densa: int = 512
    tasa_dropout: float = 0.1
    # Cubre la concatenación TLM: [CLS] + 64 fichas en inglés + [SEP] + 64 en español + [SEP].
    longitud_maxima: int = 256

    def como_diccionario(self) -> dict[str, Any]:
        return asdict(self)


DESVIACION_INICIALIZACION = 0.02


def inicializar_pesos_transformer(modulo: nn.Module) -> None:
    """Inicialización estilo BERT. Con la de PyTorch (N(0, 1) en embeddings) y pesos compartidos
    con la cabeza de lenguaje, los logits iniciales son enormes y la pérdida arranca muy alta."""
    if isinstance(modulo, nn.Linear):
        nn.init.normal_(modulo.weight, mean=0.0, std=DESVIACION_INICIALIZACION)
        if modulo.bias is not None:
            nn.init.zeros_(modulo.bias)
    elif isinstance(modulo, nn.Embedding):
        nn.init.normal_(modulo.weight, mean=0.0, std=DESVIACION_INICIALIZACION)
        if modulo.padding_idx is not None:
            with torch.no_grad():
                modulo.weight[modulo.padding_idx].zero_()
    elif isinstance(modulo, nn.LayerNorm):
        nn.init.ones_(modulo.weight)
        nn.init.zeros_(modulo.bias)


class CodificadorTransformerCompacto(nn.Module):
    def __init__(self, configuracion: ConfiguracionRamaB) -> None:
        super().__init__()
        self.configuracion = configuracion
        self.embedding_fichas = nn.Embedding(
            configuracion.tamano_vocabulario, configuracion.dimension_modelo, padding_idx=0
        )
        self.embedding_posiciones = nn.Embedding(
            configuracion.longitud_maxima, configuracion.dimension_modelo
        )
        self.dropout = nn.Dropout(configuracion.tasa_dropout)
        capa = nn.TransformerEncoderLayer(
            d_model=configuracion.dimension_modelo,
            nhead=configuracion.numero_cabezas,
            dim_feedforward=configuracion.dimension_red_densa,
            dropout=configuracion.tasa_dropout,
            activation="gelu",
            batch_first=True,
            # Pre-LN: entrena de forma más estable desde cero y sin calentamiento largo.
            norm_first=True,
        )
        self.capas = nn.TransformerEncoder(
            capa, num_layers=configuracion.numero_capas, enable_nested_tensor=False
        )
        self.normalizacion_final = nn.LayerNorm(configuracion.dimension_modelo)
        self.apply(inicializar_pesos_transformer)

    def forward(
        self, identificadores: torch.Tensor, mascara_atencion: torch.Tensor
    ) -> torch.Tensor:
        posiciones = torch.arange(identificadores.size(1), device=identificadores.device)
        embebidos = self.embedding_fichas(identificadores) + self.embedding_posiciones(posiciones)
        estados = self.capas(self.dropout(embebidos), src_key_padding_mask=mascara_atencion == 0)
        normalizados: torch.Tensor = self.normalizacion_final(estados)
        return normalizados

    def representar(
        self, identificadores: torch.Tensor, mascara_atencion: torch.Tensor
    ) -> torch.Tensor:
        return promedio_enmascarado(
            self.forward(identificadores, mascara_atencion), mascara_atencion
        )


class CabezaModeloLenguaje(nn.Module):
    """Predice las fichas enmascaradas; comparte pesos con el embedding de fichas."""

    def __init__(self, codificador: CodificadorTransformerCompacto) -> None:
        super().__init__()
        dimension = codificador.configuracion.dimension_modelo
        self.transformacion = nn.Sequential(
            nn.Linear(dimension, dimension), nn.GELU(), nn.LayerNorm(dimension)
        )
        self.embedding_fichas = codificador.embedding_fichas
        self.sesgo = nn.Parameter(torch.zeros(codificador.configuracion.tamano_vocabulario))

    def forward(self, estados: torch.Tensor) -> torch.Tensor:
        transformados: torch.Tensor = self.transformacion(estados)
        return transformados @ self.embedding_fichas.weight.T + self.sesgo


class ModeloRamaB(nn.Module):
    """Codificador más clasificador lineal sobre la representación promedio."""

    def __init__(self, configuracion: ConfiguracionRamaB) -> None:
        super().__init__()
        self.codificador = CodificadorTransformerCompacto(configuracion)
        self.dropout = nn.Dropout(configuracion.tasa_dropout)
        self.clasificador = nn.Linear(configuracion.dimension_modelo, 1)

    def forward(
        self, identificadores: torch.Tensor, mascara_atencion: torch.Tensor
    ) -> torch.Tensor:
        representacion = self.codificador.representar(identificadores, mascara_atencion)
        logits: torch.Tensor = self.clasificador(self.dropout(representacion))
        return logits.squeeze(-1)
