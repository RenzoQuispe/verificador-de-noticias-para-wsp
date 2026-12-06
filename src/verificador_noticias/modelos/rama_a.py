"""Rama A: BiGRU con atención aditiva y características estilométricas, entrenada desde cero.

Diseñada para pocos datos: embeddings pequeños, una sola capa recurrente, dropout en embeddings
y antes del clasificador, y una vía separada para los rasgos estilométricos estandarizados que
aporta señal independiente del vocabulario.
"""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from verificador_noticias.modelos.capas import AtencionAditiva


@dataclass(frozen=True)
class ConfiguracionRamaA:
    tamano_vocabulario: int
    numero_caracteristicas_estilometricas: int
    dimension_embedding: int = 128
    dimension_oculta_gru: int = 96
    dimension_atencion: int = 64
    dimension_estilometria: int = 32
    tasa_dropout_embedding: float = 0.3
    tasa_dropout_clasificador: float = 0.4
    longitud_maxima: int = 512

    def como_diccionario(self) -> dict[str, Any]:
        return asdict(self)


def invertir_posiciones_reales(mascara_atencion: torch.Tensor) -> torch.Tensor:
    """Índices que invierten las primeras L posiciones de cada fila y dejan el relleno al final."""
    longitudes = mascara_atencion.sum(dim=1, keepdim=True)
    posiciones = torch.arange(mascara_atencion.size(1), device=mascara_atencion.device).unsqueeze(0)
    return torch.where(posiciones < longitudes, longitudes - 1 - posiciones, posiciones)


def reordenar_tiempo(secuencia: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return torch.gather(secuencia, 1, indices.unsqueeze(-1).expand(-1, -1, secuencia.size(-1)))


@dataclass
class SalidaRamaA:
    logits: torch.Tensor
    pesos_atencion: torch.Tensor


class ModeloRamaA(nn.Module):
    def __init__(self, configuracion: ConfiguracionRamaA) -> None:
        super().__init__()
        self.configuracion = configuracion
        self.embedding = nn.Embedding(
            configuracion.tamano_vocabulario, configuracion.dimension_embedding, padding_idx=0
        )
        self.dropout_embedding = nn.Dropout(configuracion.tasa_dropout_embedding)
        # Dos GRU unidireccionales en lugar de una bidireccional empaquetada: en CPU el retroceso
        # de secuencias empaquetadas es unas 13 veces más lento. La dirección inversa recibe cada
        # secuencia invertida solo en sus fichas reales, así el relleno queda siempre al final y
        # el resultado en las posiciones reales es idéntico al de la versión empaquetada.
        self.gru_adelante = nn.GRU(
            configuracion.dimension_embedding, configuracion.dimension_oculta_gru, batch_first=True
        )
        self.gru_atras = nn.GRU(
            configuracion.dimension_embedding, configuracion.dimension_oculta_gru, batch_first=True
        )
        dimension_secuencia = 2 * configuracion.dimension_oculta_gru
        self.atencion = AtencionAditiva(dimension_secuencia, configuracion.dimension_atencion)
        self.via_estilometrica = nn.Sequential(
            nn.Linear(
                configuracion.numero_caracteristicas_estilometricas,
                configuracion.dimension_estilometria,
            ),
            nn.ReLU(),
        )
        self.dropout_clasificador = nn.Dropout(configuracion.tasa_dropout_clasificador)
        self.clasificador = nn.Linear(dimension_secuencia + configuracion.dimension_estilometria, 1)

    def forward(
        self,
        identificadores: torch.Tensor,
        mascara_atencion: torch.Tensor,
        caracteristicas_estilometricas: torch.Tensor,
    ) -> SalidaRamaA:
        embebidos = self.dropout_embedding(self.embedding(identificadores))
        indices_invertidos = invertir_posiciones_reales(mascara_atencion)
        estados_adelante, _ = self.gru_adelante(embebidos)
        estados_atras_invertidos, _ = self.gru_atras(
            reordenar_tiempo(embebidos, indices_invertidos)
        )
        # La inversión es su propia inversa: aplicarla de nuevo restaura el orden original.
        estados_atras = reordenar_tiempo(estados_atras_invertidos, indices_invertidos)
        estados = torch.cat([estados_adelante, estados_atras], dim=-1)
        contexto, pesos = self.atencion(estados, mascara_atencion)
        estilometria = self.via_estilometrica(caracteristicas_estilometricas)
        combinado = self.dropout_clasificador(torch.cat([contexto, estilometria], dim=-1))
        return SalidaRamaA(logits=self.clasificador(combinado).squeeze(-1), pesos_atencion=pesos)
