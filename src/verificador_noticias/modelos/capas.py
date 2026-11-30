"""Capas reutilizables por las ramas neuronales."""

import torch
from torch import nn

VALOR_ENMASCARADO = -1e4


class AtencionAditiva(nn.Module):
    """Atención de Bahdanau sobre una secuencia: puntaje_t = vᵀ tanh(W h_t).

    Devuelve el vector de contexto y los pesos de atención por ficha, que se usan para explicar
    qué partes del texto influyeron en la predicción.
    """

    def __init__(self, dimension_entrada: int, dimension_oculta: int) -> None:
        super().__init__()
        self.proyeccion = nn.Linear(dimension_entrada, dimension_oculta)
        self.vector_puntaje = nn.Linear(dimension_oculta, 1, bias=False)

    def forward(
        self, estados: torch.Tensor, mascara: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        puntajes = self.vector_puntaje(torch.tanh(self.proyeccion(estados))).squeeze(-1)
        puntajes = puntajes.masked_fill(mascara == 0, VALOR_ENMASCARADO)
        pesos = torch.softmax(puntajes, dim=-1)
        contexto = torch.bmm(pesos.unsqueeze(1), estados).squeeze(1)
        return contexto, pesos


def promedio_enmascarado(estados: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    """Promedio de los estados de las fichas reales (ignora relleno)."""
    mascara_flotante = mascara.unsqueeze(-1).to(estados.dtype)
    suma = (estados * mascara_flotante).sum(dim=1)
    return suma / mascara_flotante.sum(dim=1).clamp(min=1.0)
