"""Impute-then-forecast pipeline: causal fill of the history followed by Graph WaveNet."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .graph_wavenet import GraphWaveNet


def causal_fill(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """Replace the unavailable history values of the speed channel.

    Each unavailable value takes the most recent available value of the same
    sensor earlier in the window; where there is none, it takes the fallback
    value of its cell (the sensor's standardized training mean for that slot of
    the week). The availability, elapsed-gap and calendar channels are returned
    unchanged. x has shape (B, P, N, C) with channel 0 the masked standardized
    speed and channel 1 the availability; fallback has shape (B, P, N).
    """
    value, available = x[..., 0], x[..., 1] > 0.5
    last = value[:, 0]
    seen = available[:, 0]
    steps = [torch.where(seen, last, fallback[:, 0])]
    for p in range(1, x.shape[1]):
        last = torch.where(available[:, p], value[:, p], last)
        seen = seen | available[:, p]
        steps.append(torch.where(seen, last, fallback[:, p]))
    return torch.cat([torch.stack(steps, dim=1).unsqueeze(-1), x[..., 1:]], dim=-1)


class FillGraphWaveNet(nn.Module):
    """Causal fill of the speed channel followed by Graph WaveNet with its default settings.

    The fill has no trainable parameters; the forecaster receives the filled
    speed channel together with the availability, elapsed-gap and calendar
    channels, the same seven channels as every other model.
    """

    def __init__(self, num_nodes: int, supports: list[np.ndarray], **options):
        super().__init__()
        self.forecaster = GraphWaveNet(num_nodes, supports, **options)

    def forward(self, x: torch.Tensor, future_calendar: torch.Tensor = None, fallback: torch.Tensor = None,
                **_) -> dict[str, torch.Tensor]:
        if fallback is None:
            raise ValueError("the fill pipeline needs the fallback values of the batch (Batch.fallback)")
        return self.forecaster(causal_fill(x, fallback), future_calendar)
