"""Mask-aware recurrent baseline without graph propagation (MS-GRU)."""
from __future__ import annotations

import torch
from torch import nn

from .common import ForecastHead


class MaskedSensorGru(nn.Module):
    """Sensor-shared GRU over the seven-channel failure-aware history, with the shared decoder."""

    def __init__(self, hidden: int = 64, history: int = 12, horizon: int = 12, in_channels: int = 7,
                 calendar_dim: int = 4):
        super().__init__()
        self.encoder = nn.GRU(in_channels, hidden, batch_first=True)
        self.head = ForecastHead(hidden, horizon, calendar_dim)
        self.reconstruction = nn.Linear(hidden, history)

    def forward(self, x: torch.Tensor, future_calendar: torch.Tensor, **_) -> dict[str, torch.Tensor]:
        b, p, n, c = x.shape
        _, last = self.encoder(x.permute(0, 2, 1, 3).reshape(b * n, p, c))
        state = last[-1].reshape(b, n, -1)
        prediction, log_scale = self.head(state, future_calendar)
        return {"prediction": prediction, "log_scale": log_scale,
                "reconstruction": self.reconstruction(state).permute(0, 2, 1), "reliability": None}
