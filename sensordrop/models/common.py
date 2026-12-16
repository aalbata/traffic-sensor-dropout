"""Components shared by the in-house models."""
from __future__ import annotations

import torch
from torch import nn


class ForecastHead(nn.Module):
    """Direct multi-horizon decoder conditioned on future calendar features and horizon embeddings.

    For lead k and sensor i, the state h_i plus an affine map of the calendar
    features c_{t+k} plus the lead embedding e_k is mapped by a perceptron with
    one hidden layer to a standardized forecast and a log scale clipped to [-6, 3].
    """

    def __init__(self, hidden: int, horizon: int, calendar_dim: int = 4):
        super().__init__()
        self.calendar = nn.Linear(calendar_dim, hidden)
        self.horizon = nn.Embedding(horizon, hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, state: torch.Tensor, future_calendar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # state (B, N, d); future_calendar (B, H, 4)
        z = state[:, None, :, :] + self.calendar(future_calendar)[:, :, None, :] + self.horizon.weight[None, :, None, :]
        out = self.mlp(z)
        return out[..., 0], out[..., 1].clamp(-6.0, 3.0)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
