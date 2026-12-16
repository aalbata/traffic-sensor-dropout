"""FAR-GF-RC: failure-aware encoding with reliability-gated physical and adaptive graph propagation."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .common import ForecastHead


def _row_normalize(weights: torch.Tensor) -> torch.Tensor:
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class FarGfRc(nn.Module):
    """Direct multi-horizon forecaster for histories with missing sensor readings.

    Stages: a reliability score from availability, elapsed gap and window
    availability gates an input projection; a sensor-shared GRU encodes each
    sensor's history; two residual graph layers aggregate states through a fixed
    physical support and a learned adaptive support, each reweighted by the
    reliability of the source sensors at the latest history step; the decoder
    adds future calendar and horizon information. Auxiliary outputs are a log
    scale, a reconstruction of the history and the reliability scores.

    Ablation switches: use_physical and use_adaptive drop a support;
    reliability_mode "none" fixes the reliability at one and "mask" sets it to
    the effective availability; failure_inputs=False replaces the availability
    channel by ones and the elapsed-gap channel by zeros before any other
    computation, so the model cannot tell removed readings from readings at the
    sensor mean.
    """

    def __init__(self, num_nodes: int, physical_support: np.ndarray, hidden: int = 64, embed_dim: int = 16,
                 history: int = 12, horizon: int = 12, reliability_hidden: int = 32, graph_layers: int = 2,
                 in_channels: int = 7, calendar_dim: int = 4, use_physical: bool = True, use_adaptive: bool = True,
                 reliability_mode: str = "learned", failure_inputs: bool = True):
        super().__init__()
        if reliability_mode not in ("learned", "none", "mask"):
            raise ValueError("reliability_mode must be 'learned', 'none' or 'mask'")
        if not (use_physical or use_adaptive):
            raise ValueError("at least one of the physical and adaptive supports must be used")
        self.use_physical = use_physical
        self.use_adaptive = use_adaptive
        self.reliability_mode = reliability_mode
        self.failure_inputs = failure_inputs
        self.embed_scale = 1.0 / math.sqrt(embed_dim)
        self.register_buffer("physical", torch.as_tensor(physical_support, dtype=torch.float32))
        self.reliability = nn.Sequential(nn.Linear(3, reliability_hidden), nn.ReLU(), nn.Linear(reliability_hidden, 1))
        self.value = nn.Linear(in_channels + 1, hidden)
        self.gate = nn.Linear(in_channels + 1, hidden)
        self.encoder = nn.GRU(hidden, hidden, batch_first=True)
        self.source_embedding = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.target_embedding = nn.Parameter(torch.randn(num_nodes, embed_dim))
        supports = int(use_physical) + int(use_adaptive)
        self.graph_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear((1 + supports) * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(graph_layers)
        )
        self.graph_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(graph_layers))
        self.head = ForecastHead(hidden, horizon, calendar_dim)
        self.reconstruction = nn.Linear(hidden, history)

    def adaptive_support(self) -> torch.Tensor:
        logits = self.source_embedding @ self.target_embedding.T * self.embed_scale
        return torch.softmax(logits, dim=1)

    def reliability_scores(self, x: torch.Tensor) -> torch.Tensor:
        available, gap = x[..., 1], x[..., 2]
        if self.reliability_mode == "none":
            return torch.ones_like(available)
        if self.reliability_mode == "mask":
            return available
        window_availability = available.mean(dim=1, keepdim=True).expand_as(available)
        q = torch.sigmoid(self.reliability(torch.stack([available, gap, window_availability], dim=-1))).squeeze(-1)
        recency = available + (1.0 - available) * torch.exp(-3.0 * gap)
        return (q * recency).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor, future_calendar: torch.Tensor, **_) -> dict[str, torch.Tensor]:
        b, p, n, _ = x.shape
        if not self.failure_inputs:
            x = torch.cat([x[..., :1], torch.ones_like(x[..., 1:2]), torch.zeros_like(x[..., 2:3]), x[..., 3:]], dim=-1)
        r = self.reliability_scores(x)
        u = torch.cat([x, r.unsqueeze(-1)], dim=-1)
        projected = self.value(u) * torch.sigmoid(self.gate(u)) * (0.25 + 0.75 * r).unsqueeze(-1)
        _, last = self.encoder(projected.permute(0, 2, 1, 3).reshape(b * n, p, -1))
        state = last[-1].reshape(b, n, -1)

        latest = r[:, -1, :]
        supports = []
        if self.use_physical:
            supports.append(self.physical)
        if self.use_adaptive:
            supports.append(self.adaptive_support())
        weighted = [_row_normalize(s.unsqueeze(0) * latest.unsqueeze(1)) for s in supports]
        latest_column = latest.unsqueeze(-1)
        for mlp, norm in zip(self.graph_mlps, self.graph_norms):
            messages = [torch.bmm(w, state) for w in weighted]
            state = norm(state + mlp(torch.cat([state, *messages, latest_column], dim=-1)))

        prediction, log_scale = self.head(state, future_calendar)
        reconstruction = self.reconstruction(state).permute(0, 2, 1)
        return {"prediction": prediction, "log_scale": log_scale, "reconstruction": reconstruction,
                "reliability": r if self.reliability_mode == "learned" else None}
