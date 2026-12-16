"""DCRNN (Li et al., ICLR 2018): diffusion-convolutional recurrent encoder-decoder.

Defaults follow the authors' published configuration: two recurrent layers of
64 units, two diffusion steps over the dual random-walk supports of the road
graph, and scheduled sampling of the decoder input with inverse-sigmoid decay
(2000 steps).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .. import masks
from ..graphs import random_walk


def _support(matrix: np.ndarray, sparse: bool) -> torch.Tensor:
    dense = torch.as_tensor(matrix, dtype=torch.float32)
    return dense.to_sparse_coo().coalesce() if sparse else dense


def _support_matmul(support: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.sparse.mm(support, x) if support.is_sparse else support @ x


class DiffusionGruCell(nn.Module):
    """GRU cell whose gate and candidate transforms are diffusion convolutions."""

    def __init__(self, input_dim: int, units: int, num_supports: int, max_diffusion_step: int):
        super().__init__()
        self.units = units
        self.max_diffusion_step = max_diffusion_step
        matrices = num_supports * max_diffusion_step + 1
        size = (input_dim + units) * matrices
        self.gate_weight = nn.Parameter(nn.init.xavier_normal_(torch.empty(size, 2 * units)))
        self.gate_bias = nn.Parameter(torch.full((2 * units,), 1.0))
        self.candidate_weight = nn.Parameter(nn.init.xavier_normal_(torch.empty(size, units)))
        self.candidate_bias = nn.Parameter(torch.zeros(units))

    def _diffusion(self, inputs: torch.Tensor, state: torch.Tensor, supports, weight, bias) -> torch.Tensor:
        x = torch.cat([inputs, state], dim=2)
        b, n, f = x.shape
        x0 = x.permute(1, 2, 0).reshape(n, f * b)
        terms = [x0]
        for support in supports:
            previous, current = x0, _support_matmul(support, x0)
            terms.append(current)
            for _ in range(2, self.max_diffusion_step + 1):
                previous, current = current, 2.0 * _support_matmul(support, current) - previous
                terms.append(current)
        stacked = torch.stack(terms, dim=0).reshape(len(terms), n, f, b).permute(3, 1, 2, 0)
        return (stacked.reshape(b * n, f * len(terms)) @ weight + bias).reshape(b, n, -1)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor, supports) -> torch.Tensor:
        gates = torch.sigmoid(self._diffusion(inputs, state, supports, self.gate_weight, self.gate_bias))
        reset, update = gates.split(self.units, dim=-1)
        candidate = torch.tanh(self._diffusion(inputs, reset * state, supports, self.candidate_weight,
                                               self.candidate_bias))
        return update * state + (1.0 - update) * candidate


class Dcrnn(nn.Module):
    """Sequence-to-sequence DCRNN taking the failure-aware input and returning standardized forecasts.

    The two diffusion supports are held as dense matrices by default; with
    sparse_supports=True they are held in sparse format. Both give the same
    products up to floating-point rounding.
    """

    def __init__(self, num_nodes: int, adjacency: np.ndarray, in_dim: int = 7, units: int = 64, layers: int = 2,
                 max_diffusion_step: int = 2, horizon: int = 12, cl_decay_steps: float = 2000.0,
                 scheduled_sampling: bool = True, sparse_supports: bool = False, seed: int = 0):
        super().__init__()
        self.num_nodes = num_nodes
        self.units = units
        self.horizon = horizon
        self.cl_decay_steps = cl_decay_steps
        self.scheduled_sampling = scheduled_sampling
        self.seed = seed
        self._supports = [_support(random_walk(adjacency).T, sparse_supports),
                          _support(random_walk(adjacency.T).T, sparse_supports)]
        s = len(self._supports)
        self.encoder = nn.ModuleList(
            DiffusionGruCell(in_dim if i == 0 else units, units, s, max_diffusion_step) for i in range(layers))
        self.decoder = nn.ModuleList(
            DiffusionGruCell(1 if i == 0 else units, units, s, max_diffusion_step) for i in range(layers))
        self.projection = nn.Linear(units, 1)

    def _apply(self, fn, *args, **kwargs):
        module = super()._apply(fn, *args, **kwargs)
        self._supports = [fn(t) for t in self._supports]
        return module

    def teacher_probability(self, step: int) -> float:
        return self.cl_decay_steps / (self.cl_decay_steps + math.exp(step / self.cl_decay_steps))

    def forward(self, x: torch.Tensor, future_calendar: torch.Tensor = None, target: torch.Tensor = None,
                step: int | None = None, **_) -> dict[str, torch.Tensor]:
        b, p, n, _ = x.shape
        states = [x.new_zeros(b, n, self.units) for _ in self.encoder]
        for t in range(p):
            inp = x[:, t]
            for i, cell in enumerate(self.encoder):
                states[i] = cell(inp, states[i], self._supports)
                inp = states[i]
        dec_input = x.new_zeros(b, n, 1)
        outputs = []
        teacher = self.training and self.scheduled_sampling and target is not None and step is not None
        if teacher:
            threshold = self.teacher_probability(step)
            draws = masks.uniforms((masks.DOMAIN_TEACHER, self.seed, step), self.horizon)
        for t in range(self.horizon):
            inp = dec_input
            for i, cell in enumerate(self.decoder):
                states[i] = cell(inp, states[i], self._supports)
                inp = states[i]
            out = self.projection(inp)
            outputs.append(out)
            dec_input = target[:, t].unsqueeze(-1) if teacher and draws[t] < threshold else out
        prediction = torch.cat(outputs, dim=-1).permute(0, 2, 1)
        return {"prediction": prediction, "log_scale": None, "reconstruction": None, "reliability": None}
