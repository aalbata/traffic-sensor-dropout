"""Graph WaveNet (Wu et al., IJCAI 2019) with the architecture of the authors' public implementation.

Defaults follow that implementation: four blocks of two dilated gated temporal
convolution layers (kernel 2), 32 residual and dilation channels, 256 skip and
512 end channels, dropout 0.3, two diffusion steps over the forward and backward
transition matrices plus a self-adaptive adjacency from 10-dimensional node
embeddings, and a direct 12-step output.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float, support_len: int, order: int = 2):
        super().__init__()
        self.order = order
        self.dropout = dropout
        self.mlp = nn.Conv2d((order * support_len + 1) * c_in, c_out, kernel_size=1)

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            x1 = torch.einsum("ncvl,vw->ncwl", x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = torch.einsum("ncvl,vw->ncwl", x1, a)
                out.append(x1)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """Graph WaveNet forecaster taking the failure-aware input and returning standardized forecasts."""

    def __init__(self, num_nodes: int, supports: list[np.ndarray], in_dim: int = 7, out_dim: int = 12,
                 residual_channels: int = 32, dilation_channels: int = 32, skip_channels: int = 256,
                 end_channels: int = 512, kernel_size: int = 2, blocks: int = 4, layers: int = 2,
                 dropout: float = 0.3, embed_dim: int = 10):
        super().__init__()
        for i, s in enumerate(supports):
            self.register_buffer(f"support_{i}", torch.as_tensor(s, dtype=torch.float32))
        self.num_supports = len(supports)
        self.dropout = dropout
        self.node_source = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.node_target = nn.Parameter(torch.randn(embed_dim, num_nodes))
        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=1)
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        receptive_field = 1
        for _ in range(blocks):
            scope, dilation = kernel_size - 1, 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=dilation))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=dilation))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=1))
                self.norms.append(nn.BatchNorm2d(residual_channels))
                self.graph_convs.append(_GraphConv(dilation_channels, residual_channels, dropout, self.num_supports + 1))
                dilation *= 2
                receptive_field += scope
                scope *= 2
        self.receptive_field = receptive_field
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=1)
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor, future_calendar: torch.Tensor = None, **_) -> dict[str, torch.Tensor]:
        h = x.permute(0, 3, 2, 1)  # (B, C, N, P)
        if h.size(3) < self.receptive_field:
            h = F.pad(h, (self.receptive_field - h.size(3), 0, 0, 0))
        h = self.start_conv(h)
        adaptive = F.softmax(F.relu(self.node_source @ self.node_target), dim=1)
        supports = [getattr(self, f"support_{i}") for i in range(self.num_supports)] + [adaptive]
        skip = None
        for i in range(len(self.filter_convs)):
            residual = h
            h = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            s = self.skip_convs[i](h)
            skip = s if skip is None else s + skip[:, :, :, -s.size(3):]
            h = self.graph_convs[i](h, supports)
            h = self.norms[i](h + residual[:, :, :, -h.size(3):])
        out = self.end_conv_2(F.relu(self.end_conv_1(F.relu(skip))))
        return {"prediction": out[..., -1], "log_scale": None, "reconstruction": None, "reliability": None}
