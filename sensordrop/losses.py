"""Training objective: standardized forecast MAE plus the auxiliary terms a model defines."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from . import config
from .features import Batch


def training_loss(outputs: dict, batch: Batch, weights: dict = config.LOSS_WEIGHTS) -> tuple[torch.Tensor, dict]:
    """Total loss and its terms.

    forecast  mean absolute standardized error over natively valid targets
    nll       Gaussian negative log-likelihood with the predicted log scale
    rec       mean absolute error of reconstructed history over removed cells
    rel       binary cross-entropy of reliability against effective availability

    An auxiliary term enters only when the model returns the output it needs and
    its weight is positive; a weight of zero removes the term (ablations).
    """
    valid = batch.target_valid.to(outputs["prediction"].dtype)
    count = valid.sum().clamp_min(1.0)
    error = outputs["prediction"] - batch.target
    forecast = (error.abs() * valid).sum() / count
    total = forecast
    terms = {"forecast": forecast.detach()}
    if outputs.get("log_scale") is not None and weights["nll"] > 0:
        log_scale = outputs["log_scale"]
        nll = (0.5 * (error.square() * torch.exp(-2.0 * log_scale) + 2.0 * log_scale) * valid).sum() / count
        total = total + weights["nll"] * nll
        terms["nll"] = nll.detach()
    if outputs.get("reconstruction") is not None and weights["rec"] > 0:
        removed = batch.removed.to(valid.dtype)
        if removed.sum() > 0:
            rec = ((outputs["reconstruction"] - batch.history_native).abs() * removed).sum() / removed.sum()
            total = total + weights["rec"] * rec
            terms["rec"] = rec.detach()
    if outputs.get("reliability") is not None and weights["rel"] > 0:
        rel = F.binary_cross_entropy(outputs["reliability"].clamp(1e-6, 1 - 1e-6), batch.x[..., 1])
        total = total + weights["rel"] * rel
        terms["rel"] = rel.detach()
    return total, terms
