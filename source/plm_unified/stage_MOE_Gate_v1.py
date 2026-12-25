"""Independent sample-level gates for two frozen Sequential MoE models."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from .stage_MOE_data import ENTITIES

STAGE = 'stage_MOE_Gate_v1'
EXPERTS = ('consis', 'moe_pt')


@dataclass
class Settings:
    seed: int = 42
    split_seed: int = 42
    validation_fraction: float = .2
    learning_rate: float = .001
    weight_decay: float = .0001
    regularization: float = .01
    dropout: float = .1
    batch_size: int = 1024
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = .0001
    num_workers: int = 2
    device: str = 'auto'
    smoke: bool = False

    def __post_init__(self):
        if not (0 < self.validation_fraction < 1 and 0 <= self.dropout < 1):
            raise ValueError('Invalid holdout fraction or dropout')
        for name in ('seed', 'split_seed', 'num_workers', 'batch_size', 'max_epochs', 'patience'):
            value = getattr(self, name)
            if type(value) is not int or value < int(name in ('batch_size', 'max_epochs', 'patience')):
                raise ValueError(name)
        for name in ('learning_rate', 'weight_decay', 'regularization', 'min_delta'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == 'learning_rate' and value == 0):
                raise ValueError(name)
        if self.smoke:
            self.max_epochs, self.batch_size, self.patience = 2, 128, 2


def scenario_ids(flags):
    """Binary code in native entity order, e.g. PHT=101 means only HLA is cold."""
    return flags.astype(np.int64) @ (1 << np.arange(flags.shape[1])[::-1])


def fit_prior(prob, y):
    """Minimize constant-mixture BCE on the training partition by bisection."""
    c, p = prob.astype(np.float64).T
    base = np.where(y == 1, p, 1 - p)
    delta = np.where(y == 1, c - p, p - c)
    if not delta.any():
        return .5
    lo, hi = 0., 1.
    for _ in range(36):
        mid = (lo + hi) / 2
        if (delta / np.maximum(base + mid * delta, 1e-14)).sum() > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def supported_scenarios(flags, labels):
    ids = scenario_ids(flags)
    size = 2 ** flags.shape[1]
    return ((np.bincount(ids[labels == 1], minlength=size) > 0) &
            (np.bincount(ids[labels == 0], minlength=size) > 0))


class SampleGate(nn.Module):
    """alpha always multiplies the Consis prediction, including the fallback."""

    def __init__(self, task, dropout=.1, prior=.5, supported=None):
        super().__init__()
        n = len(ENTITIES[task])
        self.register_buffer('bits', 1 << torch.arange(n - 1, -1, -1))
        self.register_buffer('prior', torch.tensor(float(prior)))
        self.register_buffer('supported', torch.ones(2**n, dtype=torch.bool) if supported is None
                             else torch.as_tensor(supported, dtype=torch.bool))
        self.task_bias = nn.Parameter(torch.zeros(()))
        self.scenario_bias = nn.Embedding(2**n, 1)
        self.mlp = nn.Sequential(nn.Linear(n + 5, 32), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1, bias=False))
        nn.init.zeros_(self.scenario_bias.weight)
        nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, x):
        x = x.detach().float()
        ids = (x[:, :-2].long() * self.bits).sum(-1)
        a, b = x[:, -2:].unbind(-1)
        features = torch.cat((x, (a - b).abs()[:, None], (2 * x[:, -2:] - 1).abs()), dim=1)
        z = self.task_bias + self.scenario_bias(ids).squeeze(1) + self.mlp(features).squeeze(1)
        alpha = torch.where(self.supported[ids], z.sigmoid(), self.prior)
        return alpha * a + (1. - alpha) * b, alpha
