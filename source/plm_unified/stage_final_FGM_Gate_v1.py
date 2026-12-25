"""Independent probability gates for the two frozen Stage Final FGM experts."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

STAGE = 'stage_final_FGM_Gate_v1'
RECEPTOR = {'ph': 'hla', 'pt': 'tcr'}
SCENARIOS = ('both_unseen', 'peptide_unseen', 'receptor_unseen', 'both_seen')


@dataclass
class GateSettings:
    seed: int = 42
    split_seed: int = 42
    validation_fraction: float = 0.2
    dropout: float = 0.1
    batch_size: int = 1024
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    regularization: float = 0.01
    device: str = 'auto'
    num_workers: int = 2

    def validate(self):
        if not 0 < self.validation_fraction < 1 or not 0 <= self.dropout < 1:
            raise ValueError('Invalid validation_fraction or dropout')
        for key in ('seed', 'split_seed', 'num_workers', 'batch_size', 'max_epochs', 'patience'):
            value = getattr(self, key)
            if type(value) is not int or value < int(key in ('batch_size', 'max_epochs', 'patience')):
                raise ValueError(f'Invalid {key}: {value}')
        for key in ('min_delta', 'learning_rate', 'weight_decay', 'regularization'):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0 or (key == 'learning_rate' and value == 0):
                raise ValueError(f'Invalid {key}: {value}')


def fit_task_prior(inputs, labels):
    """Minimize convex BCE of the constant mixture on Gate Train only."""
    joint, seq = inputs[:, 2:4].astype(np.float64).T
    # Probability of the observed class is affine in alpha.
    base = np.where(labels == 1, seq, 1 - seq)
    slope = np.where(labels == 1, joint - seq, seq - joint)
    if not slope.any():
        return 0.5
    lo, hi = 0., 1.
    for _ in range(32):
        mid = (lo + hi) / 2
        if np.sum(slope / np.maximum(base + mid * slope, 1e-12)) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class DynamicExpertGate(nn.Module):
    """Input columns: seen peptide, seen receptor, Joint p, Sequential p."""

    def __init__(self, dropout=0.1, prior=0.5, supported=(True, True, True, False)):
        super().__init__()
        self.register_buffer('prior', torch.tensor(float(prior)))
        self.register_buffer('supported', torch.as_tensor(supported, dtype=torch.bool))
        self.task_bias = nn.Parameter(torch.zeros(()))
        self.scenario_bias = nn.Embedding(4, 1)
        self.sample_gate = nn.Sequential(
            nn.Linear(7, 32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.scenario_bias.weight)
        nn.init.zeros_(self.sample_gate[-1].weight)
        nn.init.zeros_(self.sample_gate[-1].bias)

    def forward(self, inputs):
        peptide, receptor, joint, seq = inputs.detach().float().unbind(-1)
        scenario = 2 * peptide.long() + receptor.long()
        features = torch.stack((peptide, receptor, joint, seq, (joint - seq).abs(),
                                (2 * joint - 1).abs(), (2 * seq - 1).abs()), dim=-1)
        logit = (self.task_bias + self.scenario_bias(scenario).squeeze(-1)
                 + self.sample_gate(features).squeeze(-1))
        alpha = torch.where(self.supported[scenario], logit.sigmoid(), self.prior)
        return alpha * joint + (1 - alpha) * seq, alpha
