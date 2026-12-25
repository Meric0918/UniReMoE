"""PH/PT fusion with fixed FGM experts and sample-level MoE statistics."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .stage_final_FGM_Gate_v1 import GateSettings

STAGE = 'stage_final_FGM_Gate_MOE_v2'
MODES = ('joint', 'sequential')
STATS = tuple(f'{m}_{stat}' for m in MODES for stat in ('shared_fraction', 'routing_entropy'))
FEATURES = ('peptide_seen', 'receptor_seen', 'p_joint', 'p_sequential',
            'disagreement', 'joint_confidence', 'sequential_confidence', *STATS)
SMOKE_LIMITS = {'train': 2048, 'validation': 512}


@dataclass
class Settings(GateSettings):
    permutations: int = 20
    permutation_seed: int = 42
    smoke: bool = False

    def validate(self):
        super().validate()
        if type(self.permutations) is not int or self.permutations < 1:
            raise ValueError('permutations must be a positive integer')
        if type(self.permutation_seed) is not int or self.permutation_seed < 0:
            raise ValueError('permutation_seed must be a nonnegative integer')
        if self.smoke and (self.max_epochs > 2 or self.permutations > 3):
            raise ValueError('Smoke runs are limited to two epochs and three shuffles')


def routing_statistics(routes):
    """[N,2,4] in Joint,Sequential order. BranchMoE puts both shared experts first."""
    r = np.asarray(routes, dtype=np.float64)
    if (r.ndim != 3 or r.shape[1:] != (2, 4) or not np.isfinite(r).all()
            or np.any((r < 0) | (r > 1))
            or not np.allclose(r.sum(-1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Invalid expert routing probabilities, expected [N,2,4] simplices')
    shared = r[..., :2].sum(-1)
    entropy = -(r * np.log(np.maximum(r, 1e-12))).sum(-1) / np.log(4.)
    return np.stack((shared, entropy), axis=-1).reshape(-1, 4).clip(0, 1).astype(np.float32)


class RoutingGate(nn.Module):
    """The first four input columns are exactly the v1 inputs. The next four are STATS."""

    def __init__(self, dropout=0.1, prior=0.5, supported=(True, True, True, False)):
        super().__init__()
        self.register_buffer('prior', torch.tensor(float(prior)))
        self.register_buffer('supported', torch.as_tensor(supported, dtype=torch.bool))
        self.task_bias = nn.Parameter(torch.zeros(()))
        self.scenario_bias = nn.Embedding(4, 1)
        self.sample_gate = nn.Sequential(
            nn.Linear(len(FEATURES), 32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.scenario_bias.weight)
        nn.init.zeros_(self.sample_gate[-1].weight)
        nn.init.zeros_(self.sample_gate[-1].bias)

    def forward(self, inputs):
        x = inputs.detach().float()
        peptide, receptor, joint, seq = x[:, :4].unbind(-1)
        scenario = 2 * peptide.long() + receptor.long()
        derived = torch.stack(((joint - seq).abs(), (2 * joint - 1).abs(),
                               (2 * seq - 1).abs()), dim=-1)
        features = torch.cat((x[:, :4], derived, x[:, 4:]), dim=-1)
        logit = (self.task_bias + self.scenario_bias(scenario).squeeze(-1)
                 + self.sample_gate(features).squeeze(-1))
        alpha = torch.where(self.supported[scenario], logit.sigmoid(), self.prior)
        return alpha * joint + (1 - alpha) * seq, alpha
