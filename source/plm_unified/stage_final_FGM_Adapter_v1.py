"""Single-backbone PH/PT residual adapters. Triplet methods stay on frozen Joint."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn

from .stage_final_config import parse_stage_final_config
from .stage_final_FGM_config import StageFinalFGMConfig
from .stage_final_FGM_Gate_v1 import GateSettings, RECEPTOR
from .stage_final_FGM_model import StageFinalFGMBindingModel

STAGE = 'stage_final_FGM_Adapter_v1'
VARIANTS = ('E4', 'E5', 'E6', 'E7', 'E8')


@dataclass
class Settings(GateSettings):
    variant: str = 'E7'
    bottleneck: int = 64
    gate_hidden: int = 64
    gate_bias: float = -2.0
    temperature: float = 2.0
    gate_learning_rate: float = 1e-3
    regularization: float = 1e-3
    max_scenario_drop: float = 0.005

    @property
    def gated(self):
        return self.variant in ('E6', 'E7', 'E8')

    def validate(self):
        super().validate()
        if self.variant not in VARIANTS:
            raise ValueError(f'Unknown variant {self.variant}')
        for k in ('bottleneck', 'gate_hidden'):
            if type(getattr(self, k)) is not int or getattr(self, k) < 1:
                raise ValueError(f'{k} must be a positive integer')
        for k in ('temperature', 'gate_learning_rate'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError(f'{k} must be positive and finite')
        if not math.isfinite(self.gate_bias) or not 0 <= self.max_scenario_drop <= 1:
            raise ValueError('Invalid gate bias or maximum scenario drop')


class SampleGate(nn.Module):
    def __init__(self, dim, settings):
        super().__init__()
        self.use_routes = settings.variant != 'E8'
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim + (5 if self.use_routes else 1), settings.gate_hidden),
            nn.GELU(), nn.Dropout(settings.dropout), nn.Linear(settings.gate_hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, settings.gate_bias)

    def forward(self, pooled, routes, joint):
        inputs = [self.norm(pooled)]
        if self.use_routes:
            inputs.append(routes)
        inputs.append(joint.sigmoid().unsqueeze(-1))
        return self.net(torch.cat(inputs, dim=-1)).squeeze(-1).sigmoid()


class ScalarGate(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(bias)))

    def forward(self, pooled, routes, joint):
        return self.bias.sigmoid().expand_as(joint)


class ResidualBranch(nn.Module):
    """A branch has no reference to the teacher, labels, split or entity indices."""
    def __init__(self, dim, settings):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, settings.bottleneck), nn.GELU(),
            nn.Dropout(settings.dropout), nn.Linear(settings.bottleneck, dim))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.gate = None
        if settings.gated:
            self.gate = (ScalarGate(settings.gate_bias) if settings.variant == 'E6'
                         else SampleGate(dim, settings))

    def forward(self, pooled, routes, joint, *, unit_gate=False):
        # Keep the small trainable branch in FP32 even under the PLM autocast context.
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            h = pooled.float()
            residual = self.adapter(h)
            if unit_gate or self.gate is None:
                weight = torch.ones_like(joint, dtype=torch.float32)
            else:
                weight = self.gate(h, routes.float(), joint.float())
            return h + weight[:, None] * residual, weight, residual.norm(dim=-1)


class AdapterBindingModel(StageFinalFGMBindingModel):
    """Only pair forward is adapted. forward_all and forward_triplet use Joint._triplet."""
    architecture = STAGE

    def __init__(self, config, settings, enabled):
        super().__init__(config)
        self.requires_grad_(False)
        self.enabled = frozenset(enabled)
        if not self.enabled.issubset(RECEPTOR):
            raise ValueError('Only PH/PT adapters can be enabled')
        self.branches = nn.ModuleDict({
            t: ResidualBranch(config.model.model_dim, settings) for t in RECEPTOR})
        self.eval()

    def train(self, mode=True):
        super().train(False)
        self.branches.train(mode)
        return self

    def forward(self, task, peptide_hidden, peptide_mask, receptor_hidden, receptor_mask,
                *, return_attention=False, return_features=False):
        task = {'phla': 'ph', 'ptcr': 'pt'}.get(task, task)
        active = task in self.enabled
        out = super().forward(task, peptide_hidden, peptide_mask, receptor_hidden, receptor_mask,
                              return_attention=return_attention,
                              return_features=return_features or active)
        if active:
            h, gate, norm = self.branches[task](
                out.features[task], out.routing[task], out.logits[task])
            out.logits[task] = self.classifiers[task](h).squeeze(-1)
            out.adapter_gate, out.adapter_norm = gate, norm
            if return_features:
                out.features[task] = h
            else:
                out.features.pop(task)
        return out


def load_export(path, device='cpu'):
    """Return (model, thresholds) using only the exported checkpoint and model code."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state.get('architecture'), state.get('format_version'), state.get('role')) != (STAGE, 1, 'best'):
        raise ValueError(f'Expected an exported {STAGE} checkpoint')
    config = parse_stage_final_config(Path(path).resolve(), state['config'], StageFinalFGMConfig)
    settings = Settings(**state['settings'])
    settings.validate()
    model = AdapterBindingModel(config, settings, state['enabled'])
    model.load_state_dict(state['model'], strict=True)
    model.temperature = state['temperature']
    thresholds = state['thresholds']
    if (set(thresholds) != {'ph', 'pt', 'pht'} or
            any(not 0 <= v <= 1 for v in thresholds.values()) or
            not math.isfinite(model.temperature) or model.temperature <= 0):
        raise ValueError('Invalid exported thresholds or routing temperature')
    return model.requires_grad_(False).to(device).eval(), thresholds
