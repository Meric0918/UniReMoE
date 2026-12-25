"""Task gates for expert residuals and directed PH/PT/PHT supervision."""
from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import SwanLabConfig
from .stage_final_config import StageFinalConfig, StageFinalSettings, load_stage_final_config
from .stage_final_model import StageFinalBindingModel, TASKS
from .stage_final_loss import compute_stage_final_loss


@dataclass
class StageFinalGatedTaskSettings(StageFinalSettings):
    feature_task_gates: dict = field(default_factory=lambda: {'mode': 'learned'})
    supervision_task_gates: dict = field(default_factory=lambda: {'mode': 'learned'})


@dataclass
class StageFinalGatedTaskConfig(StageFinalConfig):
    stage_name = 'stage_final_gated_task'
    architecture = 'stage_final_gated_task_v1'
    settings_type = StageFinalGatedTaskSettings
    extra_model_settings = ('feature_task_gates', 'supervision_task_gates')
    stage_final: StageFinalGatedTaskSettings = field(default_factory=StageFinalGatedTaskSettings)
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_gated_task', experiment_prefix='PLM-Stage_final_gated_task',
        tags=['ESMC-300M', 'TCR-BERT', 'stage_final_gated_task']))

    def validate(self):
        super().validate()
        for name in self.extra_model_settings:
            gates = getattr(self.stage_final, name)
            if not isinstance(gates, dict) or gates.get('mode') not in ('learned', 'fixed'):
                raise ValueError(f'{name}.mode must be learned or fixed')
            if gates['mode'] == 'learned':
                if set(gates) != {'mode'}:
                    raise ValueError(f'{name}: learned gates start at one; only mode is allowed')
            else:
                if set(gates) != {'mode', *TASKS}:
                    raise ValueError(f'{name}: fixed gates require ph, pt and pht')
                for task in TASKS:
                    value = gates[task]
                    if type(value) not in (int, float) or not (0 <= value <= torch.finfo(torch.float32).max):
                        raise ValueError(f'{name}.{task} must be finite, nonnegative and fit in float32')


def load_stage_final_gated_task_config(path):
    return load_stage_final_config(path, config_type=StageFinalGatedTaskConfig)


class FeatureTaskGate(nn.Module):
    """One scalar per branch, applied after expert mixing and dropout."""
    def __init__(self, settings, task):
        super().__init__()
        if settings['mode'] == 'fixed':
            self.register_buffer('fixed_weight', torch.tensor(settings[task], dtype=torch.float32))
        else:
            self.logit = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))

    def forward(self):
        if hasattr(self, 'fixed_weight'):
            return self.fixed_weight
        return F.softplus(self.logit.float())


class StageFinalGatedTaskBindingModel(StageFinalBindingModel):
    architecture = StageFinalGatedTaskConfig.architecture

    def __init__(self, config):
        super().__init__(config)
        settings = config.stage_final
        for task in TASKS:
            self.moe[task].residual_gate = FeatureTaskGate(settings.feature_task_gates, task)
        supervision = settings.supervision_task_gates
        if supervision['mode'] == 'fixed':
            self.register_buffer('fixed_supervision_weights',
                                 torch.tensor([supervision[t] for t in TASKS], dtype=torch.float32))
        else:
            self.supervision_gate_logits = nn.Parameter(torch.zeros(len(TASKS)))

    def supervision_weights(self):
        if hasattr(self, 'fixed_supervision_weights'):
            weights = self.fixed_supervision_weights
        else:
            weights = 0.05 + 2.85 * self.supervision_gate_logits.float().softmax(dim=0)
        return dict(zip(TASKS, weights.unbind()))

    def compute_loss(self, output, labels, masks, *, task, settings, epoch):
        return compute_stage_final_loss(output, labels, masks, task=task, settings=settings,
                                       epoch=epoch, head_weights=self.supervision_weights())

    @torch.no_grad()
    def task_gate_report(self):
        return {'feature': {t: float(self.moe[t].residual_gate()) for t in TASKS},
                'supervision': {t: float(w) for t, w in self.supervision_weights().items()}}
