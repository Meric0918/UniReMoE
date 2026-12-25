"""Stage Final with a learned, fixed-budget split between consistency losses."""
from dataclasses import dataclass, field
import math

import torch
from torch import nn

from .config import SwanLabConfig
from .stage_final_config import StageFinalConfig, load_stage_final_config
from .stage_final_loss import compute_stage_final_loss
from .stage_final_model import StageFinalBindingModel


@dataclass
class StageFinalPTConsisDiffConfig(StageFinalConfig):
    stage_name = 'stage_final_PT_consis_diff'
    architecture = 'stage_final_PT_consis_diff_v1'
    extra_model_settings = ('consistency_margin', 'hierarchy_lambda', 'pt_implication_lambda')
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_PT_consis_diff',
        experiment_prefix='PLM-Stage_final_PT_consis_diff',
        tags=['ESMC-300M', 'TCR-BERT', 'stage_final_PT_consis_diff']))

    def validate(self):
        super().validate()
        s = self.stage_final
        if s.consistency_margin != 0.05:
            raise ValueError('stage_final_PT_consis_diff requires consistency_margin=0.05')
        if (s.hierarchy_lambda, s.pt_implication_lambda) != (0.05, 0.03):
            raise ValueError('Initial hierarchy_lambda and pt_implication_lambda must be 0.05 and 0.03')


def load_stage_final_PT_consis_diff_config(path):
    return load_stage_final_config(path, config_type=StageFinalPTConsisDiffConfig)


class StageFinalPTConsisDiffBindingModel(StageFinalBindingModel):
    architecture = StageFinalPTConsisDiffConfig.architecture

    def __init__(self, config):
        super().__init__(config)
        # Subtract the two floors from the initial weights to get the sigmoid odds.
        self.consistency_logit = nn.Parameter(torch.tensor(math.log(0.045 / 0.025), dtype=torch.float32))

    def consistency_weights(self):
        share = self.consistency_logit.float().sigmoid()
        return {'hierarchy': 0.005 + 0.07 * share,
                'pt_implication': 0.005 + 0.07 * (1 - share)}

    def compute_loss(self, output, labels, masks, *, task, settings, epoch):
        return compute_stage_final_loss(output, labels, masks, task=task, settings=settings, epoch=epoch,
                                        consistency_weights=self.consistency_weights)

    @torch.no_grad()
    def consistency_weight_report(self, ramp):
        base = {name: float(value) for name, value in self.consistency_weights().items()}
        return {'base': base, 'effective': {k: ramp * v for k, v in base.items()},
                'ramp': ramp, 'margin': self.consistency_margin}
