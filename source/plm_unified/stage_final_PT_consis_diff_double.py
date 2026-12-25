"""Learned fixed-budget weights and separate bounded margins for Stage Final."""
from copy import deepcopy
from dataclasses import dataclass, field, fields
import math

import torch
from torch import nn

from .config import SwanLabConfig
from .stage_final_config import StageFinalSettings, load_stage_final_config
from .stage_final_FGM_config import StageFinalFGMConfig, StageFinalFGMSettings
from .stage_final_FGM_model import StageFinalFGMBindingModel
from .stage_final_loss import compute_stage_final_loss


WEIGHT_TOTAL = 0.10
WEIGHT_FLOOR = 0.005
MARGIN_LIMIT = 0.15


@dataclass
class StageFinalPTConsisDiffDoubleSettings(StageFinalFGMSettings):
    fgm_enabled: bool = True
    hierarchy_lambda: float = 0.0625
    pt_implication_lambda: float = 0.0375
    hierarchy_margin_init: float = 0.03
    pt_implication_margin_init: float = 0.07
    margin_rho: float = 1.0


@dataclass
class StageFinalPTConsisDiffDoubleConfig(StageFinalFGMConfig):
    stage_name = 'stage_final_PT_consis_diff_double'
    architecture = 'stage_final_PT_consis_diff_double_v1'
    settings_type = StageFinalPTConsisDiffDoubleSettings
    stage_final: StageFinalPTConsisDiffDoubleSettings = field(default_factory=settings_type)
    extra_model_settings = ('hierarchy_lambda', 'pt_implication_lambda', 'hierarchy_margin_init',
                            'pt_implication_margin_init', 'consistency_margin')
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_PT_consis_diff_double',
        experiment_prefix='PLM-Stage_final_PT_consis_diff_double',
        tags=['ESMC-300M', 'TCR-BERT', 'stage_final_PT_consis_diff_double']))

    def validate(self):
        super().validate()
        s = self.stage_final
        if not isinstance(s.fgm_enabled, bool):
            raise ValueError('fgm_enabled must be boolean')
        if min(s.hierarchy_lambda, s.pt_implication_lambda) <= WEIGHT_FLOOR or not math.isclose(
                s.hierarchy_lambda + s.pt_implication_lambda, WEIGHT_TOTAL, rel_tol=1e-9):
            raise ValueError('Initial weights must exceed 0.005 and sum to 0.10')
        if not 0 < s.hierarchy_margin_init < s.pt_implication_margin_init < MARGIN_LIMIT:
            raise ValueError('Initial margins must satisfy 0 < PH < PT < 0.15')
        if s.consistency_margin != 0.05:
            raise ValueError('The fixed reference consistency_margin must be 0.05')
        if not math.isfinite(s.margin_rho) or s.margin_rho < 0:
            raise ValueError('margin_rho must be finite and nonnegative')

    def prepare_resume(self, checkpoint):
        """Continue pre-FGM runs with their original optimizer and task schedule."""
        saved = checkpoint['config'][self.stage_name]
        if 'fgm_enabled' in saved:
            return
        fgm_fields = {f.name for f in fields(StageFinalFGMSettings)} - {f.name for f in fields(StageFinalSettings)}
        if fgm_fields.intersection(saved):
            raise ValueError('Incomplete FGM settings in checkpoint')
        self.stage_final.fgm_enabled = False
        # A saved best payload may share its contract with last.pt.
        contract = deepcopy(checkpoint['contract'])
        training_settings = [contract['training']]
        if 'two_stage' in contract:
            training_settings.append(contract['two_stage']['second_stage_training'])
        for settings in training_settings:
            for key in fgm_fields | {'fgm_enabled'}:
                settings.setdefault(key, getattr(self.stage_final, key))
        checkpoint['contract'] = contract
        print('Resuming a pre-FGM diff_double checkpoint with FGM disabled.', flush=True)


def load_stage_final_PT_consis_diff_double_config(path):
    return load_stage_final_config(path, config_type=StageFinalPTConsisDiffDoubleConfig)


class StageFinalPTConsisDiffDoubleBindingModel(StageFinalFGMBindingModel):
    architecture = StageFinalPTConsisDiffDoubleConfig.architecture

    def __init__(self, config):
        super().__init__(config)
        s = config.stage_final
        self.weight_logit = nn.Parameter(torch.tensor(math.log(
            (s.hierarchy_lambda - WEIGHT_FLOOR) / (s.pt_implication_lambda - WEIGHT_FLOOR)), dtype=torch.float32))
        self.initial_margins = {'hierarchy': s.hierarchy_margin_init,
                                'pt_implication': s.pt_implication_margin_init}
        self.margin_logits = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(math.log(m / (MARGIN_LIMIT - m)), dtype=torch.float32))
            for name, m in self.initial_margins.items()})

    def epoch_consistency_parameters(self):
        return (self.weight_logit, *self.margin_logits.values())

    def consistency_weights(self):
        ph = WEIGHT_FLOOR + (WEIGHT_TOTAL - 2 * WEIGHT_FLOOR) * self.weight_logit.float().sigmoid()
        return {'hierarchy': ph, 'pt_implication': WEIGHT_TOTAL - ph}

    def consistency_margins(self):
        return {name: MARGIN_LIMIT * logit.float().sigmoid() for name, logit in self.margin_logits.items()}

    def compute_loss(self, output, labels, masks, *, task, settings, epoch):
        margins = self.consistency_margins() if task == 'pht' else None
        result = compute_stage_final_loss(output, labels, masks, task=task, settings=settings, epoch=epoch,
                                          consistency_weights=self.consistency_weights, margins=margins)
        ramp = settings.consistency_ramp(epoch)
        if margins is not None and ramp > 0:
            for name, prefix in [('hierarchy', 'hierarchy'), ('pt_implication', 'pt')]:
                n = result.counts[prefix + '_positive'] + result.counts[prefix + '_negative']
                if n:
                    penalty = ramp * settings.margin_rho * (margins[name] - self.initial_margins[name]).square()
                    result.total = result.total + penalty
                    result.components[name + '_margin_penalty'] = penalty
                    result.counts[name + '_margin_penalty'] = n
            result.components['total'] = result.total
        return result

    @torch.no_grad()
    def consistency_weight_report(self, ramp):
        base = {name: float(value) for name, value in self.consistency_weights().items()}
        return {'base': base, 'effective': {name: ramp * w for name, w in base.items()}, 'ramp': ramp,
                'margins': {name: float(value) for name, value in self.consistency_margins().items()}}
