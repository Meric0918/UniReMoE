"""Stage Final with encoder-targeted FGM (Fast Gradient Method)."""
from dataclasses import dataclass, field
import math

from .config import SwanLabConfig
from .stage_final_config import (
    StageFinalConfig,
    StageFinalSettings,
    load_stage_final_config,
)


@dataclass
class StageFinalFGMSettings(StageFinalSettings):
    """Encoder FGM settings layered on the unchanged Stage Final objective."""

    fgm_epsilon: float = 0.5
    ph_fgm_epsilon: float | None = None
    pt_fgm_epsilon: float | None = None
    pht_fgm_epsilon: float | None = None
    ph_adversarial_loss_weight: float = 0.25
    pt_adversarial_loss_weight: float = 0.25
    pht_adversarial_loss_weight: float = 0.25
    adversarial_warmup_epochs: int = 2

    def adversarial_ramp(self, epoch: int) -> float:
        """Linearly ramp the adversarial weight over the first epochs."""
        if self.adversarial_warmup_epochs <= 0:
            return 1.0
        return min(max(epoch, 0) / self.adversarial_warmup_epochs, 1.0)


@dataclass
class StageFinalFGMConfig(StageFinalConfig):
    stage_name = 'stage_final_FGM'
    architecture = 'stage_final_FGM_v1'
    objective_fields = (
        'aux_ph_weight', 'aux_pt_weight', 'hierarchy_lambda',
        'pt_implication_lambda', 'consistency_margin',
        'ph_adversarial_loss_weight', 'pt_adversarial_loss_weight',
        'pht_adversarial_loss_weight',
    )
    settings_type = StageFinalFGMSettings
    stage_final: StageFinalFGMSettings = field(default_factory=StageFinalFGMSettings)
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_FGM', experiment_prefix='PLM-Stage_final_FGM',
        tags=['ESMC-300M', 'TCR-BERT', 'FGM', 'stage_final_FGM']))

    @property
    def stage_final_FGM(self):
        return self.stage_final

    def validate(self):
        super().validate()
        s = self.stage_final
        if not math.isfinite(s.fgm_epsilon) or s.fgm_epsilon <= 0:
            raise ValueError('fgm_epsilon must be finite and positive')
        for name in ('ph_fgm_epsilon', 'pt_fgm_epsilon', 'pht_fgm_epsilon'):
            value = getattr(s, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive or null')
        if (not isinstance(s.adversarial_warmup_epochs, int)
                or isinstance(s.adversarial_warmup_epochs, bool)
                or s.adversarial_warmup_epochs < 0):
            raise ValueError('adversarial_warmup_epochs must be a nonnegative integer')


def load_stage_final_FGM_config(path):
    return load_stage_final_config(path, config_type=StageFinalFGMConfig)
