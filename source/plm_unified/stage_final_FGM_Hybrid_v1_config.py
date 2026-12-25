"""Training-only schedule for the Stage Final FGM model."""
from dataclasses import dataclass, field

from .config import SwanLabConfig
from .stage_final_config import load_stage_final_config
from .stage_final_FGM_config import StageFinalFGMConfig, StageFinalFGMSettings


@dataclass
class StageFinalFGMHybridSettings(StageFinalFGMSettings):
    joint_steps_per_cycle: int = 8
    ph_steps_per_cycle: int = 1


@dataclass
class StageFinalFGMHybridConfig(StageFinalFGMConfig):
    stage_name = 'stage_final_FGM_Hybrid_v1'
    settings_type = StageFinalFGMHybridSettings
    stage_final: StageFinalFGMHybridSettings = field(default_factory=StageFinalFGMHybridSettings)
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_FGM_Hybrid_v1',
        experiment_prefix='PLM-Stage_final_FGM_Hybrid_v1',
        tags=['ESMC-300M', 'TCR-BERT', 'FGM', 'stage_final_FGM_Hybrid_v1']))

    def validate(self):
        super().validate()
        for name, minimum in (('joint_steps_per_cycle', 1), ('ph_steps_per_cycle', 0)):
            value = getattr(self.stage_final, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')


def load_stage_final_FGM_Hybrid_v1_config(path):
    return load_stage_final_config(path, config_type=StageFinalFGMHybridConfig)
