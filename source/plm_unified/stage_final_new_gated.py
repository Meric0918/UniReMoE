"""Sample-gated PT transfer and PH–PHT hierarchy for PH-supervised triplets."""
from dataclasses import dataclass, field

from .config import SwanLabConfig
from .stage_final_config import load_stage_final_config
from .stage_final_gated_config import SampleGateSettings
from .stage_final_gated_model import StageFinalGatedBindingModel
from .stage_final_new import StageFinalNewConfig, StageFinalNewSettings, compute_stage_final_new_loss


@dataclass
class StageFinalNewGatedSettings(StageFinalNewSettings, SampleGateSettings):
    pass


@dataclass
class StageFinalNewGatedConfig(StageFinalNewConfig):
    stage_name = 'stage_final_new_gated'
    architecture = 'stage_final_new_gated_v1'
    settings_type = StageFinalNewGatedSettings
    extra_model_settings = ('sample_fusion_enabled', 'sample_constraint_enabled', 'sample_gate_hidden_dim',
                            'sample_fusion_init', 'constraint_gate_floor')
    stage_final: StageFinalNewGatedSettings = field(default_factory=StageFinalNewGatedSettings)
    swanlab: SwanLabConfig = field(default_factory=lambda: SwanLabConfig(
        mode='disabled', group='plm-stage_final_new_gated', experiment_prefix='PLM-Stage_final_new_gated',
        tags=['ESMC-300M', 'TCR-BERT', 'stage_final_new_gated']))

    @property
    def stage_final_new_gated(self):
        return self.stage_final

    def validate(self):
        super().validate()
        self.stage_final.validate_sample_gates()


def load_stage_final_new_gated_config(path):
    return load_stage_final_config(path, config_type=StageFinalNewGatedConfig)


class StageFinalNewGatedBindingModel(StageFinalGatedBindingModel):
    architecture = StageFinalNewGatedConfig.architecture
    ph_only_triplets = True
    compute_loss = staticmethod(compute_stage_final_new_loss)
