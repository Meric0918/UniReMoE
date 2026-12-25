"""Hard per-sample PT transfer and consistency switches selected by a frozen MLP."""
from dataclasses import dataclass, field
from pathlib import Path
import torch
from .stage_final_config import StageFinalConfig, StageFinalSettings, load_stage_final_config
from .stage_final_model import StageFinalBindingModel
from .stage_MOE_PT_model import StageMOEPTOutput
from .stage_MOE_model import masked_mean
from .stage_MOE_consis_loss import compute_stage_MOE_consis_loss
from .stage_final_manual_selector import FrozenSelector

DEFAULT_SELECTOR = '/home/mjp/Project/PLM/UnifyImmun/reports/model_selection_mlp_triplet_2688_res1024_ep500_pat50_20261127/best_model.pt'

@dataclass
class StageFinalManualSettings(StageFinalSettings):
    selector_checkpoint: str = DEFAULT_SELECTOR
    eval_use_selector: bool = False
    consistency_enabled: bool = True

@dataclass
class StageFinalManualConfig(StageFinalConfig):
    stage_name = 'stage_final_manual'
    architecture = 'stage_final_manual_v1'
    settings_type = StageFinalManualSettings
    stage_final: StageFinalManualSettings = field(default_factory=StageFinalManualSettings)

    def validate(self):
        super().validate()
        for name in ('eval_use_selector', 'consistency_enabled'):
            if type(getattr(self.stage_final, name)) is not bool:
                raise ValueError(name + ' must be boolean')
        if not isinstance(self.stage_final.selector_checkpoint, str) or not self.stage_final.selector_checkpoint:
            raise ValueError('selector_checkpoint must be a nonempty path')


def load_stage_final_manual_config(path):
    config = load_stage_final_config(path, config_type=StageFinalManualConfig)
    value = Path(config.stage_final.selector_checkpoint).expanduser()
    config.stage_final.selector_checkpoint = str((Path(path).resolve().parent / value).resolve())
    return config

@dataclass
class StageFinalManualOutput(StageMOEPTOutput):
    residue_beta: torch.Tensor | None = None
    selector_classes: torch.Tensor | None = None
    sample_fusion_gate: torch.Tensor | None = None
    sample_constraint_gate: torch.Tensor | None = None

class StageFinalManualBindingModel(StageFinalBindingModel):
    architecture = StageFinalManualConfig.architecture

    def __init__(self, config):
        super().__init__(config)
        self.settings = config.stage_final
        embedded = getattr(config, '_manual_checkpoint', None)
        self.selector = FrozenSelector(None if embedded is not None else self.settings.selector_checkpoint)
        if embedded is not None:
            self.selector.load_state_dict({k.removeprefix('selector.'): v for k,v in embedded['model'].items()
                                           if k.startswith('selector.')}, strict=True)

    def switches(self, *inputs):
        if self.training or self.settings.eval_use_selector:
            classes = self.selector(*inputs)
            return classes, classes != 2, classes != 1
        n = inputs[0].shape[0]
        device = inputs[0].device
        return (None, torch.full((n,), self.settings.pt_fusion_enabled, device=device, dtype=torch.bool),
                torch.full((n,), self.settings.consistency_enabled, device=device, dtype=torch.bool))

    def compute_loss(self, output, labels, masks, *, task, settings, epoch):
        return compute_stage_MOE_consis_loss(output, labels, masks, task=task, settings=settings,
            epoch=epoch, consistency_mask=output.sample_constraint_gate.bool() if task == 'pht' else None)

    def _triplet(self, peptide_hidden, peptide_mask, hla_hidden, hla_mask, tcr_hidden, tcr_mask,
                 *, all_heads, return_attention=False, return_features=False):
        classes, fusion_mask, constraint_mask = self.switches(
            peptide_hidden, peptide_mask, hla_hidden, hla_mask, tcr_hidden, tcr_mask)
        p = self.peptide_encoder(peptide_hidden, peptide_mask)
        h = self.hla_encoder(hla_hidden, hla_mask)
        t = self.tcr_encoder(tcr_hidden, tcr_mask)
        pm, hm, tm = masked_mean(p, peptide_mask), masked_mean(h, hla_mask), masked_mean(t, tcr_mask)
        output = StageFinalManualOutput({}, {}, selector_classes=classes,
            sample_fusion_gate=fusion_mask.float(), sample_constraint_gate=constraint_mask.float())
        zph = self._branch('ph', p, h, peptide_mask, hla_mask, [pm, hm], output,
                           return_attention, return_features, classify=all_heads)
        zpt = self._branch('pt', p, t, peptide_mask, tcr_mask, [pm, tm], output,
                           return_attention, return_features, classify=all_heads)
        hidden, weights = self.cross_attention['pht'](zph, t, peptide_mask, tcr_mask, return_attention)
        output.fusion_alpha = fusion_mask.float()
        fused, output.fusion_beta = self.fusion(hidden, zpt, hm, peptide_mask, alpha=output.fusion_alpha)
        output.residue_beta = output.fusion_beta
        output.fusion_beta = output.fusion_beta * output.fusion_alpha[:, None]
        context = torch.cat([masked_mean(fused, peptide_mask), pm, hm, tm], -1)
        sequence, gates = self.moe['pht'](fused, context, peptide_mask, self.shared_experts, self.temperature)
        output.routing['pht'] = gates
        pooled, pool_weights = self.pooling['pht'](sequence, peptide_mask)
        output.logits['pht'] = self.classifiers['pht'](pooled).squeeze(-1)
        if return_attention:
            output.attention['pht'] = weights
            output.pooling_weights['pht'] = pool_weights
        if return_features:
            output.features['pht'] = pooled
        return output
