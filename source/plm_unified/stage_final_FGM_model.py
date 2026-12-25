"""Stage Final model exposing the encoders targeted by FGM for each task."""
from .stage_final_model import StageFinalBindingModel

ARCHITECTURE = 'stage_final_FGM_v1'


class StageFinalFGMBindingModel(StageFinalBindingModel):
    architecture = ARCHITECTURE

    def fgm_modules(self, task):
        task = {'phla': 'ph', 'ptcr': 'pt'}.get(task, task)
        if task == 'ph':
            return {
                'peptide_encoder': self.peptide_encoder,
                'hla_encoder': self.hla_encoder,
            }
        if task == 'pt':
            return {
                'peptide_encoder': self.peptide_encoder,
                'tcr_encoder': self.tcr_encoder,
            }
        if task == 'pht':
            return {
                'peptide_encoder': self.peptide_encoder,
                'hla_encoder': self.hla_encoder,
                'tcr_encoder': self.tcr_encoder,
            }
        raise ValueError(f'Unknown task: {task}')
