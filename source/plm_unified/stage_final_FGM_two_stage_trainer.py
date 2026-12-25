"""Two-stage Stage Final FGM: PH/PT pretraining, then PH/PT/PHT training."""
from copy import deepcopy

from .stage_final_FGM_trainer import (
    StageFinalFGMSequentialTrainer,
    StageFinalFGMTrainer,
)
from .stage_final_two_stage_trainer import (
    StageFinalTwoStageTrainer,
    _PhaseMetadata,
)


class _AlternatingTrainer(_PhaseMetadata, StageFinalFGMSequentialTrainer):
    phase = 1
    tasks = ('ph', 'pt')
    training_mode = 'alternating'


class _JointTrainer(_PhaseMetadata, StageFinalFGMTrainer):
    phase = 2


class _SequentialTrainer(_PhaseMetadata, StageFinalFGMSequentialTrainer):
    phase = 2


class StageFinalFGMTwoStageTrainer(StageFinalTwoStageTrainer):
    """Mirror the baseline two-stage lifecycle with FGM phase trainers."""

    def _create_phase(self, phase, phase_one=None):
        config = deepcopy(self.config)
        if phase == 1:
            config.stage_final.patience = 10
        cls = _AlternatingTrainer if phase == 1 else (
            _JointTrainer if self.second_stage_mode == 'joint' else _SequentialTrainer)
        from .stage_final_checkpoint import training_contract
        contract = training_contract(
            self.config, self.data_fingerprint, {})['training']
        return cls(self.model, config, self.datasets, self.caches,
                   self.data_fingerprint, self.run_dir / f'phase{phase}',
                   tracker=self._tracker, pipeline_contract=contract,
                   second_stage_mode=self.second_stage_mode,
                   phase_one=phase_one)
