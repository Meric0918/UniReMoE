"""PH/PT alternating pretraining followed by joint or sequential Stage Final training."""
from copy import deepcopy
from pathlib import Path

from .stage_final_checkpoint import load_checkpoint
from .stage_final_evaluation import write_json
from .stage_final_trainer import StageFinalTrainer
from .stage_final_sequential_trainer import StageFinalSequentialTrainer


class _PhaseMetadata:
    def __init__(self, *args, pipeline_contract, second_stage_mode, phase_one=None, **kwargs):
        self.second_stage_mode = second_stage_mode
        self.phase_one = phase_one
        super().__init__(*args, **kwargs)
        self.contract['two_stage'] = {
            'phase': self.phase, 'tasks': list(self.tasks),
            'second_stage_mode': second_stage_mode,
            'second_stage_training': pipeline_contract,
            'first_stage_patience': 10, 'transition': 'best_weights_reset_optimizer',
        }

    def _payload(self, evaluation, role):
        return {**super()._payload(evaluation, role), 'training_pipeline': 'two_stage',
                'phase': self.phase, 'tasks': list(self.tasks),
                'second_stage_mode': self.second_stage_mode, 'phase_one': self.phase_one}

    def _log_tracking(self, values):
        super()._log_tracking({f'phase{self.phase}': values})


class _AlternatingTrainer(_PhaseMetadata, StageFinalSequentialTrainer):
    phase = 1
    tasks = ('ph', 'pt')
    training_mode = 'alternating'


class _JointTrainer(_PhaseMetadata, StageFinalTrainer):
    phase = 2


class _SequentialTrainer(_PhaseMetadata, StageFinalSequentialTrainer):
    phase = 2


class StageFinalTwoStageTrainer:
    """Each phase has its own last/best checkpoints; resume either phase's last.pt.

    A completed phase-one last checkpoint is also a durable transition point:
    resuming it reloads its best weights and starts phase two deterministically.
    """

    def __init__(self, model, config, datasets, caches, data_fingerprint, run_dir, *,
                 second_stage_mode='joint', tracker=None):
        if second_stage_mode not in ('joint', 'sequential'):
            raise ValueError('second_stage_mode must be joint or sequential')
        self.model, self.config = model, config
        self.datasets, self.caches = datasets, caches
        self.data_fingerprint = data_fingerprint
        self.run_dir = Path(run_dir)
        self.second_stage_mode = second_stage_mode
        self.training_mode = f'two_stage_{second_stage_mode}'
        self._tracker = tracker
        self.active = self._create_phase(1)

    def _create_phase(self, phase, phase_one=None):
        config = deepcopy(self.config)
        if phase == 1:
            config.stage_final.patience = 10
        cls = _AlternatingTrainer if phase == 1 else (
            _JointTrainer if self.second_stage_mode == 'joint' else _SequentialTrainer)
        # Use the same resume contract exclusions as the existing trainer.
        from .stage_final_checkpoint import training_contract
        contract = training_contract(self.config, self.data_fingerprint, {})['training']
        return cls(self.model, config, self.datasets, self.caches, self.data_fingerprint,
                   self.run_dir / f'phase{phase}', tracker=self._tracker,
                   pipeline_contract=contract, second_stage_mode=self.second_stage_mode,
                   phase_one=phase_one)

    @property
    def tracker(self):
        return self._tracker

    @tracker.setter
    def tracker(self, value):
        self._tracker = value
        self.active.tracker = value

    @property
    def swanlab_run_id(self):
        return self.active.swanlab_run_id

    @property
    def epoch(self):
        return self.active.epoch

    @property
    def global_step(self):
        return self.active.global_step

    @property
    def history(self):
        if self.active.phase == 1:
            return {'phase1': self.active.history, 'phase2': []}
        return {'phase1': self.active.phase_one['history'], 'phase2': self.active.history}

    def restore_checkpoint(self, checkpoint):
        if (checkpoint.get('training_pipeline') != 'two_stage'
                or checkpoint.get('second_stage_mode') != self.second_stage_mode):
            raise ValueError('Resume two-stage training mode mismatch')
        phase = checkpoint['phase']
        if phase not in (1, 2):
            raise ValueError('Invalid two-stage checkpoint phase')
        self.active = self._create_phase(phase, checkpoint.get('phase_one'))
        self.active.restore_checkpoint(checkpoint)

    def resume(self, path):
        self.restore_checkpoint(load_checkpoint(path, config=self.config, role='last'))

    def _start_second_phase(self):
        first = self.active
        best = first.best_payload
        self.model.load_state_dict(best['model'], strict=True)
        self.model.temperature = self.config.stage_final.temperature(1)
        summary = {'best_epoch': best['epoch'], 'best_score': first.best_score,
                   'completed_epoch': first.epoch, 'global_step': first.global_step,
                   'history': first.history}
        self.active = self._create_phase(2, summary)
        self.active.global_step = first.global_step
        self.active.swanlab_run_id = first.swanlab_run_id

    def fit(self, *, resume=None, stop_after_phase=None, stop_after_epoch=None):
        """Optional stops support bounded runs without marking a phase complete."""
        if resume:
            self.resume(resume)
        if self.active.phase == 1:
            self.active.fit(stop_after_epoch=stop_after_epoch)
            complete = (self.active.epoch >= self.active.settings.max_epochs
                        or self.active.bad_epochs >= self.active.settings.patience)
            if not complete or stop_after_phase == 1:
                write_json(self.run_dir / 'history.json', self.history)
                return self.history
            self._start_second_phase()
        self.active.fit(stop_after_epoch=stop_after_epoch)
        write_json(self.run_dir / 'history.json', self.history)
        return self.history
