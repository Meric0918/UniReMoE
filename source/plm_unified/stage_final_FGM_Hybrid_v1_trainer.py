"""Interleave complete Joint FGM updates with PH-branch-only FGM updates."""
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .stage_final_data import move_batch
from .stage_final_FGM_trainer import StageFinalFGMTrainer


def _ph_batches(joint_loader):
    """Reuse the exact limited dataset, with a separate deterministic sampler."""
    seed = joint_loader.generator.initial_seed() + 104729
    loader = DataLoader(
        joint_loader.dataset, batch_size=joint_loader.batch_size, shuffle=True,
        num_workers=joint_loader.num_workers, collate_fn=joint_loader.collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )
    while True:
        yield from loader


@dataclass
class _PHStats:
    attempts: int = 0
    steps: int = 0
    samples: int = 0
    clean: float = 0.0
    adversarial: float = 0.0
    gradient_norm: float = 0.0
    last_fgm: dict | None = None

    def summary(self, joint_steps):
        clean = self.clean / max(1, self.samples)
        adversarial = self.adversarial / max(1, self.samples)
        return {
            'joint_steps': joint_steps,
            'ph_steps': self.steps,
            'ph_attempts': self.attempts,
            'ph_samples': self.samples,
            'ph_clean_loss': clean,
            'ph_adversarial_loss': adversarial,
            'ph_gradient_norm': self.gradient_norm / max(1, self.steps),
            'ph_fgm': dict(self.last_fgm, clean_loss=clean, adversarial_loss=adversarial)
                      if self.last_fgm else {},
        }


class StageFinalFGMHybridTrainer(StageFinalFGMTrainer):
    training_mode = 'hybrid_ph_v1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        branches = (self.model.cross_attention, self.model.moe,
                    self.model.pooling, self.model.classifiers)
        self.ph_parameters = frozenset(p for branch in branches for p in branch['ph'].parameters())
        self.contract['schedule'] = {
            'mode': self.training_mode,
            'joint_steps_per_cycle': self.settings.joint_steps_per_cycle,
            'ph_steps_per_cycle': self.settings.ph_steps_per_cycle,
            'max_steps_per_epoch_scope': 'joint',
            'joint_budget': self.joint_steps_per_epoch,
            'total_budget': self.steps_per_epoch,
        }

    def _epoch_step_budget(self):
        # The parent builds the scheduler from the combined optimizer budget.
        self.joint_steps_per_epoch = super()._epoch_step_budget()
        cycles = self.joint_steps_per_epoch // self.settings.joint_steps_per_cycle
        return self.joint_steps_per_epoch + cycles * self.settings.ph_steps_per_cycle

    def _ph_step(self, raw, epoch, stats):
        self.optimizer.zero_grad(set_to_none=True)
        batch = move_batch(raw, self.device)
        _, result, info = self._forward_with_fgm('ph', batch, epoch)
        stats.attempts += 1
        if not result.valid_labels:
            return
        stats.last_fgm = info
        stats.samples += result.valid_labels
        stats.clean += info['clean_loss'] * result.valid_labels
        stats.adversarial += info['adversarial_loss'] * result.valid_labels

        # FGM needs encoder gradients until restore. None then excludes both
        # AdamW weight decay and momentum, as well as clipping and AMP checks.
        norms = []
        for param in self.model.parameters():
            if param not in self.ph_parameters:
                param.grad = None
            elif param.grad is not None:
                norms.append(param.grad.detach().float().norm())
        if not norms:
            raise RuntimeError('PH step has valid labels but no PH branch gradients')
        norm = torch.stack(norms).norm() / self.scaler.get_scale()
        if self._optimizer_step():
            stats.steps += 1
            stats.gradient_norm += float(norm)

    def _train_batches(self, epoch, epoch_update=None):
        s = self.settings
        stats = _PHStats()
        batches = None

        def after_update(joint_steps, loaders):
            nonlocal batches
            if joint_steps % s.joint_steps_per_cycle == 0 and s.ph_steps_per_cycle:
                if batches is None:
                    batches = _ph_batches(loaders['ph'])
                for _ in range(s.ph_steps_per_cycle):
                    self._ph_step(next(batches), epoch, stats)
            if joint_steps % s.log_every_steps == 0:
                self._log_tracking({'hybrid': stats.summary(joint_steps)})

        training = super()._train_batches(
            epoch, epoch_update, joint_steps=self.joint_steps_per_epoch, after_update=after_update)
        summary = stats.summary(training['optimizer_steps'])
        training['training_mode'] = self.training_mode
        training['hybrid'] = summary
        training['optimizer_steps'] += stats.steps
        total_samples = sum(training['sampled_rows'].values()) + stats.samples
        training['samples_per_second'] = total_samples / max(training['seconds'], 1e-9)
        self._log_tracking({'hybrid': summary})
        return training
