"""Stage Final training with FGM perturbation on the active task's encoders."""
from __future__ import annotations

import json
import time

import torch

from .fgm import ModuleFGM
from .stage_final_data import make_loader, move_batch
from .stage_final_evaluation import (
    autocast_context,
    RoutingStatistics,
    StageFusionStatistics,
)
from .stage_final_loss import LossStatistics
from .stage_final_model import TASKS, forward_batch
from .stage_final_sequential_trainer import StageFinalSequentialTrainer
from .stage_final_trainer import StageFinalTrainer


class FGMMixin:
    """Clean and adversarial passes that reuse the complete Stage Final loss."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fgm = ModuleFGM(self.model)

    def _adversarial_settings(self, task, epoch):
        s = self.settings
        epsilon = getattr(s, f'{task}_fgm_epsilon', None)
        epsilon = s.fgm_epsilon if epsilon is None else epsilon
        weight = float(getattr(s, f'{task}_adversarial_loss_weight'))
        ramp = s.adversarial_ramp(epoch)
        return float(epsilon), weight * ramp, ramp

    def _forward_task(self, task, batch, epoch):
        s = self.settings
        with autocast_context(self.device, s.mixed_precision):
            output = forward_batch(self.model, task, batch)
            result = self.model.compute_loss(
                output, batch['labels'], batch['masks'],
                task=task, settings=s, epoch=epoch)
        return output, result

    def _forward_with_fgm(self, task, batch, epoch):
        """Backpropagate clean and perturbed objectives, restoring the weights."""
        epsilon, weight, ramp = self._adversarial_settings(task, epoch)
        output, result = self._forward_task(task, batch, epoch)
        if not torch.isfinite(result.total):
            raise FloatingPointError(f'Non-finite {task} loss at epoch {epoch}')
        normalizer = 1.0 + weight
        if result.valid_labels:
            self.scaler.scale(result.total / normalizer).backward()
        info = {
            'epsilon': epsilon if weight > 0 else 0.0,
            'weight': weight,
            'ramp': ramp,
            'clean_loss': float(result.supervised.detach()),
            'adversarial_loss': 0.0,
            'attacked_parameters': 0,
        }
        if weight > 0 and result.valid_labels:
            try:
                fgm_stats = self.fgm.attack(self.model.fgm_modules(task), epsilon=epsilon)
                _, adversarial_result = self._forward_task(task, batch, epoch)
                if not torch.isfinite(adversarial_result.total):
                    raise FloatingPointError(
                        f'Non-finite adversarial {task} loss at epoch {epoch}')
                self.scaler.scale(
                    adversarial_result.total * weight / normalizer).backward()
                info['adversarial_loss'] = float(
                    adversarial_result.supervised.detach())
                # The existing 'total' component is the clean objective, including consistency.
                result.components['adversarial_total'] = adversarial_result.total.detach()
                result.components['combined_total'] = (
                    result.total.detach() + weight * adversarial_result.total.detach()) / normalizer
                info['attacked_parameters'] = fgm_stats.attacked_parameter_count
                info['mean_gradient_norm'] = fgm_stats.mean_gradient_norm / self.scaler.get_scale()
            finally:
                self.fgm.restore()
        return output, result, info

    def _fgm_summary(self, last, clean_sums, adversarial_sums, samples):
        return {
            task: dict(
                last[task],
                clean_loss=clean_sums[task] / max(samples[task], 1),
                adversarial_loss=adversarial_sums[task] / max(samples[task], 1),
            )
            for task in self.tasks
        }


class StageFinalFGMTrainer(FGMMixin, StageFinalTrainer):
    """Joint PH + PT + PHT microbatches with per-task FGM direction."""

    def _train_batches(self, epoch, epoch_update=None, *, joint_steps=None, after_update=None):
        """An optional hook runs only after an applied Joint optimizer update."""
        if joint_steps is None:
            joint_steps = self.steps_per_epoch
        s = self.settings
        self.model.train()
        self.model.temperature = s.temperature(epoch)
        loaders = {t: make_loader(self.datasets['train'][t], t, self.caches, s,
                                  training=True, epoch=epoch) for t in self.tasks}
        iterators = {t: iter(loader) for t, loader in loaders.items()}
        samples, sums = dict.fromkeys(self.tasks, 0), dict.fromkeys(self.tasks, 0.0)
        adversarial_sums = dict.fromkeys(self.tasks, 0.0)
        fgm_last = {
            task: {'epsilon': 0.0, 'weight': 0.0, 'ramp': 0.0,
                   'clean_loss': 0.0, 'adversarial_loss': 0.0,
                   'attacked_parameters': 0}
            for task in self.tasks
        }
        routing = RoutingStatistics()
        fusion = StageFusionStatistics()
        balance_sum = 0.0
        loss_statistics = LossStatistics()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.monotonic()
        successful_steps = 0
        for step in range(joint_steps):
            valid_count = 0
            combined = {}
            for task in self.tasks:
                try:
                    raw = next(iterators[task])
                except StopIteration:
                    iterators[task] = iter(loaders[task])
                    raw = next(iterators[task])
                batch = move_batch(raw, self.device)
                # Zero before each task so FGM only sees this task's gradient.
                self.optimizer.zero_grad(set_to_none=True)
                output, result, info = self._forward_with_fgm(task, batch, epoch)
                if result.valid_labels:
                    for parameter in self.model.parameters():
                        gradient = parameter.grad
                        if gradient is None:
                            continue
                        if parameter in combined:
                            combined[parameter].add_(gradient)
                        else:
                            combined[parameter] = gradient.detach().clone()
                valid_count += result.valid_labels
                samples[task] += result.valid_labels
                sums[task] += float(result.supervised.detach()) * result.valid_labels
                adversarial_sums[task] += info['adversarial_loss'] * result.valid_labels
                fgm_last[task] = info
                balance_sum += float(result.balance.detach())
                routing.update(output.routing)
                fusion.update(output, batch['peptide_mask'])
                loss_statistics.update(task, result)
            if combined:
                self.optimizer.zero_grad(set_to_none=True)
                for parameter, gradient in combined.items():
                    parameter.grad = gradient
            if valid_count and self._optimizer_step(epoch_update):
                successful_steps += 1
                if after_update is not None:
                    after_update(successful_steps, loaders)
            if (step + 1) % s.log_every_steps == 0:
                print(json.dumps({'epoch': epoch, 'step': step + 1,
                                  'steps': joint_steps,
                                  'loss': {t: sums[t] / max(samples[t], 1)
                                           for t in self.tasks}}), flush=True)
                self._log_tracking({'epoch': epoch, 'train_step': {
                    'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks},
                    'loss_details': loss_statistics.result(), **fusion.result(),
                    'temperature': self.model.temperature,
                    'fgm': self._fgm_summary(fgm_last, sums, adversarial_sums, samples),
                    'lr': {g['name']: g['lr'] for g in self.optimizer.param_groups}}})
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - start
        return {
            'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks},
            'sampled_rows': samples,
            'loss_details': loss_statistics.result(), **fusion.result(),
            'balance_loss': balance_sum / joint_steps,
            'routing': routing.result(),
            'temperature': self.model.temperature,
            'optimizer_steps': successful_steps,
            'fgm': self._fgm_summary(fgm_last, sums, adversarial_sums, samples),
            'seconds': elapsed,
            'samples_per_second': sum(samples.values()) / max(elapsed, 1e-9),
            'cuda_peak_bytes': (
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == 'cuda' else 0),
            'parameters': sum(p.numel() for p in self.model.parameters()),
            'expert_parameters': (
                sum(p.numel() for p in self.model.shared_experts.parameters())
                + sum(p.numel() for branch in self.model.moe.values()
                      for p in branch.experts.parameters())),
        }


class StageFinalFGMSequentialTrainer(FGMMixin, StageFinalSequentialTrainer):
    """One complete PH, PT and PHT pass per round, each with encoder FGM."""

    def _train_batches(self, epoch, epoch_update=None):
        s = self.settings
        self.model.train()
        self.model.temperature = s.temperature(epoch)
        samples, sums = dict.fromkeys(self.tasks, 0), dict.fromkeys(self.tasks, 0.0)
        adversarial_sums = dict.fromkeys(self.tasks, 0.0)
        fgm_last = {
            task: {'epsilon': 0.0, 'weight': 0.0, 'ramp': 0.0,
                   'clean_loss': 0.0, 'adversarial_loss': 0.0,
                   'attacked_parameters': 0}
            for task in self.tasks
        }
        task_steps = dict.fromkeys(self.tasks, 0)
        routing = RoutingStatistics()
        fusion = StageFusionStatistics()
        balance_sum = 0.0
        loss_statistics = LossStatistics()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.monotonic()
        for task in self.tasks:
            loader = make_loader(self.datasets['train'][task], task, self.caches, s,
                                 training=True, epoch=epoch)
            print(json.dumps({'epoch': epoch, 'training_mode': self.training_mode,
                              'task': task, 'event': 'start',
                              'steps': self.task_step_budgets[task]}), flush=True)
            iterator = iter(loader)
            for step in range(self.task_step_budgets[task]):
                raw = next(iterator)
                self.optimizer.zero_grad(set_to_none=True)
                batch = move_batch(raw, self.device)
                output, result, info = self._forward_with_fgm(task, batch, epoch)
                if result.valid_labels:
                    task_steps[task] += int(self._optimizer_step(epoch_update))
                samples[task] += result.valid_labels
                sums[task] += float(result.supervised.detach()) * result.valid_labels
                adversarial_sums[task] += info['adversarial_loss'] * result.valid_labels
                fgm_last[task] = info
                balance_sum += float(result.balance.detach())
                routing.update(output.routing)
                fusion.update(output, batch['peptide_mask'])
                loss_statistics.update(task, result)
                if (step + 1) % s.log_every_steps == 0:
                    print(json.dumps({'epoch': epoch, 'task': task, 'step': step + 1,
                                      'steps': self.task_step_budgets[task],
                                      'loss': sums[task] / max(samples[task], 1),
                                      'fgm': fgm_last[task]}), flush=True)
                    self._log_tracking({'epoch': epoch, 'train_step': {
                        'loss': {task: sums[task] / max(samples[task], 1)},
                        'loss_details': loss_statistics.result(), **fusion.result(),
                        'temperature': self.model.temperature,
                        'fgm': self._fgm_summary(fgm_last, sums, adversarial_sums, samples),
                        'lr': {g['name']: g['lr'] for g in self.optimizer.param_groups}}})
            del iterator, loader
            print(json.dumps({'epoch': epoch, 'task': task, 'event': 'complete',
                              'sampled_rows': samples[task],
                              'optimizer_steps': task_steps[task]}), flush=True)
            self._log_tracking({'epoch': epoch, 'train_pass': {task: {
                'loss': sums[task] / max(samples[task], 1),
                'samples': samples[task],
                'optimizer_steps': task_steps[task],
                'fgm': fgm_last[task]}}})
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - start
        return {
            'training_mode': self.training_mode,
            'task_order': list(self.tasks),
            'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks},
            'sampled_rows': samples,
            'task_optimizer_steps': task_steps,
            'optimizer_steps': sum(task_steps.values()),
            'loss_details': loss_statistics.result(), **fusion.result(),
            'balance_loss': balance_sum / self.steps_per_epoch,
            'routing': routing.result(),
            'temperature': self.model.temperature,
            'fgm': self._fgm_summary(fgm_last, sums, adversarial_sums, samples),
            'seconds': elapsed,
            'samples_per_second': sum(samples.values()) / max(elapsed, 1e-9),
            'cuda_peak_bytes': (
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == 'cuda' else 0),
            'parameters': sum(p.numel() for p in self.model.parameters()),
            'expert_parameters': (
                sum(p.numel() for p in self.model.shared_experts.parameters())
                + sum(p.numel() for branch in self.model.moe.values()
                      for p in branch.experts.parameters())),
        }
