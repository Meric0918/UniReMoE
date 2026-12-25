"""One PH + PT + PHT microbatch per optimizer step, with frozen PLM caches."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path

import torch

from .stage_final_checkpoint import (atomic_save, capture_rng, restore_rng, load_checkpoint,
                                   model_contract, training_contract)
from .stage_final_data import make_loader, move_batch, cache_identity
from .stage_final_evaluation import autocast_context, StageFusionStatistics, RoutingStatistics, evaluate_validation, write_json
from .stage_final_loss import LossStatistics
from .stage_final_model import TASKS, forward_batch


def build_stage_final_optimizer(model, settings):
    routers, other, consistency = [], [], []
    if hasattr(model, 'epoch_consistency_parameters'):
        consistency.extend(model.epoch_consistency_parameters())
    consistency_ids = {id(p) for p in consistency}
    for name, param in model.named_parameters():
        if param.requires_grad:
            if id(param) in consistency_ids:
                continue
            if name == 'consistency_logit':
                consistency.append(param)
                continue
            is_gate = ('.router.' in name or '.residual_gate.' in name or name == 'supervision_gate_logits'
                       or name.startswith(('fusion.gate.', 'sample_gate.', 'sample_fusion.', 'sample_constraint.')))
            (routers if is_gate else other).append(param)
    groups = [{'name': 'modules', 'params': other, 'lr': settings.learning_rate},
              {'name': 'routers', 'params': routers, 'lr': settings.router_learning_rate}]
    if consistency:
        groups.append({'name': 'consistency', 'params': consistency,
                       'lr': settings.router_learning_rate, 'weight_decay': 0.0})
    ids = [id(p) for group in groups for p in group['params']]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Every trainable parameter must occur exactly once')
    return torch.optim.AdamW(groups, weight_decay=settings.weight_decay)


class _EpochConsistencyUpdate:
    """Accumulate unscaled PHT gradients; retain Adam state in the checkpointed optimizer."""

    def __init__(self, group):
        self.group = group
        self.gradient_sums = {p: torch.zeros_like(p) for p in group['params']}
        self.counts = dict.fromkeys(self.gradient_sums, 0)
        self.batches = 0
        self.lr = None

    def take_gradients(self):
        gradients = {}
        for p in self.gradient_sums:
            if p.grad is not None:
                gradients[p] = p.grad
                p.grad = None  # AdamW skips this parameter, including momentum.
        return gradients

    def accumulate(self, gradients):
        for p, gradient in gradients.items():
            self.gradient_sums[p].add_(gradient)
            self.counts[p] += 1
        self.batches += 1
        self.lr = self.group['lr']

    def finish(self, optimizer, clip_norm):
        if not self.batches:
            return
        optimizer.zero_grad(set_to_none=True)
        for p, count in self.counts.items():
            if count:
                p.grad = self.gradient_sums[p].div_(count)
        # Use the LR of the last contributing batch, before its scheduler step.
        scheduled_lr = self.group['lr']
        try:
            self.group['lr'] = self.lr
            torch.nn.utils.clip_grad_norm_(self.group['params'], clip_norm, error_if_nonfinite=True)
            optimizer.step()
        finally:
            self.group['lr'] = scheduled_lr
            optimizer.zero_grad(set_to_none=True)


class StageFinalTrainer:
    training_mode = 'joint'
    tasks = TASKS

    def __init__(self, model, config, datasets, caches, data_fingerprint, run_dir, *, tracker=None):
        config.validate()
        self.model, self.config, self.datasets, self.caches = model, config, datasets, caches
        self.settings = s = config.stage_final
        self.tracker = tracker
        self.swanlab_run_id = None
        self.device = next(model.parameters()).device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.contract = training_contract(config, data_fingerprint, cache_identity(caches))
        self.optimizer = build_stage_final_optimizer(model, s)
        self.steps_per_epoch = self._epoch_step_budget()
        total = self.steps_per_epoch * s.max_epochs
        warmup = int(total * s.warmup_ratio)
        def multiplier(step):
            if warmup and step < warmup:
                return (step + 1) / warmup
            return max(0.0, (total - step) / max(total - warmup, 1))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.device.type == 'cuda' and s.mixed_precision == 'fp16')
        self.epoch = self.global_step = self.bad_epochs = 0
        self.best_score = -math.inf
        self.best_payload = None
        self.history = []
        self.validation_loaders = {t: make_loader(datasets['val'][t], t, caches, s) for t in self.tasks}

    def _epoch_step_budget(self):
        s = self.settings
        sizes = [min(len(self.datasets['train'][t]), s.limit_train_samples or len(self.datasets['train'][t]))
                 for t in self.tasks]
        return min(max(math.ceil(n / s.batch_size) for n in sizes), s.max_steps_per_epoch or math.inf)

    def _optimizer_step(self, epoch_update=None):
        """Apply accumulated gradients; advance the schedule only on a real update."""
        self.scaler.unscale_(self.optimizer)
        # GradScaler has already checked all gradients for overflow.
        gradients = epoch_update.take_gradients() if epoch_update is not None else None
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.gradient_clip_norm,
                                      error_if_nonfinite=not self.scaler.is_enabled())
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= before:
            if gradients:
                epoch_update.accumulate(gradients)
            self.scheduler.step()
            self.global_step += 1
            return True
        return False

    def _log_tracking(self, values):
        if self.tracker is not None:
            self.tracker.log(values, step=self.global_step)

    def train_epoch(self, epoch):
        group = next((g for g in self.optimizer.param_groups if g['name'] == 'consistency'), None)
        if group is None:
            return self._train_batches(epoch)
        update = _EpochConsistencyUpdate(group)
        ramp = self.settings.consistency_ramp(epoch) if 'pht' in self.tasks else 0.0
        weights_used = self.model.consistency_weight_report(ramp)
        training = self._train_batches(epoch, update)
        update.finish(self.optimizer, self.settings.gradient_clip_norm)
        training['consistency_epoch_update'] = {
            'weights_used': weights_used, 'contributing_batches': update.batches,
            'optimizer_steps': int(update.batches > 0), 'lr': update.lr,
        }
        return training

    def _train_batches(self, epoch, epoch_update=None):
        s = self.settings
        self.model.train()
        self.model.temperature = s.temperature(epoch)
        loaders = {t: make_loader(self.datasets['train'][t], t, self.caches, s, training=True, epoch=epoch) for t in self.tasks}
        iterators = {t: iter(loader) for t, loader in loaders.items()}
        samples, sums = dict.fromkeys(self.tasks, 0), dict.fromkeys(self.tasks, 0.0)
        routing = RoutingStatistics()
        fusion = StageFusionStatistics()
        balance_sum = 0.0
        loss_statistics = LossStatistics()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.monotonic()
        successful_steps = 0
        for step in range(self.steps_per_epoch):
            self.optimizer.zero_grad(set_to_none=True)
            valid_count = 0
            for task in self.tasks:
                try:
                    raw = next(iterators[task])
                except StopIteration:
                    iterators[task] = iter(loaders[task])  # DataLoader generator advances: fresh shuffle.
                    raw = next(iterators[task])
                batch = move_batch(raw, self.device)
                with autocast_context(self.device, s.mixed_precision):
                    output = forward_batch(self.model, task, batch)
                    result = self.model.compute_loss(output, batch['labels'], batch['masks'],
                        task=task, settings=s, epoch=epoch)
                if not torch.isfinite(result.total):
                    raise FloatingPointError(f'Non-finite {task} loss at epoch {epoch}, step {step}')
                if result.valid_labels:
                    self.scaler.scale(result.total).backward()
                valid_count += result.valid_labels
                samples[task] += result.valid_labels
                sums[task] += float(result.supervised.detach()) * result.valid_labels
                balance_sum += float(result.balance.detach())
                routing.update(output.routing)
                fusion.update(output, batch['peptide_mask'])
                loss_statistics.update(task, result)
            if valid_count:
                successful_steps += int(self._optimizer_step(epoch_update))
            if (step + 1) % s.log_every_steps == 0:
                print(json.dumps({'epoch': epoch, 'step': step + 1, 'steps': self.steps_per_epoch,
                                  'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks}}), flush=True)
                self._log_tracking({'epoch': epoch, 'train_step': {
                    'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks},
                    'loss_details': loss_statistics.result(), **fusion.result(),
                    'temperature': self.model.temperature,
                    'lr': {g['name']: g['lr'] for g in self.optimizer.param_groups}}})
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - start
        return {'loss': {t: sums[t] / max(samples[t], 1) for t in self.tasks}, 'sampled_rows': samples,
                'loss_details': loss_statistics.result(), **fusion.result(),
                'balance_loss': balance_sum / self.steps_per_epoch, 'routing': routing.result(),
                'temperature': self.model.temperature, 'optimizer_steps': successful_steps,
                'seconds': elapsed, 'samples_per_second': sum(samples.values()) / max(elapsed, 1e-9),
                'cuda_peak_bytes': torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0,
                'parameters': sum(p.numel() for p in self.model.parameters()),
                'expert_parameters': sum(p.numel() for p in self.model.shared_experts.parameters()) +
                    sum(p.numel() for branch in self.model.moe.values() for p in branch.experts.parameters())}

    def _payload(self, evaluation, role):
        return {'architecture': self.model.architecture, 'format_version': 1, 'role': role,
                'training_mode': self.training_mode,
                'swanlab_run_id': getattr(self.tracker, 'run_id', None) or self.swanlab_run_id,
                'model': {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                'model_contract': model_contract(self.config), 'config': self.config.to_dict(),
                'contract': self.contract, 'epoch': self.epoch, 'global_step': self.global_step,
                'temperature': self.model.temperature, 'thresholds': evaluation['thresholds'],
                'validation': evaluation, 'encoders': {e: c.manifest['model'] for e, c in self.caches.items()},
                'data_fingerprint': self.contract['data_fingerprint']}

    def resume(self, path):
        self.restore_checkpoint(load_checkpoint(path, config=self.config, role='last'))

    def restore_checkpoint(self, checkpoint):
        if checkpoint.get('training_mode', 'joint') != self.training_mode:
            raise ValueError('Resume training mode mismatch: use the matching joint/sequential entrypoint')
        if checkpoint.get('contract') != self.contract:
            raise ValueError('Resume training/data/cache contract mismatch')
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.temperature = checkpoint['temperature']
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        # Older double-margin checkpoints used this group's previous update cadence.
        for group in self.optimizer.param_groups:
            if group['name'] == 'batch_consistency':
                group['name'] = 'consistency'
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        self.epoch, self.global_step = checkpoint['epoch'], checkpoint['global_step']
        self.best_score, self.bad_epochs = checkpoint['best_score'], checkpoint['bad_epochs']
        self.best_payload, self.history = checkpoint['best_payload'], checkpoint['history']
        self.swanlab_run_id = checkpoint.get('swanlab_run_id')
        best_path = self.run_dir / 'best.pt'
        existing = load_checkpoint(best_path, config=self.config, role='best') if best_path.exists() else None
        same_best = (existing is not None and existing['epoch'] == self.best_payload['epoch']
                     and existing['thresholds'] == self.best_payload['thresholds']
                     and existing['contract'] == self.best_payload['contract']
                     and all(torch.equal(existing['model'][k], v) for k, v in self.best_payload['model'].items()))
        if not same_best:
            atomic_save(self.best_payload, best_path)
        restore_rng(checkpoint['rng'])

    def fit(self, *, resume=None, stop_after_epoch=None):
        if resume:
            self.resume(resume)
        if self.bad_epochs >= self.settings.patience:
            return self.history
        end = min(self.settings.max_epochs, stop_after_epoch or self.settings.max_epochs)
        for epoch in range(self.epoch + 1, end + 1):
            training = self.train_epoch(epoch)
            if hasattr(self.model, 'consistency_weight_report'):
                ramp = self.settings.consistency_ramp(epoch) if 'pht' in self.tasks else 0.0
                training['consistency_weights'] = self.model.consistency_weight_report(ramp)
            if hasattr(self.model, 'task_gate_report'):
                training['task_gates'] = self.model.task_gate_report()
            evaluation = evaluate_validation(self.model, self.validation_loaders, self.settings.mixed_precision)
            self.epoch = epoch
            if evaluation['score'] > self.best_score + self.settings.min_delta:
                self.best_score, self.bad_epochs = evaluation['score'], 0
                self.best_payload = self._payload(evaluation, 'best')
                atomic_save(self.best_payload, self.run_dir / 'best.pt')
            else:
                self.bad_epochs += 1
            self.history.append({'epoch': epoch, 'training': training, 'validation': evaluation})
            self._log_tracking({'epoch': epoch, 'train': training, 'val': evaluation,
                                'early_stopping': {'bad_epochs': self.bad_epochs, 'best_score': self.best_score}})
            last = self._payload(evaluation, 'last')
            last.update(optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                        scaler=self.scaler.state_dict(), rng=capture_rng(), best_score=self.best_score,
                        bad_epochs=self.bad_epochs, best_payload=self.best_payload, history=self.history)
            atomic_save(last, self.run_dir / 'last.pt')
            write_json(self.run_dir / 'history.json', self.history)
            print(json.dumps({'epoch': epoch, 'validation_score': evaluation['score'],
                              'best_score': self.best_score, 'bad_epochs': self.bad_epochs}), flush=True)
            if self.bad_epochs >= self.settings.patience:
                break
        return self.history
