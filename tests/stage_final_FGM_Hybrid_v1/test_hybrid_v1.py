"""Small CPU checks for Hybrid_v1, using the existing real HDF5 fixture."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests/stage_final'))
from test_stage_final import fixture

from source.plm_unified.stage_final_checkpoint import load_checkpoint
from source.plm_unified.stage_final_data import audit_stage_final_data, make_loader, open_caches
from source.plm_unified.stage_final_FGM_config import StageFinalFGMConfig, StageFinalFGMSettings
from source.plm_unified.stage_final_FGM_Hybrid_v1_config import (
    StageFinalFGMHybridConfig, StageFinalFGMHybridSettings, load_stage_final_FGM_Hybrid_v1_config,
)
from source.plm_unified.stage_final_FGM_Hybrid_v1_trainer import (
    StageFinalFGMHybridTrainer, _PHStats, _ph_batches,
)
from source.plm_unified.stage_final_FGM_model import StageFinalFGMBindingModel
from source.plm_unified.stage_final_FGM_trainer import StageFinalFGMTrainer
from source.plm_unified.trainer import set_global_seed


class HybridTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base, _ = fixture(self.root)
        base.paths.output_root = self.root / 'stage_final_FGM_Hybrid_v1'
        self.base = base
        self.config = StageFinalFGMHybridConfig(
            base.paths, base.model, StageFinalFGMHybridSettings(**asdict(base.stage_final)))
        self.config.validate()
        self.s = self.config.stage_final
        self.data, self.audit = audit_stage_final_data(self.config)
        self.caches = open_caches(self.config)
        for cache in self.caches.values():
            self.addCleanup(cache.close)

    def trainer(self, name, *, joint=False):
        config = deepcopy(self.config)
        cls = StageFinalFGMHybridTrainer
        if joint:
            cls = StageFinalFGMTrainer
            config = StageFinalFGMConfig(
                config.paths, config.model, StageFinalFGMSettings(**asdict(self.base.stage_final)))
        set_global_seed(config.stage_final.seed)
        return cls(StageFinalFGMBindingModel(config), config, self.data, self.caches,
                   self.audit['dataset_fingerprint'], self.root / name)

    def assert_identical(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def assert_same_optimizer(self, left, right):
        a, b = left.state_dict(), right.state_dict()
        self.assertEqual(a['param_groups'], b['param_groups'])
        self.assert_identical(a['state'], b['state'])

    def test_config_and_budget(self):
        default = load_stage_final_FGM_Hybrid_v1_config(
            ROOT / 'configs/plm_stage_final_FGM_Hybrid_v1.yaml')
        self.assertEqual(default.architecture, 'stage_final_FGM_v1')
        self.assertEqual(default.stage_final.joint_steps_per_cycle, 8)
        self.assertEqual(default.stage_final.ph_steps_per_cycle, 1)
        for key, bad in [('joint_steps_per_cycle', 0), ('joint_steps_per_cycle', True),
                         ('ph_steps_per_cycle', -1), ('ph_steps_per_cycle', 1.5)]:
            config = deepcopy(self.config)
            setattr(config.stage_final, key, bad)
            with self.assertRaisesRegex(ValueError, key):
                config.validate()
        self.s.batch_size = 32
        self.s.max_steps_per_epoch = None
        self.data['train']['pt'] = range(664952)
        trainer = self.trainer('budget')
        self.assertEqual((trainer.joint_steps_per_epoch, trainer.steps_per_epoch), (20780, 23377))

    def test_schedule_boundaries_and_iteration_order(self):
        # Increase only the longest loader so that the smaller loaders must recycle.
        self.data['train']['pt'] *= 8
        for cap, expected in [(7, []), (8, [8]), (9, [8]), (16, [8, 17])]:
            with self.subTest(cap=cap):
                self.s.max_steps_per_epoch = cap
                trainer = self.trainer(str(cap))
                triggers = []
                step = trainer._ph_step

                def record(*args):
                    triggers.append(trainer.global_step)
                    return step(*args)

                with patch.object(trainer, '_ph_step', side_effect=record):
                    result = trainer.train_epoch(1)
                self.assertEqual(triggers, expected)
                self.assertEqual(result['hybrid']['joint_steps'], cap)
                self.assertEqual(result['hybrid']['ph_steps'], len(expected))
                self.assertEqual(result['hybrid']['ph_samples'], 4 * len(expected))
                self.assertEqual(result['sampled_rows'], dict.fromkeys(('ph', 'pt', 'pht'), cap * 4))
                self.assertEqual(result['optimizer_steps'], cap + len(expected))
                self.assertEqual(trainer.steps_per_epoch, trainer.global_step)
                self.assertEqual(trainer.scheduler.last_epoch, trainer.global_step)
                if expected:
                    self.assertGreater(result['hybrid']['ph_gradient_norm'], 0)
                    self.assertGreater(result['hybrid']['ph_adversarial_loss'], 0)
                    self.assertGreater(result['hybrid']['ph_fgm']['attacked_parameters'], 0)

    def test_skipped_joint_and_multi_step_cycle(self):
        self.s.joint_steps_per_cycle = 2
        self.s.ph_steps_per_cycle = 3
        trainer = self.trainer('skipped')
        step = trainer._optimizer_step
        def skip_once(update=None):
            nonlocal skip
            if skip:
                skip = False
                return False
            return step(update)

        skip = True
        with patch.object(trainer, '_optimizer_step', side_effect=skip_once):
            skipped = trainer.train_epoch(1)
        self.assertEqual(skipped['hybrid']['joint_steps'], 1)
        self.assertEqual(skipped['hybrid']['ph_attempts'], 0)
        self.assertEqual(trainer.global_step, 1)
        result = trainer.train_epoch(2)
        self.assertEqual(result['hybrid']['ph_steps'], 3)
        self.assertEqual(result['optimizer_steps'], 5)

    def test_local_sampler_separate_and_reproducible(self):
        self.s.limit_train_samples = 7
        def loader():
            return make_loader(self.data['train']['ph'], 'ph', self.caches, self.s,
                               training=True, epoch=1)
        joint = loader()
        original = joint.generator.get_state().clone()
        def order(stream):
            return [r.peptide for _ in range(2) for r in next(stream)['records']]
        local = order(_ph_batches(joint))
        self.assert_identical(original, joint.generator.get_state())
        self.assertEqual(local, order(_ph_batches(loader())))
        baseline = order(iter(joint))
        self.assertCountEqual(local, baseline)
        self.assertNotEqual(local, baseline)

    def test_ph_parameter_optimizer_isolation_and_fgm_restore(self):
        trainer = self.trainer('isolation')
        trainer.train_epoch(1)  # Populate AdamW moments for all three branches.
        model = trainer.model
        before = deepcopy(model.state_dict())
        moments = {name: deepcopy(trainer.optimizer.state[param])
                   for name, param in model.named_parameters()}
        self.assertTrue(moments['shared_experts.0.0.weight'])
        batch = next(iter(make_loader(self.data['train']['ph'], 'ph', self.caches,
                                      self.s, training=True, epoch=1)))
        stats = _PHStats()
        prefixes = ('cross_attention.ph.', 'moe.ph.', 'pooling.ph.', 'classifiers.ph.')
        changed = set()
        attack = trainer.fgm.attack
        perturbed = set()

        def observe(*args, **kwargs):
            result = attack(*args, **kwargs)
            perturbed.update(name.split('.')[0] for name, p in model.named_parameters()
                             if not torch.equal(p, before[name]))
            return result

        with patch.object(trainer.fgm, 'attack', side_effect=observe):
            trainer._ph_step(batch, 1, stats)
        self.assertEqual(perturbed, {'peptide_encoder', 'hla_encoder'})
        self.assertFalse(trainer.fgm._backup)
        self.assertEqual(stats.steps, 1)
        for name, param in model.named_parameters():
            if name.startswith(prefixes):
                if not torch.equal(before[name], param):
                    changed.add(name)
            else:
                self.assertIsNone(param.grad)
                self.assert_identical(before[name], param)
                self.assert_identical(moments[name], trainer.optimizer.state[param])
        for prefix in (*prefixes, 'moe.ph.router.', 'moe.ph.experts.', 'moe.ph.norm.'):
            self.assertTrue(any(name.startswith(prefix) for name in changed), prefix)

    def test_zero_extra_steps_matches_joint(self):
        self.s.joint_steps_per_cycle = 1
        self.s.ph_steps_per_cycle = 0
        joint = self.trainer('original', joint=True)
        original = joint.train_epoch(1)
        hybrid = self.trainer('disabled')
        result = hybrid.train_epoch(1)
        self.assertEqual(result['hybrid']['ph_steps'], 0)
        for key in ('loss', 'sampled_rows', 'fgm', 'optimizer_steps'):
            self.assertEqual(original[key], result[key])
        self.assert_identical(joint.model.state_dict(), hybrid.model.state_dict())
        self.assert_same_optimizer(joint.optimizer, hybrid.optimizer)
        self.assertEqual(joint.scheduler.state_dict(), hybrid.scheduler.state_dict())

    def test_resume_and_contract(self):
        self.s.joint_steps_per_cycle = 1
        full = self.trainer('continuous')
        full.fit()
        first = self.trainer('interrupted')
        first.fit(stop_after_epoch=1)
        path = first.run_dir / 'last.pt'
        checkpoint = load_checkpoint(path, config=self.config, role='last')
        self.assertEqual(checkpoint['training_mode'], 'hybrid_ph_v1')
        self.assertEqual(checkpoint['contract']['schedule']['total_budget'], 4)
        self.assertEqual(checkpoint['global_step'], 4)
        self.assertEqual(set(checkpoint['thresholds']), {'ph', 'pt', 'pht'})
        other = self.trainer('other')
        with self.assertRaisesRegex(ValueError, 'mode mismatch'):
            other.restore_checkpoint(dict(checkpoint, training_mode='joint'))
        self.s.ph_steps_per_cycle = 2
        with self.assertRaisesRegex(ValueError, 'contract mismatch'):
            self.trainer('changed').resume(path)
        self.s.ph_steps_per_cycle = 1
        resumed = self.trainer('resumed')
        resumed.fit(resume=path)
        self.assertEqual(resumed.global_step, 8)
        self.assertEqual(resumed.global_step, full.global_step)
        # The saved form normalizes unavailable group metrics (NaN) to null.
        def saved_validation(trainer):
            return json.loads((trainer.run_dir / 'history.json').read_text())[-1]['validation']
        self.assertEqual(saved_validation(resumed), saved_validation(full))
        self.assertEqual(resumed.scheduler.state_dict(), full.scheduler.state_dict())
        self.assert_same_optimizer(resumed.optimizer, full.optimizer)
        self.assert_identical(resumed.model.state_dict(), full.model.state_dict())

    def test_cli_train_resume_evaluate_benchmark(self):
        self.s.joint_steps_per_cycle = 2
        self.s.max_epochs = 1
        config = self.root / 'small.yaml'
        config.write_text(yaml.safe_dump(self.config.to_dict()))
        run = self.root / 'run'
        def invoke(action, *args, success=True):
            result = subprocess.run(
                [str(ROOT / 'run_stage_final_FGM_Hybrid_v1.sh'), action, '--config', str(config),
                 *map(str, args)], cwd=self.root, text=True, capture_output=True,
                env={**os.environ, 'PYTHON_BIN': sys.executable, 'CUDA_VISIBLE_DEVICES': ''})
            self.assertEqual(result.returncode == 0, success, result.stderr + result.stdout)
            return result
        self.assertIn('requires --resume', invoke('resume', success=False).stderr)
        invoke('train', '--output-dir', run, '--swanlab-mode', 'disabled')
        for name in ('best.pt', 'last.pt', 'config.json', 'history.json', 'audit.json'):
            self.assertTrue((run / name).is_file())
        self.assertEqual(json.loads((run / 'history.json').read_text())[0]['training']['optimizer_steps'], 3)
        invoke('resume', '--resume', run / 'last.pt', '--swanlab-mode', 'disabled')
        for action, split in [('evaluate', 'val'), ('benchmark', 'test')]:
            output = self.root / action
            invoke(action, '--checkpoint', run / 'best.pt', '--split', split, '--output-dir', output)
            report = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(report['training_mode'], 'hybrid_ph_v1')
            self.assertEqual(report['threshold_source'], 'checkpoint_validation')
            self.assertEqual(len(report['results']), 3)


if __name__ == '__main__':
    unittest.main()
