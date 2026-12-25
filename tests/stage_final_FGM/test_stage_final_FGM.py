"""Encoder FGM contract, zero-weight equivalence and entrypoint regressions."""
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage_final'))
from test_stage_final import fixture as final_fixture

from source.plm_unified.stage_final_config import load_stage_final_config
from source.plm_unified.stage_final_data import audit_stage_final_data, open_caches
from source.plm_unified.stage_final_model import StageFinalBindingModel
from source.plm_unified.stage_final_trainer import StageFinalTrainer
from source.plm_unified.stage_final_FGM_config import (
    StageFinalFGMConfig,
    StageFinalFGMSettings,
    load_stage_final_FGM_config,
)
from source.plm_unified.stage_final_FGM_model import StageFinalFGMBindingModel
from source.plm_unified.stage_final_FGM_trainer import (
    StageFinalFGMSequentialTrainer,
    StageFinalFGMTrainer,
)
from source.plm_unified.stage_final_FGM_two_stage_trainer import (
    StageFinalFGMTwoStageTrainer,
)
from source.plm_unified.trainer import set_global_seed


class StageFinalFGMTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base_config, _ = final_fixture(self.root)
        self.config = self.make_config()
        self.datasets, self.report = audit_stage_final_data(self.config)
        self.caches = open_caches(self.config)

    def tearDown(self):
        for cache in self.caches.values():
            cache.close()
        self.temp.cleanup()

    def make_config(self, output='stage_final_FGM_output'):
        paths = deepcopy(self.base_config.paths)
        paths.output_root = self.root / output
        settings = StageFinalFGMSettings(**asdict(self.base_config.stage_final))
        settings.max_epochs = 1
        settings.patience = 5
        config = StageFinalFGMConfig(
            paths, self.base_config.model, settings, deepcopy(self.base_config.swanlab))
        config.validate()
        return config

    def train(self, trainer_type, name, model_type=StageFinalFGMBindingModel, config=None):
        config = config or self.config
        set_global_seed(23)
        return trainer_type(model_type(config), config, self.datasets, self.caches,
                            self.report['dataset_fingerprint'], self.root / name)

    def test_fgm_modules_target_active_encoders(self):
        model = StageFinalFGMBindingModel(self.config)
        self.assertEqual(set(model.fgm_modules('ph')),
                         {'peptide_encoder', 'hla_encoder'})
        self.assertEqual(set(model.fgm_modules('pt')),
                         {'peptide_encoder', 'tcr_encoder'})
        self.assertEqual(set(model.fgm_modules('pht')),
                         {'peptide_encoder', 'hla_encoder', 'tcr_encoder'})

    def test_adversarial_ramp(self):
        settings = self.config.stage_final
        self.assertEqual(
            [settings.adversarial_ramp(e) for e in (0, 1, 2, 3)],
            [0.0, 0.5, 1.0, 1.0])
        settings.adversarial_warmup_epochs = 0
        self.assertEqual(settings.adversarial_ramp(1), 1.0)

    def test_config_round_trip(self):
        path = self.root / 'fgm.yaml'
        path.write_text(yaml.safe_dump(self.config.to_dict()))
        loaded = load_stage_final_FGM_config(path)
        self.assertEqual(loaded.stage_name, 'stage_final_FGM')
        self.assertEqual(loaded.architecture, 'stage_final_FGM_v1')
        self.assertEqual(loaded.stage_final.fgm_epsilon, 0.5)
        self.assertEqual(loaded.stage_final.ph_adversarial_loss_weight, 0.25)
        with self.assertRaises(ValueError):
            load_stage_final_config(path)

    def test_zero_weight_matches_baseline(self):
        baseline_config = deepcopy(self.base_config)
        baseline_config.stage_final.max_epochs = 1
        baseline_config.stage_final.patience = 5
        baseline_config.stage_final.dropout = 0.0
        fgm_config = self.make_config('stage_final_FGM_zero')
        fgm_config.stage_final.dropout = 0.0
        for task in ('ph', 'pt', 'pht'):
            setattr(fgm_config.stage_final, f'{task}_adversarial_loss_weight', 0.0)
        set_global_seed(23)
        baseline = StageFinalTrainer(
            StageFinalBindingModel(baseline_config), baseline_config, self.datasets,
            self.caches, self.report['dataset_fingerprint'], self.root / 'baseline')
        set_global_seed(23)
        fgm = StageFinalFGMTrainer(
            StageFinalFGMBindingModel(fgm_config), fgm_config, self.datasets,
            self.caches, self.report['dataset_fingerprint'], self.root / 'fgm_zero')
        set_global_seed(23)
        baseline.fit(stop_after_epoch=1)
        set_global_seed(23)
        fgm.fit(stop_after_epoch=1)
        for key, value in baseline.model.state_dict().items():
            torch.testing.assert_close(
                value, fgm.model.state_dict()[key], rtol=0, atol=0)

    def test_joint_fgm_attacks_and_restores(self):
        trainer = self.train(StageFinalFGMTrainer, 'fgm_joint')
        history = trainer.fit(stop_after_epoch=1)
        self.assertEqual(trainer.fgm._backup, {})
        fgm = history[0]['training']['fgm']
        self.assertGreater(fgm['ph']['attacked_parameters'], 0)
        self.assertGreater(fgm['pt']['attacked_parameters'], 0)
        self.assertGreater(fgm['pht']['attacked_parameters'], 0)
        self.assertAlmostEqual(fgm['ph']['epsilon'], 0.5)
        self.assertAlmostEqual(fgm['ph']['weight'], 0.125)
        self.assertGreater(fgm['pht']['adversarial_loss'], 0)

    def test_sequential_fgm_runs(self):
        trainer = self.train(StageFinalFGMSequentialTrainer, 'fgm_sequential')
        history = trainer.fit(stop_after_epoch=1)
        self.assertIn('fgm', history[0]['training'])
        self.assertGreater(
            history[0]['training']['fgm']['pht']['attacked_parameters'], 0)

    def test_two_stage_uses_fgm_phase_trainers(self):
        trainer = self.train(StageFinalFGMTwoStageTrainer, 'fgm_two_stage')
        self.assertIsInstance(trainer.active, StageFinalFGMSequentialTrainer)
        self.assertEqual(trainer.active.tasks, ('ph', 'pt'))
        history = trainer.fit(stop_after_phase=1)
        self.assertIn('phase1', history)
        self.assertGreater(
            history['phase1'][0]['training']['fgm']['ph']['attacked_parameters'], 0)


if __name__ == '__main__':
    unittest.main()
