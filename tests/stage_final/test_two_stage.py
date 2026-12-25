"""Two-stage scheduling, selection, transition and exact resume regressions."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_final import fixture, ROOT
from source.plm_unified.stage_final_checkpoint import load_checkpoint, validate_checkpoint
from source.plm_unified.stage_final_data import audit_stage_final_data, open_caches
from source.plm_unified.stage_final_evaluation import evaluate_validation
from source.plm_unified.stage_final_model import StageFinalBindingModel
from source.plm_unified.stage_final_two_stage_trainer import StageFinalTwoStageTrainer
from source.plm_unified.trainer import set_global_seed


class TwoStageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config, self.path = fixture(self.root)
        self.datasets, self.report = audit_stage_final_data(self.config)
        self.caches = open_caches(self.config)

    def tearDown(self):
        for cache in self.caches.values():
            cache.close()
        self.temp.cleanup()

    def create(self, name, mode='joint'):
        set_global_seed(23)
        return StageFinalTwoStageTrainer(
            StageFinalBindingModel(self.config), self.config, self.datasets, self.caches,
            self.report['dataset_fingerprint'], self.root / name, second_stage_mode=mode)

    def test_score_uses_participating_tasks(self):
        metrics = {'ph': (.8, .6), 'pt': (.7, .5), 'pht': (.9, .7)}
        def evaluate(model, loader, task, **kwargs):
            a, p = metrics[task]
            return {'metrics': {'auroc': a, 'aupr': p}, 'threshold': .5}
        with patch('source.plm_unified.stage_final_evaluation.evaluate_task', side_effect=evaluate):
            for tasks in (('ph', 'pt'), ('ph', 'pt', 'pht')):
                result = evaluate_validation(None, dict.fromkeys(tasks), 'none')
                self.assertAlmostEqual(result['score'],
                    sum(sum(metrics[t]) for t in tasks) / (2 * len(tasks)))

    def test_transition_and_exact_resume_all_boundaries(self):
        for mode in ('joint', 'sequential'):
            with self.subTest(mode=mode):
                full = self.create(f'{mode}_full', mode)
                full.fit()
                first_history = full.history['phase1']
                self.assertEqual(first_history[0]['training']['task_order'], ['ph', 'pt'])
                self.assertEqual(first_history[0]['training']['sampled_rows'], {'ph': 8, 'pt': 8})
                self.assertEqual(first_history[0]['training']['optimizer_steps'], 4)
                self.assertEqual(set(first_history[0]['validation']['tasks']), {'ph', 'pt'})
                self.assertEqual(full.history['phase2'][0]['training']['optimizer_steps'],
                                 2 if mode == 'joint' else 6)
                for boundary in ('inside_phase1', 'between_phases', 'inside_phase2'):
                    name = f'{mode}_{boundary}'
                    partial = self.create(name, mode)
                    if boundary == 'inside_phase1':
                        partial.fit(stop_after_epoch=1)
                        phase = 1
                    else:
                        partial.fit(stop_after_phase=1)
                        phase = 1
                        if boundary == 'inside_phase2':
                            best = partial.active.best_payload
                            previous_steps = partial.global_step
                            partial._start_second_phase()
                            for key, value in best['model'].items():
                                torch.testing.assert_close(value, partial.model.state_dict()[key], rtol=0, atol=0)
                            self.assertEqual(partial.epoch, 0)
                            self.assertEqual(partial.active.bad_epochs, 0)
                            self.assertEqual(partial.active.optimizer.state, {})
                            self.assertEqual(partial.active.scheduler.last_epoch, 0)
                            self.assertEqual(partial.global_step, previous_steps)
                            partial.fit(stop_after_epoch=1)
                            phase = 2
                    resumed = self.create(name, mode)
                    resumed.fit(resume=partial.run_dir / f'phase{phase}/last.pt')
                    self.assertEqual(full.global_step, resumed.global_step)
                    for key, value in full.model.state_dict().items():
                        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)
                    for stage in ('phase1', 'phase2'):
                        # Undefined diagnostic metrics contain NaN (which is not equal to itself).
                        self.assertEqual(json.dumps([r['validation'] for r in full.history[stage]], sort_keys=True),
                                         json.dumps([r['validation'] for r in resumed.history[stage]], sort_keys=True))
                checkpoint = load_checkpoint(full.run_dir / 'phase1/last.pt')
                self.assertEqual(checkpoint['config']['stage_final']['patience'], 10)
                self.assertEqual(full.active.settings.patience, self.config.stage_final.patience)
                bad = deepcopy(checkpoint)
                bad.pop('training_pipeline')
                with self.assertRaisesRegex(ValueError, 'thresholds'):
                    validate_checkpoint(bad)
                opposite = self.create(f'{mode}_wrong', 'joint' if mode == 'sequential' else 'sequential')
                with self.assertRaisesRegex(ValueError, 'mode mismatch'):
                    opposite.restore_checkpoint(checkpoint)

    def test_first_phase_stops_after_ten_bad_rounds(self):
        self.config.stage_final.max_epochs = 30
        trainer = self.create('early_stop')
        evaluation = {'score': .7, 'thresholds': {'ph': .5, 'pt': .5}}
        with patch.object(trainer.active, 'train_epoch', return_value={}), patch(
                'source.plm_unified.stage_final_trainer.evaluate_validation', return_value=evaluation):
            trainer.fit(stop_after_phase=1)
        self.assertEqual(trainer.epoch, 11)
        self.assertEqual(trainer.active.bad_epochs, 10)
        self.assertEqual(trainer.active.best_payload['epoch'], 1)

    def test_cli_both_modes_and_final_evaluation(self):
        def run(action, *args):
            import os
            env = dict(os.environ, PYTHON_BIN=sys.executable, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            result = subprocess.run(['bash', str(ROOT / 'run_stage_final.sh'), action,
                '--config', str(self.path), *map(str, args)], cwd=ROOT, env=env,
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for mode in ('joint', 'sequential'):
            output = self.root / f'cli_{mode}'
            run('train-two-stage', '--second-stage-mode', mode, '--output-dir', output)
            run('resume-two-stage', '--second-stage-mode', mode, '--resume', output / 'phase2/last.pt')
            run('evaluate', '--checkpoint', output / 'phase2/best.pt', '--output-dir', output / 'eval')
            result = json.loads((output / 'eval/metrics.json').read_text())
            self.assertEqual(len(result['results']), 3)
            self.assertTrue((output / 'phase1/history.json').exists())


if __name__ == '__main__':
    unittest.main()
