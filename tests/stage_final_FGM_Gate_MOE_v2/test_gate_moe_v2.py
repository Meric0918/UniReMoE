"""CPU-only regression checks on synthetic rows, no FGM weights or benchmark files."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'source'))

from plm_unified.stage_final_FGM_Gate_v1 import DynamicExpertGate, fit_task_prior
from plm_unified.stage_final_FGM_Gate_v1_data import GateData
from plm_unified.stage_final_FGM_Gate_MOE_v2 import (
    FEATURES, RoutingGate, Settings, routing_statistics)
from plm_unified.stage_final_FGM_Gate_MOE_v2_data import (
    RoutedData, RoutedPair, check_alignment, smoke_indices)
from plm_unified.stage_final_FGM_Gate_MOE_v2_trainer import fit, load_best
from plm_unified.stage_final_FGM_Gate_MOE_v2_analysis import (
    associations, bin_edges, correlation, nll, permutation, report_predictions, shuffled_inputs)


def fixture(n=48):
    rng = np.random.default_rng(1729)
    routes = rng.dirichlet([1] * 4, (n, 2)).astype(np.float32)
    s = np.arange(n) % 3
    x = np.column_stack((s // 2, s % 2, rng.uniform(.1, .9, (n, 2)),
                         routing_statistics(routes))).astype(np.float32)
    return RoutedData(x, (np.arange(n) % 2).astype(np.float32), np.arange(n).astype(str),
                      np.arange(n).astype(str), np.arange(2, n + 2),
                      np.full(n, 'synthetic'), routes)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.d = fixture()
        self.s = Settings(smoke=True, permutations=3, batch_size=8, max_epochs=2)
        self.device = torch.device('cpu')

    def test_route_definition(self):
        r = np.array([[[.25] * 4, [1, 0, 0, 0]], [[0, 0, .5, .5], [.5, .5, 0, 0]]])
        np.testing.assert_allclose(routing_statistics(r), [[.5, 1, 1, 0], [0, .5, 1, .5]])
        for x in (r[:, 0], r + .1, r * np.nan, r - 1):
            with self.assertRaises(ValueError):
                routing_statistics(x)

    def test_feature_order_fallback_and_gradients(self):
        gate = RoutingGate(prior=.75)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 934)
        self.assertEqual(len(FEATURES), 11)
        x = torch.tensor([[0., 1., .9, .2, .4, .8, .3, .1],
                          [1., 1., .8, .4, .1, .2, .3, .4]], requires_grad=True)
        seen = []
        gate.sample_gate[0].register_forward_pre_hook(lambda m, v: seen.append(v[0]))
        p, a = gate(x)
        torch.testing.assert_close(seen[0][0], torch.tensor([0., 1., .9, .2, .7, .8, .6, .4, .8, .3, .1]))
        torch.testing.assert_close(a, torch.tensor([.5, .75]))
        torch.testing.assert_close(p, torch.tensor([.55, .7]))
        p.sum().backward()
        self.assertIsNone(x.grad)
        self.assertGreater(abs(gate.task_bias.grad.item()), 0)

    def test_cache_validation(self):
        d = self.d
        ref = GateData(d.inputs[:, :4], d.labels, d.peptide, d.receptor, d.source_row, d.split_type)
        self.assertEqual(check_alignment(d, ref), 0)
        for key in ('inputs', 'routes', 'source_row', 'labels', 'peptide'):
            bad = d.subset(np.arange(len(d.labels)))
            getattr(bad, key)[:] = getattr(bad, key)[::-1]
            with self.assertRaises(ValueError):
                check_alignment(bad, ref)
        for col in (2, 4):
            bad = d.subset(np.arange(len(d.labels)))
            bad.inputs[2, col] = .99
            with self.assertRaises(ValueError):
                check_alignment(bad, ref)

    def test_smoke_limits_and_no_benchmark(self):
        data = fixture(9000)
        parts = np.repeat(['train', 'validation', 'purged'], 3000)
        indices = smoke_indices(data, parts, 42)
        np.testing.assert_array_equal(indices, smoke_indices(data, parts, 42))
        self.assertEqual((parts[indices] == 'train').sum(), 2048)
        self.assertEqual((parts[indices] == 'validation').sum(), 512)
        self.assertEqual(len(indices), 2560)
        for part in ('train', 'validation'):
            ix = indices[parts[indices] == part]
            self.assertEqual(len(set(zip(data.scenario[ix], data.labels[ix]))), 6)
        pair = object.__new__(RoutedPair)
        pair.settings = self.s
        with self.assertRaisesRegex(ValueError, 'Smoke runs'):
            next(pair.benchmarks('ph'))

    def test_stratified_block_permutation(self):
        d = self.d
        a = shuffled_inputs(d.inputs, d.scenario, np.random.default_rng(42))
        np.testing.assert_array_equal(a[:, :4], d.inputs[:, :4])
        self.assertFalse(np.array_equal(a, d.inputs))
        for i in range(3):
            m = d.scenario == i
            self.assertCountEqual(list(map(tuple, a[m, 4:])), list(map(tuple, d.inputs[m, 4:])))
        gate = RoutingGate().eval()
        p, alpha = (t.detach().numpy() for t in gate(torch.tensor(d.inputs)))
        result = permutation(gate, d, self.device, self.s, p, alpha)
        self.assertEqual(result, permutation(gate, d, self.device, self.s, p, alpha))
        self.assertEqual(result['groups']['all']['changes']['abs_alpha_change']['mean'], 0.)

    def test_train_bins_and_degenerate_correlations(self):
        d = self.d
        v = np.arange(len(d.labels), dtype=float)
        self.assertAlmostEqual(correlation(v, -v)['rho'], -1.)
        self.assertIsNone(correlation(v, v * 0)['rho'])
        self.assertIsNone(correlation(v[:2], v[:2])['rho'])
        adv = nll(np.array([1, 0]), np.array([.2, .2])) - nll(np.array([1, 0]), np.array([.9, .9]))
        self.assertGreater(adv[0], 0)
        self.assertLess(adv[1], 0)
        edges = bin_edges(d.subset(slice(0, 24)))['all']
        result = associations(d.inputs, v, -v, v, v, edges)
        for k, entry in result['features'].items():
            self.assertEqual(entry['edges'], edges[k])
            self.assertEqual(sum(row['samples'] for row in entry['bins']), len(v))

    @patch('builtins.print')
    def test_resume_thresholds_and_snapshot(self, _print):
        with tempfile.TemporaryDirectory() as tmp:
            full, resumed = Path(tmp) / 'full', Path(tmp) / 'resumed'
            train, val = self.d.subset(slice(0, 30)), self.d.subset(slice(30, None))
            self.s.smoke = False  # synthetic fixture exercises the production threshold path
            old = DynamicExpertGate(prior=fit_task_prior(train.inputs, train.labels))
            base = {'thresholds': dict(joint=.2, sequential=.3, mean=.4, task_prior=.5, gate=.6),
                    'model': old.state_dict(), 'epoch': 3}
            def run(out, **kwargs):
                out.mkdir(exist_ok=True)
                return fit(train, val, 'pt', out, self.s, {}, self.device, base, **kwargs)
            self.assertTrue(run(full))
            self.assertFalse(run(resumed, stop_after=1))
            self.assertTrue(run(resumed, resume=True))
            self.assertEqual((full / 'history.json').read_bytes(), (resumed / 'history.json').read_bytes())
            model, state = load_best(resumed, 'pt', {}, self.device)
            with self.assertRaises(ValueError):
                load_best(resumed, 'ph', {}, self.device)
            with self.assertRaises(ValueError):
                load_best(resumed, 'pt', {'other': 1}, self.device)
            self.assertEqual(state['thresholds']['gate_v1'], .6)
            with patch('plm_unified.stage_final_FGM_Gate_MOE_v2_analysis.figures'):
                report = report_predictions(resumed / 'synthetic', 'pt', val, model, state,
                                            old, self.device, self.s)
            self.assertEqual(report['thresholds'], state['thresholds'])
            with (resumed / 'synthetic/predictions.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(val.labels))
            for row in rows:
                threshold = state['thresholds']['gate_v2']
                self.assertEqual(float(row['threshold']), threshold)
                self.assertEqual(int(row['prediction']), int(float(row['probability']) >= threshold))


if __name__ == '__main__':
    unittest.main()
