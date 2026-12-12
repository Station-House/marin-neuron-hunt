"""CPU tests for orchestration and independent scoring; no model weights."""
from contextlib import contextmanager
import time
import unittest
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import run_experiment as r


class FakeModel:
    def __init__(self):
        self.model = SimpleNamespace(layers=[None])
        self.active = None
        self.full_fail = False
        self.fail_once = False
        self.calls = 0
    def __call__(self, *, input_ids, use_cache):
        assert not use_cache
        self.calls += 1
        z = torch.zeros((*input_ids.shape, 8))
        z[..., 1] = 2
        if self.active:
            k, method = self.active
            if k == 6000 and self.full_fail:
                z[..., 1] += .2
                if self.fail_once:
                    self.full_fail = False
            elif k == 4992 and method == 'magnitude':
                z[..., 1] -= .01
            elif method == 'random':
                z[..., 1] -= 1
        return SimpleNamespace(logits=z)


class FakeHooks:
    def __init__(self, model):
        self.model = model
    @contextmanager
    def mask_mlp(self, layers, k, method, *, doc_ids, seed, thorough, expected_positions):
        self.model.active = (k, method)
        try:
            yield {'layers': len(layers), 'positions': len(layers) * expected_positions[0] * expected_positions[1]}
        finally:
            self.model.active = None
    @staticmethod
    def score(z, ids, base):
        lp = F.log_softmax(z[:, :-1].float(), -1)
        bp = F.log_softmax(base[:, :-1].float(), -1)
        loss = -lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        return {'loss': loss.mean(), 'loss_after_16': loss[:, 16:].mean(), 'loss_after_32': loss[:, 32:].mean(),
                'kl': (bp.exp() * (bp-lp)).sum(-1).mean(), 'agreement': (bp.argmax(-1)==lp.argmax(-1)).float().mean()}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.records = []
        self.runner = r.Runner(self.model, FakeHooks(self.model), torch.device('cpu'), time.monotonic()+300,
                               lambda mode, row: self.records.append((mode, row.copy())), width=6000, layers=1)
        self.row = {'doc_id': 123, 'token_ids': [1] * 257}
    def test_historical_two_forwards(self):
        result = self.runner.document(self.row, 'historical')
        self.assertEqual(self.runner.count, 2)
        self.assertEqual(set(result['conditions']), set(r.CONDITIONS[:2]))
    def test_evaluation_six_forwards(self):
        result = self.runner.document(self.row, 'evaluation')
        self.assertEqual(self.runner.count, 6)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(set(result['conditions']), set(r.CONDITIONS) | {'full_retention'})
    def test_pilot_nine_forwards_and_gates(self):
        result = self.runner.document(self.row, 'pilot')
        self.assertEqual(self.runner.count, 9)
        self.assertEqual(set(result['float64']), {'baseline','magnitude_4992','repeat_baseline','repeat_magnitude_4992'})
        self.assertTrue(all(g['passed'] for g in r.pilot_gates([result]*8).values()))
    def test_evaluation_failure_preserves_diagnostics(self):
        self.model.full_fail = True
        with self.assertRaisesRegex(RuntimeError, 'identity failure'):
            self.runner.document(self.row, 'evaluation')
        self.assertEqual(self.runner.count, 2)
        self.assertEqual(self.records[-1][1]['status'], 'invalid')
        self.assertGreater(self.records[-1][1]['diagnostics'][0]['initial_max_abs_difference'], 0)
    def test_pilot_identity_retry(self):
        self.model.full_fail = self.model.fail_once = True
        result = self.runner.document(self.row, 'pilot')
        self.assertEqual(self.runner.count, 11)
        self.assertTrue(result['diagnostics'][0]['repeat_identity_exact'])
    def test_pilot_unresolved_identity(self):
        self.model.full_fail = True
        with self.assertRaisesRegex(RuntimeError, 'Unresolved pilot'):
            self.runner.document(self.row, 'pilot')
        self.assertEqual(self.runner.count, 4)
    def test_reference_score(self):
        g = torch.Generator().manual_seed(48)
        z = torch.randn(1,257,17,generator=g)
        ids = torch.randint(0,17,(1,257),generator=g)
        expected = F.cross_entropy(z[0,:-1].double(),ids[0,1:],reduction='none')
        for key,n in zip(r.a.WINDOWS,(0,16,32)):
            self.assertAlmostEqual(r.reference_score(z,ids)[key],expected[n:].mean().item(), places=12)
    def test_deadline(self):
        self.runner.deadline = time.monotonic()-1
        with self.assertRaises(TimeoutError):
            self.runner.document(self.row, 'evaluation')
        self.assertEqual(self.runner.count, 0)
    def test_forward_cap(self):
        self.runner.count = r.MAX_FORWARDS
        with self.assertRaisesRegex(RuntimeError,'Forward budget'):
            self.runner.document(self.row, 'evaluation')
        self.assertEqual(self.runner.count, r.MAX_FORWARDS)
    def test_partial_analysis_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'Wrong evaluation'):
            r.complete_analysis({'evaluation': []}, [])

if __name__ == '__main__':
    unittest.main()
