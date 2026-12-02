"""Core method invariants; CPU only, no external datasets or weights."""
import gzip
import json
import unittest

import torch

from vtda.data import CONFIG, protocol
from vtda.memory import BenefitMemory, candidate_benefits
from vtda.protection import HistoricalWeightGuard
from vtda.sparse import SparseLinear, allocate_counts, quota_mask


class MethodTests(unittest.TestCase):
    def test_free_quota_and_strict_parameter_protection(self):
        scores = torch.tensor([9., 8., 7., 3., 2., 1.])
        old = torch.tensor([True, True, True, False, False, False])
        mask = quota_mask(scores, 3, old, 1)
        self.assertEqual(mask.tolist(), [1., 1., 0., 1., 0., 0.])
        self.assertEqual(sum(allocate_counts([5, 8, 12], .5)), round(25 * .5))
        layer = SparseLinear(6, 1)
        guard = HistoricalWeightGuard(layer, {'weight': old[None]})
        opt = torch.optim.AdamW(layer.parameters(), lr=.1, weight_decay=.2)
        before = layer.weight.detach().clone()
        layer(torch.ones(1, 6), mask[None]).sum().backward()
        guard.step(opt)
        self.assertTrue(torch.equal(before[0, old], layer.weight[0, old]))
        self.assertNotEqual(float(before[0, 3]), float(layer.weight[0, 3]))

    def test_utility_null_and_supervision(self):
        torch.manual_seed(42)
        model = BenefitMemory(8, 'kv_benefit', slots=4, detach_visual=False)
        x, m, text = torch.randn(3, 8), torch.randn(4, 8), torch.randn(5, 8)
        z, weights, values = model(x, m, text)
        self.assertTrue(torch.allclose(weights.sum(1), torch.ones(3)))
        self.assertTrue(torch.allclose(z, torch.nn.functional.normalize(x) + .2 * weights[:, 1:] @ values))
        target = candidate_benefits(x, values, text, torch.tensor([0, 2, 4]))
        self.assertTrue(torch.allclose(target['benefits'][:, 0], torch.zeros(3), atol=1e-6))
        self.assertFalse(target['targets'].requires_grad)

    def test_public_splits(self):
        for name in ('S2S', 'S2R-Indoor', 'S2R-Outdoor', 'Ext-S', 'Ext-R'):
            cfg, splits = protocol(name)
            support, test = set(), set()
            self.assertEqual(len(splits), len(cfg['sessions']))
            for t, (classes, split) in enumerate(zip(cfg['sessions'], splits)):
                self.assertEqual(set(y for _, y in split['train']), set(classes))
                if t:
                    self.assertEqual(len(split['train']), 5 * len(classes))
                support.update(p for p, _ in split['train'])
                test.update(p for p, _ in split['test'])
            self.assertFalse(support & test)
            self.assertFalse(any(p.startswith('/') for p in support | test))

    def test_pseudo_task_partition(self):
        with gzip.open(CONFIG / 'pseudo_tasks.json.gz', 'rt') as f:
            plan = json.load(f)
        reserved, train_queries, held_out = set(), set(), set()
        for episode in plan['episodes']:
            support = set(episode['history_support'] + episode['novel_support'])
            query = set(episode['history_query'] + episode['novel_query'])
            self.assertFalse(support & query)
            reserved.update(support | query)
            if episode['phase'] == 'development':
                for key in ('history_query', 'novel_query'):
                    train_queries.update(episode[key][i] for i in episode[key+'_reader_indices'])
            else:
                held_out.update(episode['novel_query'])
        self.assertFalse(train_queries & held_out)
        self.assertFalse(reserved & set(plan['teacher_train_indices']))


if __name__ == '__main__':
    unittest.main()
