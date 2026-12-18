"""Check last-block row selection and loss indexing without accelerator hardware."""
import os
import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(root / 'scripts'), str(root / 'deps')] + sys.path):
    import patch_megatron_logits as logits
    import qwen_last_plan as plan


class LastBlockTests(unittest.TestCase):

    def tearDown(self):
        plan.pending.clear()
        plan.active = None
        plan.used = 0
        plan.build.cache_clear()

    def test_order_per_batch(self):
        queued = []
        for prefix in (16, 96, 512, 1008):
            positions = torch.cat((torch.arange(prefix * 2), torch.arange(2 * (prefix + plan.S - plan.N), 16384)))
            label = torch.zeros((2, plan.S), dtype=torch.long)
            plan.enqueue(label, positions)
            queued.append((label, positions, prefix))
        for label, positions, prefix in queued:
            choice = plan.begin()
            self.assertEqual(choice.prefix, prefix)
            order = torch.arange(16384).to(torch.uint8).view(8192, 2)
            self.assertTrue(torch.equal(choice.pick(order).flatten(), order.flatten()[positions]))
            self.assertIs(plan.end(label), choice)
        self.assertFalse(plan.pending)

    def test_reject_crossed_batches(self):
        labels = torch.zeros((2, plan.S), dtype=torch.long)
        plan.enqueue(labels, torch.arange(17))
        plan.begin()
        with self.assertRaisesRegex(RuntimeError, 'Cross-microbatch'):
            plan.end(labels.clone())

    def test_reject_ambiguous_indices(self):
        labels = torch.zeros((2, plan.S), dtype=torch.long)
        for bad in ([], [-1], [1, 1], [8, 4], [16384], list(range(2049))):
            with self.assertRaises((ValueError, RuntimeError)):
                plan.enqueue(labels, torch.tensor(bad, dtype=torch.long))
        self.assertFalse(plan.pending)

    @patch.dict(os.environ, QWEN_LAST_COMPACT='1', RANK='8')
    def test_shifted_positions_and_gradients(self):

        def prepare(args, data, vp_stage):
            data['labels'] = data['labels'].clone()
            return {'labels': data['labels'].clone()}

        def head(model, x, ids, pos, labels):
            return (x.squeeze(1).sum(-1) * labels).view_as(labels)

        args = SimpleNamespace(
            task_type='causal_lm', tensor_model_parallel_size=1, context_parallel_size=1, padding_free=False)
        model = SimpleNamespace(post_process=True, training=True)
        generator = torch.Generator().manual_seed(98701)
        selections = [
            torch.tensor([0, 1, 2, 16382]),
            torch.tensor([1, 8000, 16383]),
            torch.randperm(16384, generator=generator)[:1814]
        ]
        with patch.object(logits, '_orig', head):
            for positions in selections:
                labels = torch.full((16384, ), -100, dtype=torch.long)
                labels[positions] = 3
                labels = labels.view(8192, 2).T
                sample = logits._batch_with_cpu_positions(prepare)(args, {'labels': labels})['labels']
                choice = plan.begin()
                self.assertEqual(bool(choice.prefix), len(positions) == 4)
                h = torch.randn((8192, 2, 4), generator=generator, requires_grad=True)
                output = logits._postprocess(model, choice.pick(h), None, None, sample)
                expected = h.sum(-1).T * labels.masked_fill(labels == -100, 0)
                self.assertTrue(torch.equal(output, expected))
                self.assertTrue(
                    torch.equal(torch.autograd.grad(output.sum(), h)[0],
                                torch.autograd.grad(expected.sum(), h)[0]))
