"""CPU checks of EP4 metadata exchange, including the reference path."""
import sys
import torch
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
with patch.dict(sys.modules, {'qwen_compact_permutation': Mock()}):
    import qwen_ep_fanout as peer
    import qwen_local_route_packets as route


@patch.object(route, 'VERIFY_WARMUP', True)
class PacketTests(unittest.TestCase):

    def transaction(self, ipc, *, faulty=None, checks=0):
        # Synthetic words are opaque. The mock local rank owns the third slice.
        words = torch.arange(32, dtype=torch.int32).reshape(4, 8)
        values = torch.ones((1, 128), dtype=torch.bfloat16, requires_grad=True)
        selected = torch.ones((4, 8), dtype=torch.bfloat16)
        selected[2, 0] = -2

        def exchange(src, dst, *, reduce):
            dst.copy_(selected[2:3] if reduce else words)
            if faulty == ('backward' if reduce else 'forward'):
                dst[0, 0] += 1

        arena = Mock(packet_checks=[checks, checks])
        arena.packets.side_effect = exchange
        group = object()
        with ExitStack() as stack:

            def substitute(name, **opts):
                return stack.enter_context(patch.object(route, name, **opts))

            dist = substitute('dist')
            dist.get_world_size.return_value = 4
            dist.get_rank.return_value = 2
            dist.all_gather_into_tensor.side_effect = lambda out, src, group: out.copy_(words)
            dist.reduce_scatter_tensor.side_effect = lambda out, src, group: out.copy_(selected[2:3])
            substitute('pack_metadata', return_value=words[2:3])
            substitute('unpack_local', side_effect=lambda x, lut: (torch.ones_like(x, dtype=torch.bool), x.bfloat16()))
            substitute('pack_local_grad', return_value=selected)
            restore = substitute('restore_grad', return_value=torch.full_like(values, -2.))
            mask, probs = route.LocalRoutes.apply(None, values, torch.tensor([0]), group, arena if ipc else None)
            self.assertFalse(mask.requires_grad)
            self.assertTrue(torch.equal(probs, words.bfloat16()))
            probs.sum().backward()
            self.assertTrue(torch.equal(values.grad, torch.full_like(values, -2.)))
            saved, result = restore.call_args.args
            self.assertTrue(torch.equal(saved, words[2:3]))
            self.assertTrue(torch.equal(result, selected[2:3]))
            self.assertEqual(arena.packets.call_count, 2 if ipc else 0)
            verify = ipc and checks < 32
            self.assertEqual(arena.check_completion.call_count, 2 if verify else 0)
            self.assertEqual(arena.packet_checks, [checks + int(verify)] * 2)
            self.assertEqual(dist.all_gather_into_tensor.call_count, int(not ipc or verify))
            self.assertEqual(dist.reduce_scatter_tensor.call_count, int(not ipc or verify))

    def test_transport_and_check_limit(self):
        self.transaction(False)
        self.transaction(True, checks=31)
        self.transaction(True, checks=32)

    def test_corruption_is_fatal(self):
        for direction in ('forward', 'backward'):
            with self.assertRaisesRegex(RuntimeError, 'packet mismatch'):
                self.transaction(True, faulty=direction)

    def test_ineligible_buffer(self):
        x = torch.empty((16384, 8), dtype=torch.int32)
        y = torch.empty((65536, 8), dtype=torch.int32)
        arena = Mock(device=x.device, writer=None, rows=16384)
        for src, dst in [(x.float(), y), (x[1:], y), (x, y[1:]), (x, y.t().contiguous().t())]:
            with self.assertRaisesRegex(RuntimeError, 'Invalid EP'):
                peer.Fanout.packets(arena, src, dst, reduce=False)
        arena.writer = 1
        with self.assertRaisesRegex(RuntimeError, 'pending publish'):
            peer.Fanout.packets(arena, x, y, reduce=False)
        arena.lib.route_packets.assert_not_called()
