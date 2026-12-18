"""CPU invariants for publishing the same BF16 input to three peers."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
with patch.dict(sys.modules, {'qwen_compact_permutation': Mock()}):
    import qwen_ep_fanout as peer


class PushRowsTests(unittest.TestCase):

    def test_vote(self):
        for push in (False, True):
            votes = [(rank, None, True, False, push, push) for rank in range(8)]
            self.assertEqual(peer._push_enabled(votes, push), push)
            with self.assertRaises(RuntimeError):
                peer._push_enabled(votes[:-1], push)
            for rank in range(8):
                for field in ([2, 4, 5] if push else [4, 5]):
                    invalid = [list(row) for row in votes]
                    invalid[rank][field] = not invalid[rank][field]
                    with self.assertRaises(RuntimeError):
                        peer._push_enabled(invalid, push)

    def test_direct_and_relay_addresses(self):
        rows = 16384
        direct, pushed, stripe = rows // 2, rows // 8, rows // 8
        # The first four fold slots belong to this local EP group. Opposite-group
        # fold relay payloads begin beyond this array. Unwritten rows remain invalid.
        buffers = [[None] * (5 * rows) for _ in range(8)]

        def store(device, start, source, offset, count):
            self.assertLessEqual(start + count, len(buffers[device]))
            self.assertFalse(any(v is not None for v in buffers[device][start:start + count]))
            base = source * rows + offset
            buffers[device][start:start + count] = range(base, base + count)

        for source in range(8):
            lane = source % 4
            first = source - lane
            store(source, 0, source, 0, direct)
            for dest in range(4):
                if dest != lane:
                    store(first + dest, rows + lane * pushed, source, 0, pushed)
                offset = direct + (dest + lane) % 4 * stripe
                store(4 - first + dest, direct + lane * stripe, source, offset, stripe)

        for rank in range(8):
            first = rank // 4 * 4
            for src in range(4):
                device = first + src
                if device == rank:
                    continue
                for row in range(rows):
                    if row < pushed:
                        value = buffers[rank][rows + src * pushed + row]
                    elif row < direct:
                        value = buffers[device][row]
                    else:
                        section, within = divmod(row - direct, stripe)
                        via = (section - src) % 4
                        value = buffers[4 - first + via][direct + src * stripe + within]
                    self.assertEqual(value, device * rows + row)
