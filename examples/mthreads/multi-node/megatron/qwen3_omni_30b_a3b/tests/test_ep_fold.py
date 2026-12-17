"""Check the stripe layout without requiring MUSA or a distributed job."""
import unittest


class FoldTests(unittest.TestCase):

    def test_each_partial_has_one_private_slot(self):
        rows = 16384
        relay_rows = 1536
        capacity = 4 * rows + 12 * relay_rows
        occupied = [bytearray(capacity) for _ in range(8)]
        for rank in range(8):
            first, src = rank // 4 * 4, rank % 4
            for dst in range(4):
                for row in range(rows):
                    band = row % 16
                    if src == dst or band < 6:
                        board, offset = first + dst, src * rows + row
                    elif band >= 12:
                        board, offset = rank, dst * rows + row
                    else:
                        board = 4 - first + (src + dst + row // 16) % 4
                        slot = 3 * src + dst - int(dst > src)
                        offset = 4 * rows + slot * relay_rows + (band - 6) * 256 + row // 64
                        self.assertGreaterEqual(offset, 4 * rows)
                    self.assertEqual(occupied[board][offset], 0)
                    occupied[board][offset] = 1
        for board in occupied:
            self.assertEqual(sum(board), 4 * rows)
            self.assertTrue(all(board[4 * rows:]))

    def test_four_rows_per_block(self):
        blocks, lanes, threads = 960, 64, 256
        groups = threads // lanes
        positions = bytearray(4 * 16384)
        for block in range(blocks):
            for group in range(groups):
                for pos in range(block * groups + group, len(positions), blocks * groups):
                    positions[pos] += 1
        self.assertEqual(positions, bytes([1]) * len(positions))
        for group in range(groups):
            ids = range(group * lanes, (group + 1) * lanes)
            columns = [tid % lanes + segment * lanes for segment in range(groups) for tid in ids]
            self.assertEqual(columns, list(range(256)))
            self.assertEqual([tid % lanes for tid in ids if tid % lanes < 8], list(range(8)))
