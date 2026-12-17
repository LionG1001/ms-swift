"""Exercise the production placement and checkpoint conversion without MUSA."""
import hashlib
import runpy
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
PLACEMENT = runpy.run_path(str(SCRIPTS / 'qwen_expert_placement.py'))
ORDERS = PLACEMENT['read_placement'](SCRIPTS / 'qwen_expert_placement.json')


def ownership(orders):
    groups = (sorted(order[i:i + 32]) for order in orders for i in range(0, 128, 32))
    return hashlib.sha256(bytes(expert for group in groups for expert in group)).hexdigest()


class PlacementTests(unittest.TestCase):

    def test_ep_ownership(self):
        # e26601f: preserve every EP shard, not just a permutation of 128 IDs.
        self.assertEqual(ownership(ORDERS), '39f2fe8121a7485c1bd0f591f7ee0f93dc90f810ffecfc71a5de5b2d8138e7bd')
        changed = [list(order) for order in ORDERS]
        changed[0][31], changed[0][32] = changed[0][32], changed[0][31]
        self.assertNotEqual(ownership(ORDERS), ownership(changed))

    def test_checkpoint_round_trip(self):
        rekey = PLACEMENT['rekey_experts']
        projections = ('gate_proj', 'up_proj', 'down_proj')
        state = {f'mlp.experts.{e}.{p}.weight': (e, p) for e in range(128) for p in projections}
        state['mlp.router.weight'] = 'router'
        for order in ORDERS:
            inverse = sorted(range(128), key=order.__getitem__)
            physical = rekey(state, 'mlp.', inverse)
            for slot, expert in enumerate(order):
                for projection in projections:
                    self.assertEqual(physical[f'mlp.experts.{slot}.{projection}.weight'], (expert, projection))
            self.assertEqual(rekey(physical, 'mlp.', order), state)
