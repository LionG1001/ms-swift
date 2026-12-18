"""Balance cyclic MATE dW work across the physical MP residues of the stored expert index."""
import os
import torch
import triton
import triton.language as tl
from qwen_balance_plan import remap
from qwen_runtime import VERIFY_WARMUP, physical_mps
from qwen_slot_plan import plan


@triton.jit
def _permute_column(x, order, cols: tl.constexpr, tile: tl.constexpr):
    # Each CTA owns the same columns of all 32 experts. No other CTA
    # touches these elements. Capture every source before any thread writes.
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    dst = tl.arange(0, 32)
    src = tl.load(order + dst).to(tl.int32)
    data = tl.load(x + src[:, None] * cols + col[None, :])
    tl.debug_barrier()
    tl.store(x + dst[:, None] * cols + col[None, :], data)


def inplace(x, order, check):
    expected = x.index_select(0, order) if check else None
    assert x.shape[0] == 32 and x.shape[1] % 256 == 0
    _permute_column[(x.shape[1] // 256, )](x, order, x.shape[1], 256, num_warps=4)
    if check and not torch.equal(x.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError('Mismatched in-place expert move')


class Slots:

    def __init__(self, order, device):
        inverse = [0] * len(order)
        for i, j in enumerate(order):
            inverse[j] = i
        if [order[i] for i in inverse] != list(range(32)):
            raise RuntimeError('Bad physical order')
        self.order = torch.tensor(order, dtype=torch.long, device=device)
        self.inverse = torch.tensor(inverse, dtype=torch.long, device=device)
        self.cpu = torch.tensor(order, dtype=torch.long, device='cpu')
        self.calls = 0


def storage(proj, grad):
    values = [getattr(proj, f'weight{i}') for i in reversed(range(32))]
    if grad:
        values = [w.main_grad for w in values]
    first = values[0]
    size = first.numel()
    if not all(w.dtype == torch.bfloat16 and w.is_contiguous() and w.shape == first.shape
               and w.data_ptr() == first.data_ptr() + i * 2 * size for i, w in enumerate(values)):
        raise RuntimeError('Expected contiguous reversed BF16 expert storage')
    return first.detach().as_strided((32, size), (size, 1))


@torch.no_grad()
def move(layer, slots, restore, check):
    order, back = (slots.inverse, slots.order) if restore else (slots.order, slots.inverse)
    for proj in (layer.experts.linear_fc1, layer.experts.linear_fc2):
        for grad in ([False, True] if restore else [False]):
            x = storage(proj, grad)
            inplace(x, order, VERIFY_WARMUP and check)


def begin(state):
    state.slot_count = 0
    if not getattr(state, 'previous', None):
        return
    for layer, hist, swaps in zip(state.layers, state.previous, state.plans, strict=True):
        dispatch = layer.token_dispatcher
        if not getattr(dispatch, '_qwen_physical', False):
            continue
        # Previous counts are by owner, accounting for this step's ownership exchange.
        rows = remap(hist, swaps)[state.lane][::-1]
        order = plan(rows, physical_mps(state.device))
        slots = Slots(order, state.device)
        move(layer, slots, False, state.step == 2 and state.slot_count == 0)
        dispatch._qwen_slots = slots
        state.slot_count += 1


def finish(state):
    checks = calls = 0
    for layer in state.layers:
        dispatch = layer.token_dispatcher
        slots = getattr(dispatch, '_qwen_slots', None)
        if slots is None:
            continue
        if not slots.calls:
            raise RuntimeError('Expert slot layout not consumed')
        move(layer, slots, True, state.step == 2 and checks == 0)
        del dispatch._qwen_slots
        checks += 1
        calls += slots.calls
    if checks != state.slot_count or (state.step > 1 and checks == 0):
        raise RuntimeError('Slot restore count mismatch')
    print(f"QWEN_SLOTS rank={os.environ['RANK']} step={state.step} restored={checks} calls={calls}", flush=True)
