"""Memory-bounded cross-entropy over a contiguous, unsharded BF16 vocabulary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _vocab_partials(Logits, Maxima, Totals, Vocab: tl.constexpr,
                    Tiles: tl.constexpr, Tile: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    columns = tile * Tile + tl.arange(0, Tile)
    row_start = row.to(tl.int64) * Vocab
    x = tl.load(Logits + row_start + columns, columns < Vocab, other=-float("inf")).to(tl.float32)
    largest = tl.max(x, 0)
    total = tl.sum(tl.exp(x - largest), 0)
    tl.store(Maxima + row * Tiles + tile, largest)
    tl.store(Totals + row * Tiles + tile, total)


@triton.jit
def _row_loss(Logits, Targets, Maxima, Totals, Loss, Normalizer,
              Vocab: tl.constexpr, Tiles: tl.constexpr, TileCount: tl.constexpr):
    row = tl.program_id(0)
    tiles = tl.arange(0, TileCount)
    maximum = tl.load(Maxima + row * Tiles + tiles, tiles < Tiles, other=-float("inf"))
    total = tl.load(Totals + row * Tiles + tiles, tiles < Tiles, other=0)
    largest = tl.max(maximum, 0)
    log_total = tl.log(tl.sum(total * tl.exp(maximum - largest), 0))
    label = tl.load(Targets + row)
    valid = (label >= 0) & (label < Vocab)
    target_logit = tl.load(Logits + row.to(tl.int64) * Vocab + label, valid, other=0).to(tl.float32)
    tl.store(Normalizer + row, largest + log_total)
    tl.store(Loss + row, tl.where(valid, (largest - target_logit) + log_total, float("nan")))


@triton.jit
def _vocab_gradient(Logits, Targets, Normalizer, Upstream, Gradients,
                     Vocab: tl.constexpr, Tile: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    columns = tile * Tile + tl.arange(0, Tile)
    mask = columns < Vocab
    row_start = row.to(tl.int64) * Vocab
    x = tl.load(Logits + row_start + columns, mask, other=-float("inf")).to(tl.float32)
    log_total = tl.load(Normalizer + row)
    label = tl.load(Targets + row)
    dy = tl.load(Upstream + row).to(tl.float32)
    gradient = (tl.exp(x - log_total) - (columns == label).to(tl.float32)) * dy
    tl.store(Gradients + row_start + columns, gradient, mask)


class _VocabularyCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, replay_stats):
        if replay_stats:
            loss, normalizer = replay_stats
        else:
            rows, vocab = logits.shape
            tile = 4096
            tiles = triton.cdiv(vocab, tile)
            maxima = torch.empty((rows, tiles), device=logits.device, dtype=torch.float32)
            totals = torch.empty_like(maxima)
            loss = torch.empty((rows,), device=logits.device, dtype=torch.float32)
            normalizer = torch.empty_like(loss)
            _vocab_partials[(tiles, rows)](logits, maxima, totals, vocab, tiles, tile, num_warps=8)
            _row_loss[(rows,)](logits, targets, maxima, totals, loss, normalizer,
                                vocab, tiles, triton.next_power_of_2(tiles), num_warps=1)
            if replay_stats is not None:
                # Keep per-row FP32 data only. Checkpoint replay still regenerates logits.
                replay_stats.extend((loss.detach(), normalizer))
        ctx.save_for_backward(logits, targets, normalizer)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        logits, targets, normalizer = ctx.saved_tensors
        rows, vocab = logits.shape
        tile = 4096
        grad_logits = torch.empty_like(logits)
        _vocab_gradient[(triton.cdiv(vocab, tile), rows)](
            logits, targets, normalizer, grad_loss.contiguous(), grad_logits, vocab, tile, num_warps=8,
        )
        return grad_logits, None, None


def tiled_vocab_cross_entropy(logits, targets, *, replay_stats=None):
    if (logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0
            or not logits.is_contiguous() or logits.dtype != torch.bfloat16 or logits.device.type != "musa"
            or targets.shape != (logits.shape[0],) or not targets.is_contiguous()
            or targets.dtype not in (torch.int32, torch.int64) or targets.device != logits.device):
        raise ValueError("Expected contiguous MUSA BF16 vocabulary logits and matching integer labels.")
    return _VocabularyCrossEntropy.apply(logits, targets, replay_stats)
