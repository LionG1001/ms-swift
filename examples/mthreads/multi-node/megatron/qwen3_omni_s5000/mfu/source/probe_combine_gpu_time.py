"""GPU time of the combine variants at the real shape (the other half of the padded path).

The dispatch kernels are fine (0.82 ms GPU, TE's permute is 0.43 ms), yet the fused run's step is
110 s versus 88 s for the torch-op version and 83.6 s baseline. The combine is the remaining
difference: our path does scaled + index_add_ (or a Triton scatter), the stock path does TE's fused
unpermute. This times each on the GPU, with bf16 and fp32 accumulators.
"""
import torch
from transformer_engine.pytorch.permutation import moe_permute_with_probs, moe_unpermute

dev = "musa"
G, H = 32, 2048
T = 32768
torch.manual_seed(0)
logits = torch.randn(T, G, device=dev) + torch.linspace(1.5, -1.5, G, device=dev)
routing = torch.zeros(T, G, device=dev, dtype=torch.int32)
routing.scatter_(1, torch.topk(logits, 2, dim=-1).indices, 1)
probs = (torch.softmax(logits, -1) * routing).to(torch.bfloat16)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.1
pairs = int(routing.sum().item())
routing_b = routing.to(torch.bool)

permuted, row_id = moe_permute_with_probs(hidden, probs, routing_b, num_out_tokens=pairs)[:2]
expert_out = torch.randn_like(permuted)


def gpu_ms(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n


print(f"row_id map shape: {tuple(row_id.shape)}")

# our combine: scaled copy + index_add_
token = torch.arange(pairs, device=dev, dtype=torch.int64) % T
prob_row = torch.rand(pairs, device=dev, dtype=torch.bfloat16)


def ours():
    scaled = torch.empty_like(expert_out)
    torch.mul(expert_out, prob_row.unsqueeze(-1), out=scaled)
    out = torch.zeros(T, H, dtype=expert_out.dtype, device=dev)
    out.index_add_(0, token, scaled)
    return out


print(f"scaled copy + index_add_       : {gpu_ms(ours):6.2f} ms")
print(f"  mul only                     : {gpu_ms(lambda: torch.mul(expert_out, prob_row.unsqueeze(-1))):6.2f} ms")
out_bf = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
print(f"  index_add_ bf16 (in place)   : {gpu_ms(lambda: out_bf.index_add_(0, token, expert_out)):6.2f} ms")
out_f32 = torch.zeros(T, H, dtype=torch.float32, device=dev)
print(f"  index_add_ fp32 (in place)   : {gpu_ms(lambda: out_f32.index_add_(0, token, expert_out.float())):6.2f} ms")

# index_add_ on a sorted vs unsorted index (our rows are expert-major, i.e. scattered token ids)
token_sorted = torch.sort(token).values
print(f"  index_add_ bf16 sorted idx   : {gpu_ms(lambda: out_bf.index_add_(0, token_sorted, expert_out)):6.2f} ms")
