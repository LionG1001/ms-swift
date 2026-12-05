"""Where does this fixture route? Per-expert load and how it spreads over the EP ranks.

The 2-node trace shows the node-internal EP collectives (8 MB AllGather) taking p50 1.17 ms while
the fastest calls take 105 us, and _GroupedLinearBackward p50 1.6 ms vs p90 9.9 ms: the ranks
wait for each other, i.e. the expert load is uneven across the EP group. The fixture repeats one
synthetic utterance 192 times, so every token routes almost identically; if the hot experts land in
one contiguous block (Megatron assigns expert e to rank e // num_local_experts), one rank carries
most of the work.

This runs the real router on one fixture row and prints the per-expert pair counts and the
per-rank totals for EP=4 (32 local experts per rank), plus what a contiguous-vs-balanced
assignment would give.
"""
import json
import sys

import torch

dev = "musa"
model_dir = sys.argv[1]
manifest = json.load(open(sys.argv[2], encoding="utf-8"))
row = json.loads(open(sys.argv[3], encoding="utf-8").readline())

from swift.model import get_processor
from swift.template import get_template
from transformers import AutoConfig, AutoModelForCausalLM

processor = get_processor(model_dir)
template = get_template(processor, template_type="qwen3_omni", max_length=16384, template_backend="jinja")
template.set_mode("train")
enc = template.encode(row)
input_ids = torch.tensor(enc["input_ids"], device=dev)[None]
cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
thinker = cfg.thinker_config
text_cfg = getattr(thinker, "text_config", thinker)
n_layers = text_cfg.num_hidden_layers
n_experts = text_cfg.num_experts
topk = text_cfg.num_experts_per_tok

from transformers import AutoModelForCausalLM  # noqa: F811,E402

# Running the full 30B thinker just for routing is expensive; instead feed the hidden states
# through the embedding + first layers is also expensive. Practical shortcut: the router input is
# the layer's hidden state, which we do not have without the forward. So run the real model on
# the single row, hooks capture routing maps.
maps = []
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev)


def hook(mod, inp, out):
    # megatron is not involved here: HF MoE block returns routing in its own format
    pass


# HF Qwen3-Omni MoE: each decoder layer's mlp has a `gate`; route from its logits on the hidden state
# is what the forward does. Capture top-k ids per layer with forward hooks on the gate modules.
router_maps = []


def make_hook(layer_idx):
    def h(mod, args, output):
        logits = output if torch.is_tensor(output) else output[0]
        top = torch.topk(logits.float(), topk, dim=-1).indices[0]      # [T, k]
        m = torch.zeros(logits.shape[1], n_experts, dtype=torch.bool, device=logits.device)
        m.scatter_(1, top, True)
        router_maps.append((layer_idx, m))
    return h


for name, mod in model.named_modules():
    if name.endswith(".mlp.gate") or name.endswith(".gate"):
        pass
handles = []
target = getattr(model, "model", model)
for li, layer in enumerate(target.layers):
    gate = getattr(getattr(layer, "mlp", None), "gate", None)
    if gate is not None:
        handles.append(gate.register_forward_hook(make_hook(li)))
print(f"gate hooks: {len(handles)}")

audio_path = row["audios"][0]
import librosa  # noqa: E402

wav, sr = librosa.load(audio_path, sr=processor.audio_processor.sampling_rate)
inputs = processor(text=row["messages"][0]["content"], audio=wav, sampling_rate=sr, return_tensors="pt").to(dev)
with torch.no_grad():
    model.generate(**inputs, max_new_tokens=8, do_sample=False)
for h_ in handles:
    h_.remove()
print(f"captured routing maps for {len(router_maps)} layers")

ep = 4
per_rank_contig = torch.zeros(ep, dtype=torch.long)
per_rank_spread = torch.zeros(ep, dtype=torch.long)
worst = []
for li, m in router_maps:
    counts = m.sum(0)                                   # [E]
    total = int(counts.sum())
    contig = counts.view(ep, -1).sum(1)                 # Megatron: contiguous blocks
    per_rank_contig += contig.cpu()
    spread = counts.view(-1, ep).sum(0)                 # strided assignment: e % ep
    per_rank_spread += spread.cpu()
    worst.append((li, total, counts.max().item(), counts.float().mean().item(), contig.tolist()))
tot = per_rank_contig.sum().item()
print("per-rank pair share, contiguous (current):", (100 * per_rank_contig / tot).tolist())
print("per-rank pair share, strided  (e % ep)   :", (100 * per_rank_spread / tot).tolist())
for li, total, mx, mean, contig in worst[:5]:
    print(f"layer {li}: pairs={total} max/mean expert={mx/mean:.1f} contiguous per-rank={contig}")
