"""Build Megatron's TEGroupedMLP exactly as the trainer does and print how its weights are stored.
One GPU, inside the training image:

    MTHREADS_VISIBLE_DEVICES=0 MUSA_VISIBLE_DEVICES=0 python3 inspect_te_grouped_mlp.py
"""
import os

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1"); os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29777")
dist.init_process_group(backend="gloo", rank=0, world_size=1)
from megatron.core import parallel_state  # noqa: E402
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.transformer.moe import experts as E  # noqa: E402
from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEColumnParallelGroupedLinear, TERowParallelGroupedLinear)
from megatron.core.transformer.enums import AttnBackend  # noqa: E402

cfg = TransformerConfig(num_layers=2, hidden_size=2048, num_attention_heads=16, num_moe_experts=128,
                        moe_router_topk=8, moe_ffn_hidden_size=768, gated_linear_unit=True,
                        activation_func=torch.nn.functional.silu, add_bias_linear=False,
                        moe_grouped_gemm=True, moe_token_dispatcher_type="allgather",
                        expert_model_parallel_size=1, attention_backend=AttnBackend.flash)
cfg.moe_ffn_hidden_size = 768
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
sub = E.GroupedMLPSubmodules(linear_fc1=TEColumnParallelGroupedLinear, linear_fc2=TERowParallelGroupedLinear,
                             activation_func=None)
m = E.TEGroupedMLP(num_local_experts=4, config=cfg, submodules=sub,
                   pg_collection=ProcessGroupCollection.use_mpu_process_groups()).to("musa:0")
w1 = m.linear_fc1.weight1
w2 = m.linear_fc2.weight2
print("weight1 type", type(w1).__name__, "len", len(w1))
print("weight1[0] type", type(w1[0]).__name__, "shape", tuple(w1[0].shape), "dtype", w1[0].dtype, "shape len", len(w1[0].shape))
print("list(weight1) ->", type(list(w1)), "elem", type(list(w1)[0]).__name__, "elem shape", tuple(list(w1)[0].shape))
print("weight2[0] shape", tuple(w2[0].shape))
print("is ParameterList:", isinstance(w1, torch.nn.ParameterList), "| named_parameters sample:",
      [n for n, _ in m.named_parameters()][:3])
print("stack shape", tuple(torch.stack(list(w1)).shape), "stack of w2", tuple(torch.stack(list(w2)).shape))
