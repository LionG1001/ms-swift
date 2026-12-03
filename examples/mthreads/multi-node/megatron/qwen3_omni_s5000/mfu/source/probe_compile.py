import os

import torch
import torch_musa  # noqa: F401
import torch._dynamo.config as dc
import torch._inductor.config as ic

print("env TORCHDYNAMO_DISABLE=", os.environ.get("TORCHDYNAMO_DISABLE"), "TORCH_COMPILE_DEBUG=", os.environ.get("TORCH_COMPILE_DEBUG"))
print("dynamo.disable=", dc.disable, "suppress_errors=", dc.suppress_errors, "inline_inbuilt_nn_modules=", getattr(dc, "inline_inbuilt_nn_modules", None))
print("inductor.fx_graph_cache=", ic.fx_graph_cache, "fallback_random=", getattr(ic, "fallback_random", None))


def f(x, w):
    return torch.nn.functional.silu(x @ w + 1.0)


cf = torch.compile(f, dynamic=False)
x = torch.randn(1024, 1024, device="musa")
w = torch.randn(1024, 1024, device="musa")
y = cf(x, w)
print("compiled ok:", tuple(y.shape), "frames:", torch._dynamo.utils.counters["stats"])
