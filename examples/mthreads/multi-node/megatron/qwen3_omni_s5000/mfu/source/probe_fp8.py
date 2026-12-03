"""Probe fp8 capability of the MUSA stack: torch dtype, mublas/torch._scaled_mm, TE fp8 recipe.

Run inside the training image with one GPU:
  docker run --rm --runtime=mthreads --network=host -e MTHREADS_VISIBLE_DEVICES=0 \
    -v <root>:/repro --workdir /repro --entrypoint bash <image> -c "python3 source/probe_fp8.py"
"""
import traceback

import torch

print("torch", torch.__version__, "musa", getattr(torch.version, "musa", None))


def check(label, fn):
    try:
        out = fn()
        print(f"{label:<52} OK   {out}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"{label:<52} FAIL {type(exc).__name__}: {str(exc)[:120]}")
        return False


print("has float8_e4m3fn:", hasattr(torch, "float8_e4m3fn"), "| float8_e5m2:", hasattr(torch, "float8_e5m2"))

dev = "musa"


def dtype_roundtrip():
    x = torch.randn(8, 8, device=dev, dtype=torch.bfloat16)
    y = x.to(torch.float8_e4m3fn)
    return f"cast ok, back {y.to(torch.bfloat16).dtype}"


def scaled_mm():
    a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sa = torch.ones(1, device=dev, dtype=torch.float32)
    sb = torch.ones(1, device=dev, dtype=torch.float32)
    out = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    torch.musa.synchronize()
    return tuple(out.shape)


def bf16_gemm_baseline():
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        c = a @ b
    torch.musa.synchronize()
    import time

    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / 20
    tflops = 2 * 4096**3 / dt / 1e12
    return f"{dt * 1000:.2f} ms  -> {tflops:.0f} TFLOP/s"


check("cast bf16 -> float8_e4m3fn -> bf16", dtype_roundtrip)
check("torch._scaled_mm fp8 (256x256)", scaled_mm)
check("bf16 4096^3 GEMM (mublas)", bf16_gemm_baseline)


def te_fp8():
    import transformer_engine.pytorch as te

    names = [n for n in dir(te) if "fp8" in n.lower()]
    has_autocast = hasattr(te, "fp8_autocast")
    lin = te.Linear(256, 256, params_dtype=torch.bfloat16).to(dev)
    x = torch.randn(64, 256, device=dev, dtype=torch.bfloat16)
    if has_autocast:
        from transformer_engine.common.recipe import DelayedScaling, Format

        recipe = DelayedScaling(fp8_format=Format.E4M3)
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            y = lin(x)
        torch.musa.synchronize()
        return f"fp8_autocast ok, out {tuple(y.shape)}, te fp8 syms {names[:4]}"
    return f"no fp8_autocast; syms {names[:6]}"


check("TransformerEngine fp8 autocast + Linear", te_fp8)


def te_fp8_module():
    import transformer_engine.pytorch as te

    lin = te.Linear(256, 256, params_dtype=torch.bfloat16)
    if hasattr(lin, "set_meta_tensor"):
        pass
    return "n/a"


print("\n--- megatron fp8 args ---")
import subprocess

out = subprocess.run(
    ["grep", "-rn", "--fp8", "/home/Megatron-LM/megatron/training/arguments.py"],
    capture_output=True, text=True,
)
for line in out.stdout.splitlines()[:12]:
    print(line[:150])
