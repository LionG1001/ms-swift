"""Check whether musa_titan (and the zero-bubble prerequisites) import in the training image."""
import sys

sys.path.insert(0, "/home/megatron-musa-titan")

try:
    import musa_titan

    print("musa_titan", getattr(musa_titan, "__version__", "?"))
except Exception as exc:  # noqa: BLE001
    print("musa_titan import FAILED:", type(exc).__name__, str(exc)[:200])
    raise SystemExit(1)

try:
    from musa_titan.megatron.zbb_light import patch_megatron  # noqa: F401

    print("zbb_light.patch_megatron importable")
except Exception as exc:  # noqa: BLE001
    print("zbb_light import FAILED:", type(exc).__name__, str(exc)[:200])

for mod in ("fused_weight_gradient_mlp_cuda",):
    try:
        m = __import__(mod)
        names = [n for n in dir(m) if "wgrad" in n]
        print(mod, "OK:", names)
    except Exception as exc:  # noqa: BLE001
        print(mod, "MISSING:", type(exc).__name__, str(exc)[:120])

# would patch_megatron() pass its asserts?
try:
    from musa_titan.megatron.zbb_light import patch_megatron

    print("calling patch_megatron() ...")
    patch_megatron()
    print("patch_megatron() OK")
except Exception as exc:  # noqa: BLE001
    print("patch_megatron() FAILED:", type(exc).__name__, str(exc)[:300])
