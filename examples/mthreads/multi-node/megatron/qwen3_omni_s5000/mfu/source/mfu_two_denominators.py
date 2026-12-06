"""Recompute the headline MFU on the measured bf16 ceiling next to the datasheet one.

probe_peak_gemm / probe_peak_gemm2 (S5000, mublas bf16): square 16384^3 reaches ~410 TFLOP/s in
every layout (NN/TN/NT) and with fp32 accumulation, sustained 3 s without throttling (clocks
steady at 2026 MHz). The datasheet number used so far is 460. Every MFU figure in the campaign
divides by 460, so all of them are understated by 460/410 = 12%.

MFU = 3 * fwd_flops_per_seq * samples_per_step / (step_s * cards * peak).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deps_src"))
os.environ.setdefault("S5000_SUPERVISED_TOKENS", "907")
import flops_mbu as f  # noqa: E402

fwd = f.forward_flops(1, 8192, 56009, 7282, f.OmniShape())      # forward per 8192-token sequence
DATASHEET = 460.0
MEASURED = 410.0

rows = [
    ("2-node best (r61, 12/03 night)", 82.11, 512, 16),
    ("2-node good window (r209)", 81.4, 512, 16),
    ("2-node typical (r212)", 83.3, 512, 16),
    ("1-node best (aceparamgrad2)", 3.46, 8, 8),
    ("1-node earlier candidate", 3.63, 8, 8),
]
print(f"forward per sequence: {fwd / 1e12:.2f} TFLOP")
print(f"{'':34s} {'step':>7s}  {'MFU@460':>8s}  {'MFU@410':>8s}")
for name, step, n, cards in rows:
    total = 3 * fwd * n
    a = total / (step * cards * DATASHEET * 1e12) * 100
    b = total / (step * cards * MEASURED * 1e12) * 100
    print(f"{name:34s} {step:6.2f}s  {a:7.2f}%  {b:7.2f}%")

print()
print("step time a target needs, on each denominator:")
for tgt in (22.0, 25.0, 26.0, 30.0):
    t2 = 3 * fwd * 512 / (tgt / 100 * 16 * MEASURED * 1e12)
    t1 = 3 * fwd * 8 / (tgt / 100 * 8 * MEASURED * 1e12)
    print(f"  {tgt:4.0f}% @410: 2-node {t2:5.1f} s   1-node {t1:4.2f} s")

print()
print("what the 30% / 22% targets mean on the measured ceiling:")
best2, best1 = 81.4, 3.46
for label, best, tgt, n, cards in (("2-node", best2, 30.0, 512, 16), ("1-node", best1, 22.0, 8, 8)):
    need = 3 * fwd * n / (tgt / 100 * cards * MEASURED * 1e12)
    print(f"  {label}: now {best:.2f} s -> target {need:.2f} s = {-100 * (1 - need / best):.0f}%")
