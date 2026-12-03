"""Generate the throughput-fixture audio: a deterministic synthetic 16 kHz mono WAV.

560 s long -> ~56k mel frames -> ~7.3k audio tokens with the Qwen3-Omni audio tower,
matching the 8192-token packing used by this example (so no dataset is needed to
reproduce the step time / MFU numbers).

usage: python3 make_synthetic_wav.py OUT.wav [SECONDS]
"""
import math
import struct
import sys
import wave

RATE = 16000


def generate(out: str, seconds: float = 560.0) -> None:
    n = int(RATE * seconds)
    x = 12345                       # deterministic LCG: same file on every node
    phase = 0.0
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        buf = bytearray()
        for i in range(n):
            x = (1103515245 * x + 12345) & 0x7FFFFFFF
            jitter = (x / 0x7FFFFFFF - 0.5) * 2.0
            f0 = 110.0 + 40.0 * jitter                        # pitch drift 70..150 Hz
            phase += 2.0 * math.pi * f0 / RATE
            env = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.7 * i / RATE)   # syllable-rate envelope
            sample = env * (0.6 * math.sin(phase) + 0.3 * math.sin(2.0 * phase) + 0.1 * jitter)
            buf += struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 12000))
            if len(buf) >= 1 << 20:                           # flush 1 MiB at a time
                w.writeframes(bytes(buf))
                buf.clear()
        if buf:
            w.writeframes(bytes(buf))


if __name__ == "__main__":
    out = sys.argv[1]
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 560.0
    generate(out, secs)
    print(f"{out}: {secs:.1f}s @ {RATE} Hz mono 16-bit")
