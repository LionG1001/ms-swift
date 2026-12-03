"""Time the audio path of one micro-batch: WAV decode + Qwen3-Omni audio feature extraction.

Runs inside the training image with one GPU. Answers whether the ~200 ms/micro-batch
CPU stall is librosa decoding, mel/feature extraction, or something else.

usage: python3 probe_audio_batch.py [n_samples]
"""
import time
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/repro")
WAV = ROOT / "fixtures_src/qwen_speech_source.wav"
MANIFEST = ROOT / "fixtures/qwen/manifest.json"


def t(label, fn, n=3):
    best = None
    for _ in range(n):
        s = time.perf_counter()
        out = fn()
        d = time.perf_counter() - s
        best = d if best is None else min(best, d)
    print(f"{label:<40} {best * 1000:9.1f} ms")
    return out, best


def main(n=8):
    import json
    import librosa

    print("wav:", WAV, WAV.stat().st_size // 1024, "KiB")
    man = json.loads(MANIFEST.read_text())
    print("manifest keys:", list(man)[:8])

    (wav, sr), _ = t("librosa.load(wav)", lambda: librosa.load(str(WAV), sr=16000))
    print("  samples:", wav.shape, "sr:", sr, f"= {wav.shape[-1] / sr:.1f} s")

    from transformers import AutoProcessor
    model_dir = ROOT / "models/Qwen3-Omni-30B-A3B-Instruct"
    proc = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    fe = getattr(proc, "feature_extractor", None)
    print("feature_extractor:", type(fe).__name__ if fe else None)

    if fe is not None:
        out, _ = t("feature_extractor(wav)", lambda: fe(wav, sampling_rate=sr, return_attention_mask=True, return_tensors="pt"))
        print("  keys:", list(out), {k: tuple(v.shape) for k, v in out.items() if hasattr(v, 'shape')})

    # what a collate of n samples costs if each sample re-decodes
    def decode_n():
        return [librosa.load(str(WAV), sr=16000)[0] for _ in range(n)]

    t(f"decode x{n} (collate cost if uncached)", decode_n, n=1)

    # and the feature extraction for n samples
    if fe is not None:
        def feat_n():
            return [fe(wav, sampling_rate=sr, return_attention_mask=True, return_tensors="pt") for _ in range(n)]

        t(f"feature_extractor x{n}", feat_n, n=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
