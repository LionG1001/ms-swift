"""Build a 16384-token variant of the 8192 fixture (same synthetic speech played twice).

Why: the model is DRAM-bound (96.6% at baseline) and the expert weights dominate that traffic;
they are read once per expert call however many tokens are in it. Megatron forces
micro_batch_size=1 on the fixed-length path, so the supported way to put more tokens in front of
each expert call is a longer sequence. This doubles the window: the 75.5 s source twice (~2 x 7282
audio tokens) and a longer supervised answer, keeping the supervised fraction (~11%).

Uses the same swift template path as prepare_qwen_data.py (template.encode gives labels and the
audio token count). Audio is written with swift's helper so the wav matches the 8192 fixture's
format; the path is the container mount (/repro) because it is embedded in every row.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True, help="original speech source wav")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=32768, help="template max_length (>= seq-len)")
    args = ap.parse_args()

    import wave

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # Same audio pipeline as prepare_qwen_data.py: mono PCM16 at 16 kHz, cut to an exact number of
    # mel frames (56009 frames = 7282 audio tokens in the 8192 fixture); here twice as many.
    mel_frames = 56009 * args.repeats
    with wave.open(str(args.source), "rb") as reader:
        fmt = reader.getparams()
        sound = reader.readframes(reader.getnframes())
    if (fmt.nchannels, fmt.sampwidth, fmt.framerate) != (1, 2, 16000):
        raise ValueError("Expected mono PCM 16-bit at 16000 Hz")
    total_bytes = mel_frames * 160 * fmt.sampwidth
    repetitions = (total_bytes + len(sound) - 1) // len(sound)
    wav_out = out / f"speech_{args.seq_len // 2}.wav"
    with wave.open(str(wav_out), "wb") as writer:
        writer.setparams(fmt)
        writer.writeframes((sound * repetitions)[:total_bytes])

    from swift.model import get_processor
    from swift.template import get_template
    from transformers import AutoConfig

    processor = get_processor(str(args.model))
    config = AutoConfig.from_pretrained(str(args.model), trust_remote_code=True)
    thinker = config.thinker_config
    audio_id = getattr(thinker, "audio_token_id", None) or thinker.audio_token_index
    template = get_template(processor, template_type="qwen3_omni", max_length=args.max_length,
                            template_backend="jinja")
    template.set_mode("train")
    summary = "结论如下。语音介绍了训练性能复现的方法，包括确认环境和数据，记录耗时和显存，以及同条件验证性能优化。"
    tokens = processor.tokenizer.encode(
        summary + "。复测需记录配置、数据和吞吐，采样定位训练耗时。" * 400,
        add_special_tokens=False,
    )
    record = {
        "messages": [
            {"role": "user", "content": "<audio>请根据这段语音说明如何复现训练性能。"},
            {"role": "assistant", "content": ""},
        ],
        "audios": [f"/repro/fixtures/qwen16k/{wav_out.name}"],
    }
    answer_length = 1800
    seen = set()
    for _ in range(40):
        if answer_length in seen:
            answer_length += 1
            continue
        seen.add(answer_length)
        record["messages"][1]["content"] = processor.tokenizer.decode(
            tokens[:answer_length], skip_special_tokens=True)
        encoded = template.encode(record)
        seq_len = len(encoded["input_ids"])
        print(f"candidate answer_tokens={answer_length} seq_len={seq_len}", flush=True)
        if seq_len == args.seq_len:
            break
        answer_length += args.seq_len - seq_len
    else:
        raise RuntimeError(f"Cannot obtain exactly {args.seq_len} tokens with the Swift template")

    actual_audio = sum(token == audio_id for token in encoded["input_ids"])
    supervised = sum(label != -100 for label in encoded["labels"])
    audio_frames = int(encoded["feature_attention_mask"].sum().item())
    manifest = {
        "seq_len": seq_len,
        "audio_tokens": actual_audio,
        "audio_frames": audio_frames,
        "supervised_tokens": supervised,
        "rows": args.rows,
        "fixture": "synthetic speech repeated twice with lengthened text supervision",
        "audio_file": wav_out.name,
    }
    with (out / "train.jsonl").open("w", encoding="utf-8") as fh:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        for _ in range(args.rows):
            fh.write(line)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
