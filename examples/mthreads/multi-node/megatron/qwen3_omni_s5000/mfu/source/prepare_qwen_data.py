"""Build a Qwen-Omni SFT fixture with the Swift template used for training."""

import argparse
import json
from pathlib import Path
import wave

from transformers import AutoConfig
from swift.model import get_processor
from swift.template import get_template


def write_audio(source, target, mel_frames=56009):
    with wave.open(str(source), "rb") as reader:
        fmt = reader.getparams()
        sound = reader.readframes(reader.getnframes())
    if (fmt.nchannels, fmt.sampwidth, fmt.framerate) != (1, 2, 16000):
        raise ValueError("Expected mono PCM 16-bit at 16000 Hz")
    total_bytes = mel_frames * 160 * fmt.sampwidth
    repetitions = (total_bytes + len(sound) - 1) // len(sound)
    with wave.open(str(target), "wb") as writer:
        writer.setparams(fmt)
        writer.writeframes((sound * repetitions)[:total_bytes])


def prepare(model, source, output, rows):
    output.mkdir(parents=True, exist_ok=True)
    wav = output / "speech_7282.wav"
    write_audio(source, wav)
    processor = get_processor(str(model))
    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    thinker = config.thinker_config
    audio_id = getattr(thinker, "audio_token_id", None) or thinker.audio_token_index
    template = get_template(
        processor, template_type="qwen3_omni", max_length=16384, template_backend="jinja"
    )
    template.set_mode("train")
    summary = "结论如下。语音介绍了训练性能复现的方法，包括确认环境和数据，记录耗时和显存，以及同条件验证性能优化。"
    tokens = processor.tokenizer.encode(
        summary + "。复测需记录配置、数据和吞吐，采样定位训练耗时。" * 150,
        add_special_tokens=False,
    )
    record = {
        "messages": [
            {"role": "user", "content": "<audio>请根据这段语音说明如何复现训练性能。"},
            {"role": "assistant", "content": ""},
        ],
        "audios": [str(wav)],
    }
    answer_length = 860
    tried = set()
    for _ in range(10):
        if answer_length in tried:
            answer_length += 1
            continue
        tried.add(answer_length)
        record["messages"][1]["content"] = processor.tokenizer.decode(
            tokens[:answer_length], skip_special_tokens=True
        )
        encoded = template.encode(record)
        seq_len = len(encoded["input_ids"])
        print(f"candidate answer_tokens={answer_length} seq_len={seq_len}", flush=True)
        if seq_len == 8192:
            break
        answer_length += 8192 - seq_len
    else:
        raise RuntimeError("Cannot obtain exactly 8192 tokens with the Swift template")
    actual_audio = sum(token == audio_id for token in encoded["input_ids"])
    supervised = sum(label != -100 for label in encoded["labels"])
    audio_frames = int(encoded["feature_attention_mask"].sum().item())
    if abs(actual_audio - 7282) > 3 or supervised <= 0:
        raise RuntimeError(f"Unexpected audio/supervised token counts {actual_audio}/{supervised}")
    with (output / "train.jsonl").open("w", encoding="utf-8") as handle:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        for _ in range(rows):
            handle.write(line)
    manifest = {
        "seq_len": seq_len,
        "audio_tokens": actual_audio,
        "audio_frames": audio_frames,
        "supervised_tokens": supervised,
        "rows": rows,
        "fixture": "synthetic repeated speech with generated text supervision",
        "audio_file": wav.name,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=192)
    args = parser.parse_args()
    prepare(args.model, args.source, args.output, args.rows)
