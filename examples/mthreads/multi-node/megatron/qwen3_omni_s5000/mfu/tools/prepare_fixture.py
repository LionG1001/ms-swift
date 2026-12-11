"""Create the fixed-size Omni audio SFT throughput fixture inside the training image."""

import argparse
import json
import math
import struct
import tempfile
import wave
from pathlib import Path
from transformers import AutoConfig

from swift.model import get_processor
from swift.template import get_template

RATE = 16_000
ROWS = 192
FRAMES = 56_009
SEQ_LEN = 8192
AUDIO_FILE = 'speech_7282.wav'


def synthetic_audio(path):
    """Generate a deterministic source signal with time-varying pitch."""
    random_state = 12345
    phase = 0.0
    samples = bytearray()
    with wave.open(str(path), 'wb') as output:
        output.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        for i in range(RATE * 10):
            random_state = (1103515245 * random_state + 12345) & 0x7FFFFFFF
            jitter = (random_state / 0x7FFFFFFF - 0.5) * 2.0
            phase += 2.0 * math.pi * (110.0 + 40.0 * jitter) / RATE
            envelope = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.7 * i / RATE)
            value = envelope * (0.6 * math.sin(phase) + 0.3 * math.sin(2.0 * phase) + 0.1 * jitter)
            samples.extend(struct.pack('<h', int(max(-1.0, min(1.0, value)) * 12000)))
        output.writeframes(samples)


def fixture_audio(source, target):
    with wave.open(str(source), 'rb') as reader:
        params = reader.getparams()
        if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, RATE) or not params.nframes:
            raise ValueError('Expected a nonempty 16 kHz mono PCM16 WAV')
        length = FRAMES * 160 * params.sampwidth
        pcm = reader.readframes(length // params.sampwidth)
        if not pcm:
            raise ValueError('The WAV contains no audio samples')
    with wave.open(str(target), 'wb') as writer:
        writer.setparams(params)
        writer.writeframes((pcm * ((length + len(pcm) - 1) // len(pcm)))[:length])


def prepare(model, output, wav):
    processor = get_processor(str(model))
    thinker = AutoConfig.from_pretrained(model, trust_remote_code=True).thinker_config
    audio_id = getattr(thinker, 'audio_token_id', None) or thinker.audio_token_index
    template = get_template(processor, template_type='qwen3_omni', max_length=16_384, template_backend='jinja')
    template.set_mode('train')

    tokenizer = processor.tokenizer
    summary = '结论如下。语音介绍了训练性能复现的方法，包括确认环境和数据，记录耗时和显存，以及同条件验证性能优化。'
    tokens = tokenizer.encode(summary + '。复测需记录配置、数据和吞吐，采样定位训练耗时。' * 150, add_special_tokens=False)
    record = {
        'messages': [
            {
                'role': 'user',
                'content': '<audio>请根据这段语音说明如何复现训练性能。'
            },
            {
                'role': 'assistant',
                'content': ''
            },
        ],
        'audios': [str(wav)],
    }
    candidate_length = 860
    tried = set()
    for _ in range(10):
        while candidate_length in tried:
            candidate_length += 1
        tried.add(candidate_length)
        record['messages'][1]['content'] = tokenizer.decode(tokens[:candidate_length], skip_special_tokens=True)
        encoded = template.encode(record)
        seq_len = len(encoded['input_ids'])
        if seq_len == SEQ_LEN:
            break
        candidate_length += SEQ_LEN - seq_len
    else:
        raise RuntimeError('The model tokenizer and template could not produce an 8192-token fixture')

    manifest = {
        'seq_len': seq_len,
        'audio_tokens': sum(int(token == audio_id) for token in encoded['input_ids']),
        'audio_frames': int(encoded['feature_attention_mask'].sum().item()),
        'supervised_tokens': sum(int(label != -100) for label in encoded['labels']),
        'rows': ROWS,
        'fixture': 'synthetic repeated speech with generated text supervision',
        'audio_file': AUDIO_FILE,
    }
    actual = (manifest['audio_tokens'], manifest['audio_frames'], manifest['supervised_tokens'])
    if actual != (7282, FRAMES, 907):
        raise ValueError(f'Audio tokens, frames and supervised tokens differ from the benchmark: {actual}')
    # Training bind-mounts the resulting directory here regardless of its host path.
    record['audios'] = [f'/repro/fixtures/qwen/{AUDIO_FILE}']
    line = json.dumps(record, ensure_ascii=False) + '\n'
    (output / 'train.jsonl').write_text(line * ROWS, encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()

    wav = args.output / AUDIO_FILE
    with tempfile.TemporaryDirectory() as scratch:
        source = args.source
        if source is None:
            source = Path(scratch) / 'source.wav'
            synthetic_audio(source)
        fixture_audio(source, wav)
    prepare(args.model, args.output, wav)


if __name__ == '__main__':
    main()
