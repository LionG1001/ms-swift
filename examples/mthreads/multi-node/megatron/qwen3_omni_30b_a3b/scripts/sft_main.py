#!/usr/bin/env python3
"""Register the S5000 callback and run Megatron full-parameter SFT."""
import atexit
import faulthandler
import os
import signal
import sys
from functools import wraps
from qwen_runtime import VERIFY_WARMUP


def _configure_runtime():
    faulthandler.register(signal.SIGUSR1, all_threads=True)

    pointwise_autotune_stage = os.environ.get('QWEN_NO_POINTWISE_AUTOTUNE_STAGE')
    if pointwise_autotune_stage and pointwise_autotune_stage == os.environ.get('NODE_RANK'):
        from torch._inductor import config as inductor_config

        if inductor_config.max_autotune or inductor_config.max_autotune_pointwise:
            raise RuntimeError('Pointwise autotune stage override requires the default max autotune settings')
        # MUSA clears a 256 MB workspace when benchmarking each candidate.
        inductor_config.triton.autotune_pointwise = False
        print(
            f"QWEN_NO_POINTWISE_AUTOTUNE stage={pointwise_autotune_stage} rank={os.environ.get('RANK', '?')} active",
            flush=True)

    import s5000_megatron_callback  # noqa: F401

    from swift.megatron.callbacks.default_flow import DefaultFlowCallback

    original_step_end = DefaultFlowCallback.on_step_end

    @wraps(original_step_end)
    def on_step_end(self):
        original_step_end(self)
        # Benchmarks measure training without checkpoint writes or evaluation.
        if os.environ.get('S5000_SKIP_SAVE', '1') == '1':
            self.state.should_save = False
            self.state.should_eval = False

    DefaultFlowCallback.on_step_end = on_step_end


class _BoundedLine:
    """Drop the tail of a line longer than `limit` characters.

    The first step prints every audio token on one line. A web terminal stops
    reading that line, the pipe fills, and rank 0 blocks before the step runs.
    """

    def __init__(self, stream, limit=4096):
        self.stream = stream
        self.limit = limit
        self.buf = []
        self.size = 0
        self.dropping = False

    def write(self, data):
        if isinstance(data, (bytes, bytearray)):
            data = data.decode('utf-8', 'replace')
        out = []
        for ch in data:
            if ch in '\n\r':
                if self.dropping:
                    out.append(f" ... <line truncated>{ch}")
                else:
                    out.append(''.join(self.buf) + ch)
                self.buf = []
                self.size = 0
                self.dropping = False
            elif self.dropping:
                continue
            else:
                self.buf.append(ch)
                self.size += 1
                if self.size >= self.limit:
                    out.append(''.join(self.buf))
                    self.buf = []
                    self.size = 0
                    self.dropping = True
        if out:
            self.stream.write(''.join(out))
            self.stream.flush()
        return len(data)

    def flush(self):
        self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    def isatty(self):
        return False


def _cap_stdio():
    sys.stdout = _BoundedLine(sys.stdout)
    sys.stderr = _BoundedLine(sys.stderr)


class _ContinuousBatchSampler:

    def __init__(self, sampler):
        self.sampler = sampler

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        while True:
            batches = iter(self.sampler)
            try:
                next_batch = next(batches)
            except StopIteration as exc:
                raise RuntimeError('The training sampler has no complete microbatch') from exc
            yield next_batch
            yield from batches


def _enable_continuous_batch_prefetch():
    if os.environ.get('QWEN_CONTINUOUS_BATCH_PREFETCH') != '1':
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer
    from swift.megatron.trainers.batch_sampler import MegatronPretrainingRandomSampler

    original = BaseMegatronTrainer._create_dataloader

    @wraps(original)
    def create_dataloader(self, dataset, batch_sampler):
        args = self.args
        if (isinstance(batch_sampler, MegatronPretrainingRandomSampler) and args.train_iters
                and not args.num_train_epochs and args.rlhf_type is None and args.dataloader_num_workers > 0
                and args.dataloader_persistent_workers):
            # Keep the original sampler's sample order, epoch seed, and resume offset.
            batch_sampler = _ContinuousBatchSampler(batch_sampler)
            print(f"QWEN_CONTINUOUS_BATCH_PREFETCH rank={os.environ.get('RANK', '?')} active", flush=True)
        return original(self, dataset, batch_sampler)

    BaseMegatronTrainer._create_dataloader = create_dataloader


def _enable_profiler():
    import s5000_profiler_callback  # noqa: F401

    if os.environ.get('S5000_PROFILE', '0') != '1':
        return
    if 's5000_profiler' in sys.argv:
        return
    if '--callbacks' in sys.argv:
        sys.argv.insert(sys.argv.index('--callbacks') + 1, 's5000_profiler')
    else:
        sys.argv.extend(['--callbacks', 's5000_profiler'])


def main():
    _configure_runtime()
    import patch_megatron_logits
    from qwen_cpu_pin import install as install_cpu_pin
    from qwen_layernorm_checkpoint import install as install_layernorm_checkpoint
    from qwen_no_core_attn_recompute import install as install_no_core_attn_recompute
    from qwen_permute_reuse import install as install_permute_reuse
    from qwen_skip_rank1 import install as install_skip_rank1
    from qwen_windowed_moe import install as install_windowed_moe

    from swift.megatron.pipelines.train.sft import megatron_sft_main

    patch_megatron_logits.install()
    if os.environ.get('QWEN_EXPERT_PLACEMENT') == '1':
        from qwen_adaptive_ep import install as install_adaptive_ep
        from qwen_expert_placement import install as install_expert_placement

        install_expert_placement()

        # MATE wraps these hooks next, restoring physical gradient order first.
        install_adaptive_ep()
    if os.environ.get('QWEN_PERMUTE_PREFIX') == '1':
        from qwen_te_permutation_prefix import enable_te_permutation_prefix

        prefix_counts = enable_te_permutation_prefix(verify_first_call=VERIFY_WARMUP)
        if prefix_counts['unavailable']:
            raise RuntimeError('The MUSA Transformer Engine row-map ABI is unavailable')
        atexit.register(
            lambda: print(f"QWEN_PERMUTE_PREFIX rank={os.environ['RANK']} counts={dict(prefix_counts)}", flush=True))
    mate_wgrad = os.environ.get('QWEN_MATE_WGRAD') == '1'
    mate_dgrad = os.environ.get('QWEN_MATE_DGRAD') == '1'
    splits = None
    if (mate_wgrad or mate_dgrad) and os.environ.get('QWEN_LOCAL_ROUTE_PACKETS') == '1':
        from qwen_mate_splits import ExpertSplits

        splits = ExpertSplits()
        atexit.register(
            lambda: print(f"QWEN_MATE_REUSE_SPLITS rank={os.environ['RANK']} counts={dict(splits.counts)}", flush=True))
    install_permute_reuse(fused=True, split_cache=splits)
    if mate_wgrad or mate_dgrad:
        from qwen_mate_wgrad import install as install_mate_gradients

        install_mate_gradients(wgrad=mate_wgrad, dgrad=mate_dgrad, split_cache=splits)
    install_cpu_pin()
    if os.environ.get('QWEN_FROZEN_VISION_PLACEHOLDER') == '1':
        from qwen_frozen_vision_placeholder import install as install_placeholder

        install_placeholder()
    install_windowed_moe()
    install_no_core_attn_recompute()
    install_skip_rank1()
    _enable_continuous_batch_prefetch()
    if os.environ.get('QWEN_ATTENTION_BHSD') == '1':
        from qwen_flash_direct_output import _validate_layout

        _validate_layout(os.environ)
    if os.environ.get('QWEN_MROPE') == '1':
        from qwen_mrope import install as install_qwen_mrope

        install_qwen_mrope()
    from qwen_flat_qk import install as install_flat_qk

    # The adapter checks the training shape, dtype and RMSNorm contract per call.
    install_flat_qk()
    if os.environ.get('QWEN_WIDE_NORM') == '1':
        from qwen_wide_norm import install as install_wide_norm

        install_wide_norm()
    if os.environ.get('QWEN_FLASH_DIRECT_BWD') == '1':
        from qwen_flash_direct_bwd import install as install_qwen_flash_direct_bwd

        install_qwen_flash_direct_bwd()
    if os.environ.get('QWEN_FLASH_DIRECT_OUTPUT') == '1':
        from qwen_flash_direct_output import install as install_qwen_flash_direct_output

        install_qwen_flash_direct_output()
    if os.environ.get('QWEN_WEIGHTED_SWIGLU') == '1':
        from qwen_weighted_swiglu import install as install_qwen_weighted_swiglu

        install_qwen_weighted_swiglu()
        if os.environ.get('QWEN_FC2_REPLAY') == '1':
            import qwen_fc2_replay
            qwen_fc2_replay.install()
    install_layernorm_checkpoint()
    if os.environ.get('QWEN_LAST_COMPACT') == '1' and int(os.environ['RANK']) >= 8:
        from qwen_last_layer import install as install_last
        install_last()
    _enable_profiler()
    _cap_stdio()
    sys.argv[0] = 'megatron-sft'
    megatron_sft_main()


if __name__ == '__main__':
    main()
