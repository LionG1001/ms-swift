"""Per-step S5000 metrics for the Megatron full-parameter run.

MFU uses the same per-sequence forward FLOPs as the ZeRO-3 test, multiplied
by how many 9216-token sequences this GPU actually runs in the step.
With TP=1 and PP=1 that is the micro-batch size.

MBU does not reuse the ZeRO-3 all-gather of all 128 experts. This run keeps
1/EP of the expert weights on the rank and moves tokens with all-to-all.
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import threading
import time
import torch
from flops_mbu import (DTYPE_BYTES, PEAK_BANDWIDTH_GBPS, PEAK_TFLOPS_DATASHEET, OmniShape, audio_activation_bytes,
                       audio_weight_bytes, compulsory_bytes, forward_flops, llm_activation_bytes, llm_weight_bytes,
                       mbu_pct, mfu_pct)
from pathlib import Path
from qwen_runtime import VERIFY_WARMUP
from typing import Any, Dict, List, Optional

from swift.megatron.callbacks.base import MegatronCallback
from swift.megatron.callbacks.mapping import megatron_callbacks_map
from swift.utils import get_logger

logger = get_logger()


def _expert_weight_bytes(shape: OmniShape) -> float:
    h = shape.hidden_size
    experts = shape.num_experts * (2 * shape.moe_intermediate_size * h + h * shape.moe_intermediate_size)
    return DTYPE_BYTES * experts * shape.num_hidden_layers


def ep_compulsory_bytes(
    batch: int,
    seq: int,
    audio_frames: int,
    audio_tokens: int,
    shape: OmniShape,
    ep: int,
    tp: int,
    pp: int,
    train_audio: bool,
) -> float:
    """Per-rank lower bound.

    Expert weights on a rank are the layers of its pipeline stage, split by EP.
    Attention weights are split by TP. Token dispatch is all-to-all inside the
    expert-parallel group. ``batch`` is the micro-batch on this rank before the
    TP/PP split; the caller multiplies by the number of micro-batches in the step.
    """
    base = compulsory_bytes(batch, seq, audio_frames, audio_tokens, shape, train_audio=train_audio)
    expert = _expert_weight_bytes(shape)
    # ZeRO-3 formula counted every expert on every rank. Keep this stage's shard.
    local_expert_frac = 1.0 / (ep * pp)
    adjusted = base - 2.0 * expert * (1.0 - local_expert_frac)
    # Non-expert GEMM activations in ``base`` are the full sequence. TP sequence
    # parallel holds 1/TP of them. Audio stays on the first pipeline stage.
    if tp > 1:
        non_expert_acts = base - 2.0 * expert - (
            2.0 * audio_weight_bytes(shape) +
            (2.0 if train_audio else 1.0) * audio_activation_bytes(audio_frames, audio_tokens, shape))
        # non_expert_acts still includes non-expert weights. Only shrink the
        # activation-shaped remainder is not separable here, so shrink the
        # sequence-parallel portion by leaving weights and dividing the rest.
        non_expert_weights = 2.0 * (llm_weight_bytes(shape) - expert)
        acts = max(non_expert_acts - non_expert_weights, 0.0)
        adjusted -= acts * (1.0 - 1.0 / tp)
    hidden = float(shape.hidden_size)
    topk = float(shape.num_experts_per_tok)
    remote = 1.0 - 1.0 / ep
    layers_here = shape.num_hidden_layers / pp
    alltoall = 4.0 * batch * seq * topk * hidden * DTYPE_BYTES * remote * layers_here
    return adjusted + alltoall


class GpuSampler(threading.Thread):

    def __init__(self, interval_s: float = 0.5, n_gpu: int = 8):
        super().__init__(daemon=True)
        self.samples: List[Dict[str, Any]] = []
        self._halt = threading.Event()
        self.interval_s = interval_s
        physical = os.environ.get('MTHREADS_VISIBLE_DEVICES', '').split(',')
        self.gpu_ids = [int(device) for device in physical] if all(device.isdecimal()
                                                                   for device in physical) else range(n_gpu)

    def run(self):
        while not self._halt.is_set():
            stamp = time.time()
            compute, overall = [], []
            for index in self.gpu_ids:
                path = f"/proc/driver/musa/gpu{index:02d}/status"
                try:
                    text = Path(path).read_text()
                except OSError:
                    continue
                mc = re.search(r'COMPUTE Utilisation:\s+(\d+)%', text)
                mo = re.search(r'GPU Overall Utilisation:\s+(\d+)%', text)
                if mc:
                    compute.append(int(mc.group(1)))
                if mo:
                    overall.append(int(mo.group(1)))
            memory_util, memory_used = [], []
            try:
                raw = subprocess.check_output(
                    ['mthreads-gmi', '-q', '-d', 'UTILIZATION,MEMORY', '--json'],
                    text=True,
                    timeout=5,
                )
                payload = json.loads(raw)
                for gpu in payload.get('GPU', []):
                    util = gpu.get('Utilization', {})
                    memory_util.append(int(str(util.get('Memory', '0')).strip('%')))
                    used = gpu.get('FB Memory Usage', {}).get('Used', '0MiB')
                    memory_used.append(float(str(used).replace('MiB', '')))
            except (subprocess.SubprocessError, json.JSONDecodeError, ValueError, FileNotFoundError):
                pass
            self.samples.append({
                't': stamp,
                'sm_active': (sum(compute) / len(compute)) if compute else None,
                'gpu_overall': (sum(overall) / len(overall)) if overall else None,
                'dram_active': (sum(memory_util) / len(memory_util)) if memory_util else None,
                'mem_used_mib_max': max(memory_used) if memory_used else None,
            })
            self._halt.wait(self.interval_s)

    def stop(self):
        self._halt.set()
        self.join(timeout=3)


def _sync():
    if hasattr(torch, 'musa') and torch.musa.is_available():
        torch.musa.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_gib() -> Optional[float]:
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return torch.musa.max_memory_allocated() / (1024**3)
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return None


def _reset_peak():
    if hasattr(torch, 'musa') and torch.musa.is_available():
        torch.musa.reset_peak_memory_stats()
    elif torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class S5000MegatronCallback(MegatronCallback):

    def __init__(self, trainer):
        super().__init__(trainer)
        self.peak_tflops = float(os.environ.get('DEVICE_TFLOPS', '500'))
        self.peak_bw = float(os.environ.get('DEVICE_BANDWIDTH_GBPS', PEAK_BANDWIDTH_GBPS))
        self.out_dir = Path(os.environ.get('S5000_METRICS_DIR', self.args.output_dir))
        self.seq_len = int(os.environ.get('S5000_SEQ_LEN', '9216'))
        self.audio_frames = int(os.environ.get('S5000_AUDIO_FRAMES', '63013'))
        self.audio_tokens = int(os.environ.get('S5000_AUDIO_TOKENS', '8192'))
        self.train_audio = os.environ.get('S5000_TRAIN_AUDIO', '1') not in {'0', 'false', 'False'}
        self.ep = int(os.environ.get('S5000_EP', '4'))
        self.tp = int(os.environ.get('S5000_TP', '4'))
        self.pp = int(os.environ.get('S5000_PP', '2'))
        self.global_batch = self.args.global_batch_size
        self.world_size = int(os.environ.get('WORLD_SIZE', '1'))
        self.seq_per_gpu = self.global_batch / self.world_size
        self.recompute = os.environ.get('S5000_RECOMPUTE', 'full')
        self.momentum = os.environ.get('S5000_MOMENTUM', 'bf16')
        self.nnodes = int(os.environ.get('S5000_NNODES', '1'))
        self.batch = int(getattr(self.args, 'micro_batch_size', 1) or 1)
        self.shape = OmniShape()
        self.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        # torchrun sets LOCAL_RANK on every node, so node 1 would also look like rank 0.
        self.is_main = int(os.environ.get('RANK', '0')) == 0
        self.records: List[Dict[str, Any]] = []
        self.rank_records: List[Dict[str, Any]] = []
        self.rank = int(os.environ.get('RANK', '0'))
        self._sampler: Optional[GpuSampler] = None
        self._t0 = None
        self._wall0 = None
        self._gc_mode = os.environ.get('QWEN_GC_MODE', 'default')
        self._gc_timing = None
        if self.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                '[s5000_metrics] megatron peak=%s TFLOP/s bw=%s GB/s seq=%s audio_tokens=%s '
                'frames=%s ep=%s tp=%s pp=%s seq_per_gpu=%s train_audio=%s',
                self.peak_tflops,
                self.peak_bw,
                self.seq_len,
                self.audio_tokens,
                self.audio_frames,
                self.ep,
                self.tp,
                self.pp,
                self.seq_per_gpu,
                self.train_audio,
            )

    def on_train_begin(self):
        # Make room for conv1 output, its reference and the following activation
        # before the first receive can be pending on another pipeline stage.
        if VERIFY_WARMUP and os.environ.get('QWEN_FIRST_CONV_NHWC') == '1' and self.rank < 8:
            tmp = torch.empty(2048 * 1024**2, device='musa', dtype=torch.uint8)  # noqa: F841
            del tmp
            print(f"QWEN_CONV_RESERVE rank={self.rank} bytes={2048 * 1024**2}", flush=True)
        self._fanout = None
        if os.environ.get('QWEN_EP_FANOUT') == '1':
            from qwen_ep_fanout import Fanout

            self._fanout = Fanout()
        if os.environ.get('QWEN_OPTIMIZER_STATE_PAGING') == '1':
            from qwen_optimizer_state_paging import install as install_state_paging

            install_state_paging(self.trainer, self.rank)
        self._finish_edp = None
        if os.environ.get('QWEN_EDP2_RELAY') == '1':
            if os.environ.get('QWEN_ONE_GATHER') != '1' or self._fanout is None:
                raise RuntimeError('Expected verified PP2/EP4 optimizer path')
            from qwen_edp_bind import install
            self._finish_edp = install(self.trainer.optimizer, self.rank)
        if self._gc_mode != 'default':
            from qwen_gc_timing import GcTiming
            from transformer_engine.pytorch.module.grouped_linear import _GroupedLinear

            self._gc_timing = GcTiming(_GroupedLinear, freeze_heap=self._gc_mode == 'freeze')

    def on_step_begin(self):
        if self._sampler is not None:
            self._sampler.stop()
        n_gpu = int(os.environ.get('S5000_N_GPU', '8'))
        if self.local_rank == 0:
            self._sampler = GpuSampler(n_gpu=n_gpu)
            self._sampler.start()
        _reset_peak()
        _sync()
        self._allocator_before_step = torch.musa.memory_stats()
        if self.is_main and hasattr(torch, 'musa') and torch.musa.is_available():
            alloc = torch.musa.memory_allocated() / (1024**3)
            logger.info('[s5000_metrics] step begin allocated %.2f GiB', alloc)
        self._wall0 = time.perf_counter()
        self._t0 = time.time()
        if self._gc_timing is not None:
            self._gc_timing.begin_step()
            if self._gc_mode == 'step':
                if gc.isenabled():
                    raise RuntimeError('QWEN_GC_MODE=step requires Swift manual GC')
                gc.collect()

    def on_step_end(self):
        _sync()
        if self._fanout is not None:
            self._fanout.check_completion()
            if self._fanout.small is not None:
                self._fanout.small.check_completion()
        wall1 = time.perf_counter()
        t1 = time.time()
        gc_timing = self._gc_timing.end_step() if self._gc_timing is not None else None
        allocator = torch.musa.memory_stats()
        allocator_counters = {
            key:
            allocator[key]
            - self._allocator_before_step[key] if key in allocator and key in self._allocator_before_step else None
            for key in ('num_alloc_retries', 'num_ooms')
        }
        samples: List[Dict[str, Any]] = []
        if self._sampler is not None:
            self._sampler.stop()
            samples = [
                item for item in self._sampler.samples if item['t'] >= (self._t0 or 0) - 0.05 and item['t'] <= t1 + 0.2
            ] or list(self._sampler.samples)
            self._sampler = None
        step_s = max(wall1 - (self._wall0 or wall1), 1e-6)
        # forward_flops(batch) only scales the language-model term. Scale the
        # whole per-sequence cost, including the audio tower, by sequences/GPU.
        one = forward_flops(1, self.seq_len, self.audio_frames, self.audio_tokens, self.shape)
        fwd = one * self.seq_per_gpu
        micros = max(int(round(self.seq_per_gpu * self.tp * self.pp / max(self.batch, 1))), 1)
        audio_acts = audio_activation_bytes(self.audio_frames, self.audio_tokens, self.shape)
        audio_extra = (self.batch - 1) * (2.0 if self.train_audio else 1.0) * audio_acts
        traffic = ep_compulsory_bytes(
            self.batch,
            self.seq_len,
            self.audio_frames,
            self.audio_tokens,
            self.shape,
            self.ep,
            self.tp,
            self.pp,
            self.train_audio,
        ) + audio_extra
        traffic *= micros
        sm_compute = _avg(samples, 'sm_active')
        sm_overall = _avg(samples, 'gpu_overall')
        sm_report = sm_overall if (sm_overall is not None and sm_overall > 0) else sm_compute
        record = {
            'step': int(self.state.iteration),
            'step_time_s': step_s,
            'sm_active_pct': sm_report,
            'sm_compute_pct': sm_compute,
            'gpu_overall_pct': sm_overall,
            'dram_active_pct': _avg(samples, 'dram_active'),
            'mbu_pct': mbu_pct(traffic, step_s, self.peak_bw),
            'mfu_pct': mfu_pct(fwd, step_s, self.peak_tflops),
            'peak_alloc_gib': _peak_gib(),
            'peak_reserved_gib': torch.musa.max_memory_reserved() / (1024**3),
            'gmi_used_mib_max': max((item['mem_used_mib_max'] or 0 for item in samples), default=None),
            'musa_alloc_retries': allocator_counters['num_alloc_retries'],
            'musa_ooms': allocator_counters['num_ooms'],
            'forward_flops': fwd,
            'model_flops': 3.0 * fwd,
            'traffic_bytes': traffic,
            'seq_len': self.seq_len,
            'audio_tokens': self.audio_tokens,
            'audio_frames': self.audio_frames,
            'batch': self.batch,
            'ep': self.ep,
            'samples': len(samples),
            'llm_weight_gib': llm_weight_bytes(self.shape) / (1024**3),
            'audio_weight_gib': audio_weight_bytes(self.shape) / (1024**3),
            'llm_act_gib': llm_activation_bytes(self.batch, self.seq_len, self.shape) / (1024**3),
            'audio_act_gib': audio_activation_bytes(self.audio_frames, self.audio_tokens, self.shape) / (1024**3),
        }
        self.rank_records.append({
            key: record[key]
            for key in (
                'step',
                'step_time_s',
                'sm_active_pct',
                'dram_active_pct',
                'samples',
                'peak_alloc_gib',
                'peak_reserved_gib',
                'gmi_used_mib_max',
                'musa_alloc_retries',
                'musa_ooms',
            )
        })
        if gc_timing is not None:
            self.rank_records[-1]['python_gc'] = gc_timing
        if not self.is_main:
            return
        self.records.append(record)
        with (self.out_dir / 'metrics_steps.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
        peak = record['peak_alloc_gib']
        peak_txt = f"{peak:.2f}GiB" if peak is not None else 'n/a'
        logger.info(
            '[s5000_metrics] step=%s time=%.3fs SM=%s DRAM=%s MBU=%.2f%% MFU=%.2f%% peak=%s',
            record['step'],
            step_s,
            record['sm_active_pct'],
            record['dram_active_pct'],
            record['mbu_pct'],
            record['mfu_pct'],
            peak_txt,
        )

    def on_train_end(self):
        if self._finish_edp is not None:
            self._finish_edp()
            self._finish_edp = None
        if self._fanout is not None:
            self._fanout.close()
            if self.rank == 8 and self._fanout.small is not None:
                import qwen_last_fa as last_fa
                last_fa.replay()
        if self._gc_timing is not None:
            self._gc_timing.close()
        (self.out_dir / f"metrics_rank{self.rank}.json").write_text(
            json.dumps(self.rank_records, indent=2), encoding='utf-8')
        if not self.is_main or not self.records:
            return
        usable = [record for record in self.records if record['step'] >= 6]
        if not usable:
            usable = self.records[1:] or self.records

        def mean(key):
            vals = [r[key] for r in usable if r.get(key) is not None]
            return sum(vals) / len(vals) if vals else None

        mean_step_s = mean('step_time_s')
        mean_mfu = mfu_pct(mean('forward_flops'), mean_step_s, self.peak_tflops)
        summary = {
            'model': 'Qwen/Qwen3-Omni-30B-A3B-Instruct',
            'framework': 'ms-swift-megatron-ep',
            'expert_model_parallel_size': self.ep,
            'peak_tflops_bf16_datasheet': PEAK_TFLOPS_DATASHEET,
            'mfu_denominator_tflops_per_gpu': self.peak_tflops,
            'peak_bandwidth_GBps': self.peak_bw,
            'seq_len': self.seq_len,
            'audio_tokens': self.audio_tokens,
            'text_tokens': self.seq_len - self.audio_tokens,
            'audio_frames': self.audio_frames,
            'micro_batch_size': self.batch,
            'global_batch_size': self.global_batch,
            'world_size': self.world_size,
            'train_audio': self.train_audio,
            'steps_all': self.records,
            'steps_steady': usable,
            'mean_step_time_s': mean_step_s,
            'mean_sm_active_pct': mean('sm_active_pct'),
            'mean_dram_active_pct': mean('dram_active_pct'),
            'mean_mbu_pct': mean('mbu_pct'),
            'mean_mfu_pct': mean_mfu,
            'mean_peak_alloc_gib': mean('peak_alloc_gib'),
        }
        (self.out_dir / 'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        lines = [
            '# Qwen3-Omni-30B-A3B Megatron 全参训练测试结果',
            '',
            f"序列 {self.seq_len} = 语音 {self.audio_tokens} + 文本 {self.seq_len - self.audio_tokens}。",
            '任务与 ZeRO-3 测试相同：音频输入、文本输出，音频 8192，比例 8:1。',
            f"并行：{self.nnodes} 机，TP {self.tp}，PP {self.pp}，EP {self.ep}，micro batch {self.batch}，"
            f"本步每卡 {self.seq_per_gpu:g} 条序列。Adam 在 GPU 上，动量 {self.momentum}。重计算 {self.recompute}。",
            f"MFU = 3 × 单卡本步前向 FLOPs / (step × {self.peak_tflops} TFLOP/s)。"
            f"一条序列的前向与 ZeRO-3 相同，本步按 {self.seq_per_gpu:g} 条计。",
            'MBU 按本卡专家分片（1/(EP×PP)）加 all-to-all，再按 micro-batch 放大激活。和 ZeRO-3 的分子不是同一套字节。',
            '',
            '| step | 耗时 (s) | SM active | DRAM active | MBU | MFU | 显存峰值 |',
            '| --- | --- | --- | --- | --- | --- | --- |',
        ]
        for record in usable:
            sm = record['sm_active_pct']
            dram = record['dram_active_pct']
            peak = record['peak_alloc_gib']
            lines.append('| {step} | {t:.3f} | {sm} | {dram} | {mbu:.2f}% | {mfu:.2f}% | {peak} |'.format(
                step=record['step'],
                t=record['step_time_s'],
                sm='' if sm is None else f"{sm:.1f}%",
                dram='' if dram is None else f"{dram:.1f}%",
                mbu=record['mbu_pct'],
                mfu=record['mfu_pct'],
                peak='' if peak is None else f"{peak:.2f} GiB",
            ))
        lines += [
            '',
            f"第 {usable[0]['step']}–{usable[-1]['step']} 步均值为 **{mean_step_s:.3f} s**，"
            f"SM **{(mean('sm_active_pct') or 0):.1f}%**，"
            f"DRAM **{(mean('dram_active_pct') or 0):.1f}%**，"
            f"MBU **{(mean('mbu_pct') or 0):.2f}%**，"
            f"MFU **{mean_mfu:.2f}%**，"
            f"显存峰值 **{(mean('peak_alloc_gib') or 0):.2f} GiB**。",
            '',
        ]
        (self.out_dir / '测试结果.md').write_text('\n'.join(lines), encoding='utf-8')
        logger.info('[s5000_metrics] wrote %s', self.out_dir / '测试结果.md')


def _avg(samples: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [s[key] for s in samples if s.get(key) is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


megatron_callbacks_map['s5000_metrics'] = S5000MegatronCallback
