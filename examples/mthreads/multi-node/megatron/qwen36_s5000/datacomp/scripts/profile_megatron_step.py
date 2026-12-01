"""Capture a bounded Megatron training step and inspect optimizer-state placement."""

import json
import os
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
from time import monotonic_ns


def optimizer_placement(trainer):
    import torch

    def tensors_in(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors_in(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors_in(item)

    def count(tensors):
        bytes_by_device = Counter()
        scalar_bytes = Counter()
        seen = set()
        for tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            key = f"{tensor.device.type}/{tensor.dtype}"
            size = tensor.numel() * tensor.element_size()
            bytes_by_device[key] += size
            if tensor.numel() == 1:
                scalar_bytes[key] += size
        return {"bytes": dict(bytes_by_device), "scalar_bytes": dict(scalar_bytes)}

    optimizers = getattr(trainer.optimizer, "chained_optimizers", [trainer.optimizer])
    rows = []
    for wrapper in optimizers:
        inner = wrapper.optimizer
        rows.append({
            "wrapper": type(wrapper).__name__,
            "optimizer": type(inner).__name__,
            "state": count(tensors_in(inner.state)),
            "params": count(tensors_in([group["params"] for group in inner.param_groups])),
        })
    free, total = torch.musa.mem_get_info()
    return {
        "event": "optimizer_placement",
        "step_completed": trainer.state.iteration,
        "optimizer_cpu_offload": trainer.args.optimizer_cpu_offload,
        "offload_model": trainer.args.offload_model,
        "offload_optimizer": trainer.args.offload_optimizer,
        "distributed_optimizer": trainer.args.use_distributed_optimizer,
        "optimizers": rows,
        "device_free_bytes": int(free),
        "device_total_bytes": int(total),
        "allocated_bytes": torch.musa.memory_allocated(),
        "reserved_bytes": torch.musa.memory_reserved(),
    }


def record_deepep(emit, *, ace):
    from deep_ep import Buffer

    calls = Counter()
    backend = "deepep_ace" if ace else "deepep"

    def observe(operation, method):
        @wraps(method)
        def call(buffer, *args, **kwargs):
            result = method(buffer, *args, **kwargs)
            calls[operation] += 1
            if calls[operation] == 1:
                emit({"event": backend + "_first_" + operation, "group_size": buffer.group_size})
            return result

        return call

    for operation in ("dispatch", "combine"):
        name = operation + "_ace" if ace else operation
        setattr(Buffer, name, observe(operation, getattr(Buffer, name)))
    return calls


@contextmanager
def profile_deepep_ace(record_function):
    """Tag ACE calls with the local input tensor bytes represented by each operation."""
    from deep_ep import Buffer

    methods = {"layout": "get_dispatch_layout", "dispatch": "dispatch_ace", "combine": "combine_ace"}
    originals = {name: getattr(Buffer, name) for name in methods.values()}

    def annotate(phase, method):
        @wraps(method)
        def call(buffer, *args, **kwargs):
            input_name = "topk_idx" if phase == "layout" else "x"
            value = args[0] if args else kwargs[input_name]
            tensors = value if isinstance(value, tuple) else (value,)
            size = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
            with record_function(f"qwen36/deepep_ace/{phase}/{size}"):
                return method(buffer, *args, **kwargs)

        return call

    for phase, name in methods.items():
        setattr(Buffer, name, annotate(phase, originals[name]))
    try:
        yield
    finally:
        for name, method in originals.items():
            setattr(Buffer, name, method)


@contextmanager
def capture_ace_events(output_path):
    """Record host and caller-stream timings for ACE without enabling Kineto."""
    import torch
    from deep_ep import Buffer

    device = torch.musa
    names = ("get_dispatch_layout", "dispatch_ace", "combine_ace")
    originals = {name: getattr(Buffer, name) for name in names}
    events = []
    origin = device.Event(enable_timing=True)
    origin.record()
    step_start = monotonic_ns()

    def observe(name, method):
        @wraps(method)
        def call(buffer, *args, **kwargs):
            stream = device.current_stream()
            start = device.Event(enable_timing=True)
            stop = device.Event(enable_timing=True)
            start.record(stream)
            entered = monotonic_ns()
            result = method(buffer, *args, **kwargs)
            returned = monotonic_ns()
            stop.record(stream)
            events.append((name, start, stop, entered, returned))
            return result

        return call

    for name, method in originals.items():
        setattr(Buffer, name, observe(name, method))
    try:
        yield
    finally:
        for name, method in originals.items():
            setattr(Buffer, name, method)

    if not events:
        raise RuntimeError("No DeepEP ACE operations were captured.")
    device.synchronize()
    records = [
        {
            "operation": name,
            "caller_stream_offset_ms": origin.elapsed_time(start),
            "caller_stream_elapsed_ms": start.elapsed_time(stop),
            "host_offset_ms": (entered - step_start) / 1e6,
            "host_call_ms": (returned - entered) / 1e6,
        }
        for name, start, stop, entered, returned in events
    ]
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(records, file, allow_nan=False)


@contextmanager
def time_deepep_dispatch():
    """Record host calls without Kineto, GPU events, or device synchronization."""
    from deep_ep import Buffer

    dispatch = Buffer.dispatch
    calls = []

    @wraps(dispatch)
    def timed_dispatch(buffer, *args, **kwargs):
        cached = kwargs.get("handle", args[1] if len(args) > 1 else None) is not None
        start = monotonic_ns()
        result = dispatch(buffer, *args, **kwargs)
        stop = monotonic_ns()
        calls.append({"start_ns": start, "end_ns": stop, "cached": cached})
        return result

    Buffer.dispatch = timed_dispatch
    try:
        yield calls
    finally:
        Buffer.dispatch = dispatch


@contextmanager
def profile_expert_gemm(record_function):
    from transformer_engine.pytorch.module import grouped_linear

    grouped_gemm = grouped_linear.general_grouped_gemm
    projections = {(1024, 2048): "fc1", (2048, 512): "fc2"}
    phases = {"TN": "forward", "NN": "dgrad", "NT": "wgrad"}

    @wraps(grouped_gemm)
    def annotated(a, b, out, *args, **kwargs):
        layout = kwargs.get("layout", "TN")
        splits = kwargs.get("m_splits")
        if len(a) not in (32, 64, 128) or splits is None or layout not in phases:
            return grouped_gemm(a, b, out, *args, **kwargs)
        shape = tuple((out if layout == "NT" else a)[0].shape)
        projection = projections.get(shape)
        if projection is None:
            return grouped_gemm(a, b, out, *args, **kwargs)
        with record_function(f"qwen36/expert_gemm/{projection}/{phases[layout]}/{sum(splits)}"):
            return grouped_gemm(a, b, out, *args, **kwargs)

    grouped_linear.general_grouped_gemm = annotated
    try:
        yield
    finally:
        grouped_linear.general_grouped_gemm = grouped_gemm


@contextmanager
def profile_pipeline_p2p(record_function):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import p2p_communication

    pipeline_group = parallel_state.get_pipeline_model_parallel_group()
    batch_p2p = dist.batch_isend_irecv
    individual_p2p = p2p_communication._p2p_ops

    def scope(sends, recvs, peers):
        tensors = sends + recvs
        if not tensors:
            return nullcontext()
        is_shape = all(t.dtype == torch.int64 and t.numel() == 3 for t in tensors)
        kind = "shape" if is_shape else "tensor"
        sent = sum(t.numel() * t.element_size() for t in sends)
        received = sum(t.numel() * t.element_size() for t in recvs)
        peer_label = ",".join(map(str, sorted(peers)))
        return record_function(f"qwen36/pipeline_p2p/{kind}/{sent}/{received}/{peer_label}")

    @wraps(batch_p2p)
    def annotated_batch(ops):
        if not ops or any(op.group is not pipeline_group for op in ops):
            return batch_p2p(ops)
        sends = [op.tensor for op in ops if op.op is dist.isend]
        recvs = [op.tensor for op in ops if op.op is dist.irecv]
        with scope(sends, recvs, {op.peer for op in ops}):
            return batch_p2p(ops)

    @wraps(individual_p2p)
    def annotated_individual(**kwargs):
        sends = []
        recvs = []
        peers = set()
        for side in ("prev", "next"):
            peer = kwargs[f"{side}_pipeline_rank"]
            send = kwargs[f"tensor_send_{side}"]
            recv = kwargs[f"tensor_recv_{side}"]
            if send is not None:
                sends.append(send)
                peers.add(peer)
            if recv is not None:
                recvs.append(recv)
                peers.add(peer)
        with scope(sends, recvs, peers):
            return individual_p2p(**kwargs)

    dist.batch_isend_irecv = annotated_batch
    p2p_communication._p2p_ops = annotated_individual
    try:
        yield
    finally:
        p2p_communication._p2p_ops = individual_p2p
        dist.batch_isend_irecv = batch_p2p


@contextmanager
def profile_packed_sft(record_function):
    import megatron_musa_sdpa
    import megatron_sparse_sft_head
    import torch.distributed as dist
    from mcore_bridge.model.mm_gpts.qwen3_5 import Qwen3_5MoeGatedDeltaNet

    originals = (
        (megatron_musa_sdpa, "packed_causal_sdpa", "qwen36/packed_sdpa"),
        (megatron_sparse_sft_head, "supervised_positions_loss", "qwen36/sparse_vocab_loss"),
        (Qwen3_5MoeGatedDeltaNet, "forward", "qwen36/packed_gdn"),
        (dist, "all_to_all_single", "qwen36/expert_alltoall"),
    )
    methods = [getattr(module, name) for module, name, _ in originals]

    def annotate(method, label):
        @wraps(method)
        def call(*args, **kwargs):
            with record_function(label):
                return method(*args, **kwargs)

        return call

    for (module, name, label), method in zip(originals, methods, strict=True):
        setattr(module, name, annotate(method, label))
    try:
        yield
    finally:
        for (module, name, _), method in zip(originals, methods, strict=True):
            setattr(module, name, method)


@contextmanager
def capture_step(trainer, base, trace_path):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    get_schedule = base.get_forward_backward_func
    optimizer_step = trainer.optimizer.step

    def annotated_schedule():
        schedule = get_schedule()

        def run(*args, **kwargs):
            with record_function("qwen36/forward_backward"):
                return schedule(*args, **kwargs)

        return run

    def annotated_optimizer(*args, **kwargs):
        with record_function("qwen36/optimizer_step"):
            return optimizer_step(*args, **kwargs)

    base.get_forward_backward_func = annotated_schedule
    trainer.optimizer.step = annotated_optimizer
    annotate_gemm = os.environ.get("QWEN36_PROFILE_EXPERT_GEMM") == "1"
    expert_gemm = profile_expert_gemm(record_function) if annotate_gemm else nullcontext()
    annotate_p2p = os.environ.get("QWEN36_PROFILE_PIPELINE_P2P") == "1"
    pipeline_p2p = profile_pipeline_p2p(record_function) if annotate_p2p else nullcontext()
    annotate_ace = os.environ.get("QWEN36_PROFILE_DEEPEP_ACE") == "1"
    deepep_ace = profile_deepep_ace(record_function) if annotate_ace else nullcontext()
    packed_sft = profile_packed_sft(record_function) if os.environ.get("QWEN36_PROFILE_PACKED_SFT") == "1" else nullcontext()
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as prof:
            with expert_gemm, pipeline_p2p, deepep_ace, packed_sft, record_function("qwen36/training_step"):
                yield
                with record_function("qwen36/profile_terminal_sync"):
                    torch.musa.synchronize()
        prof.export_chrome_trace(str(trace_path))
    finally:
        base.get_forward_backward_func = get_schedule
        trainer.optimizer.step = optimizer_step
