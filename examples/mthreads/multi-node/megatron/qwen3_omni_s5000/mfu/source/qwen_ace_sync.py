"""Move the expert data-parallel parameter all-gather (and optionally the gradient
reduce-scatter) onto the S5000 copy engine.

Why: on this torch_musa/MCCL build, shader MCCL kernels cannot run under the
persistent GEMM kernels (probe_mccl_overlap.py: an async all-gather on a side
stream still adds its full 6.7 ms to a 45 ms GEMM loop), so Megatron's
overlap_param_gather prefetch cannot hide anything. The same exchange issued on
the asynchronous copy engine through mcclAllToAllv overlaps with the GEMMs
(probe_ace_overlap.py: 52.1 ms serial -> 47.9 ms). The expert data-parallel
group of the EP4 run has two ranks, so its all-gather is an all-to-all with
fixed counts: each rank sends its shard to both ranks. The dense group (8 ranks)
keeps Megatron's path.

What: replaces _ParamAndGradBucketGroup.start_param_sync for bucket groups whose
intra_distributed_optimizer_instance_group has exactly two ranks. Per bucket the
local shard is copied into a symmetric window twice (copy stream, copy engine),
exchanged with mcclAllToAllv on the ACE stream, and copied back into
bucket.param_data. The returned handle's wait() only makes the current stream
wait on the exchange event, so finish_param_sync keeps Megatron's prefetch
semantics (dispatch the next bucket group, keep computing). Bucketing is
required for that prefetch: with a single bucket the gather is dispatched and
waited by the same layer.

QWEN_ACE_GRAD=1 additionally routes the gradient reduce-scatter of the same
groups through the copy engine: the peer's shard portion is exchanged and added
into grad_data at wait() time. It needs overlap_grad_reduce=True so exchanges are
dispatched while backward still has compute to overlap with; Megatron's
start_grad_sync prologue (first-batch guard, early drain of the previous bucket
group, gradient scaling) is reproduced because the rest of that method is
replaced.

Symmetric windows are allocated once per process group, sized by the first
bucket group that uses it (all full-size groups share one size; the trailing
group is smaller), and reused sequentially: a group's exchange is complete
(before its event) before the next group reuses the window on the same stream.
"""

import ctypes
import os

import torch
import torch.distributed as dist
from ace_alltoall import _DTYPE, _alloc_window, ace_comm, _copy_stream, _libs, _stream
from qwen_gloo_p2p import _dbg

_PAIR = {}  # id(group) -> _PairSync


class _AceHandle:
    def __init__(self, event, after=()):
        self.event = event
        self.after = list(after)  # callables enqueued on the current stream after the wait

    def wait(self):
        current = torch.cuda.current_stream()  # Megatron swapped torch.cuda onto MUSA
        current.wait_event(self.event)
        for fn in self.after:
            fn()


class _PairSync:
    """Symmetric windows and the ACE communicator shared by all bucket groups of one
    two-rank process group."""

    def __init__(self, group, nbytes):
        lib, _ = _libs()
        self.group = group
        self.rank = dist.get_rank(group)
        self.nbytes = nbytes
        self.comm = ace_comm(group).comm
        _dbg(f"ACE pair {dist.get_process_group_ranks(group)}: allocating 2 x {nbytes / 1e6:.0f} MB windows (comm=0x{self.comm.value:x})")
        self.send_win = _alloc_window(lib, self.comm, nbytes)
        self.recv_win = _alloc_window(lib, self.comm, nbytes)
        self.stage = None  # receive staging for the reduce-scatter, allocated on first use
        if self.rank == 0 and int(os.environ.get("RANK", "0")) == 0:
            print(f"QWEN_ACE_SYNC windows: {nbytes / 1e6:.0f} MB x2 per rank", flush=True)

    def ensure(self, nbytes):
        """Make the windows at least `nbytes` before any bucket of a group touches them.

        Called at the top of an exchange with the group's largest bucket so a
        reallocation never happens between the copy-in loop and the exchange.
        Both ranks run the same bucket sequence, so the new symmetric windows stay
        aligned; the old ones are leaked (ace_alltoall._grow does the same).
        """
        if nbytes <= self.nbytes:
            return
        lib, _ = _libs()
        self.send_win = _alloc_window(lib, self.comm, nbytes)
        self.recv_win = _alloc_window(lib, self.comm, nbytes)
        self.nbytes = nbytes
        if self.rank == 0 and int(os.environ.get("RANK", "0")) == 0:
            print(f"QWEN_ACE_SYNC windows grown: {nbytes / 1e6:.0f} MB x2 per rank", flush=True)


def _pair_sync(bucket_group):
    size = getattr(bucket_group, "intra_distributed_optimizer_instance_size", None)
    group = getattr(bucket_group, "intra_distributed_optimizer_instance_group", None)
    if size != 2 or group is None:
        return None
    # One _PairSync per rank set: bucket groups are distinct ProcessGroup objects of
    # the same two ranks, and per-group windows cost 2 x largest-bucket each (28 bucket
    # groups -> ~36 GB -> OOM in the PP2 runs).
    key = tuple(dist.get_process_group_ranks(group))
    sync = _PAIR.get(key)
    if sync is None:
        # Both ranks of the pair start syncing the same bucket group first (identical
        # layer/bucket layout), so the window size below is symmetric. Do not inflate it
        # with ddp_config.bucket_size (bytes in this Megatron): a 640 MB symmetric
        # window fails mcclMemAlloc with rc=1; 2 x the bucket (164 MB) is what works.
        largest = max(bucket.param_data.numel() * bucket.param_data.element_size() for bucket in bucket_group.buckets)
        sync = _PairSync(group, 2 * largest)
        _PAIR[key] = sync
    return sync


def _memcpy(dst, src, nbytes, stream_ptr):
    _, musa = _libs()
    rc = musa.musaMemcpyAsync(dst, src, nbytes, 3, stream_ptr)  # 3 = device-to-device
    if rc != 0:
        raise RuntimeError(f"musaMemcpyAsync failed rc={rc}")


def _ptr(address):
    return ctypes.c_void_p(address)


def _mccl_error(rc):
    lib, musa = _libs()
    text = lib.mcclGetErrorString(rc)
    text = text.decode() if text else ""
    if not text:
        musa_err = musa.musaGetErrorString(rc)
        text = musa_err.decode() if musa_err else ""
    return text


def _settle_copy_stream(copy_ptr):
    # mcclAllToAllv reads the window from the host launch, so the copies must land first.
    _, musa = _libs()
    rc = musa.musaStreamSynchronize(copy_ptr)
    if rc != 0:
        raise RuntimeError(f"musaStreamSynchronize(copy) failed rc={rc}")


def _ace_all_gather(bucket_group, sync):
    """All-gather every bucket of the group into bucket.param_data via the copy engine.

    Only the peer's shard travels: the local half of param_data already holds this
    rank's shard, so the exchange sends my shard to the peer alone and copies the
    peer's shard (which lands at recv offset peer * shard) straight back into
    param_data. That is half the bytes of a literal all-gather; the first version
    moved 320 MB in and 320 MB out per bucket and recovered only a quarter of the
    0.265 s because device-to-device copies are SM kernels that compete with the
    GEMMs.
    """
    lib, _ = _libs()
    copy_stream, ace_stream = _copy_stream(), _stream()
    buckets = bucket_group.buckets
    largest = max(bucket.param_data.numel() * bucket.param_data.element_size() for bucket in buckets)
    sync.ensure(2 * largest)
    copy_stream.wait_stream(torch.cuda.current_stream())
    copy_ptr = _ptr(copy_stream.musa_stream)
    ace_ptr = _ptr(ace_stream.musa_stream)
    peer = 1 - sync.rank
    with torch.cuda.stream(copy_stream):
        for bucket in buckets:
            full = bucket.param_data
            shard_elems = full.numel() // 2
            shard_bytes = shard_elems * full.element_size()
            local = full[sync.rank * shard_elems:(sync.rank + 1) * shard_elems]
            # Place my shard where the peer's slice lives: offset peer * shard on both
            # ranks, so one global sdispls table serves both.
            _memcpy(_ptr(sync.send_win.value + peer * shard_bytes), _ptr(local.data_ptr()), shard_bytes, copy_ptr)
    _settle_copy_stream(copy_ptr)
    ace_stream.wait_stream(copy_stream)
    # One exchange then one copy-out per bucket. They cannot be batched separately: every
    # bucket's exchange lands in the same receive window (sized to the largest bucket, and
    # mcclMemAlloc already fails at 640 MB), so bucket i's data must be copied out before
    # bucket i+1's exchange overwrites the window. Giving each bucket its own window would
    # need n_buckets x 164 MB of symmetric memory, which does not fit.
    with torch.cuda.stream(ace_stream):
        for bucket in buckets:
            full = bucket.param_data
            shard_elems = full.numel() // 2
            shard_bytes = shard_elems * full.element_size()
            # counts and displacements are in elements of the dtype
            send_counts = (ctypes.c_size_t * 2)(*[shard_elems if dst == peer else 0 for dst in range(2)])
            recv_counts = (ctypes.c_size_t * 2)(*[shard_elems if src == peer else 0 for src in range(2)])
            # global_sdispls[src * 2 + dst]: rank 0's shard sits at offset s (it goes to
            # rank 1), rank 1's shard at offset 0 (it goes to rank 0).
            sdispls = (ctypes.c_size_t * 4)(0, shard_elems, 0, 0)
            # The peer's shard lands at rdispls[peer] = peer * shard: exactly where it
            # belongs in param_data, so it is copied back in place.
            rdispls = (ctypes.c_size_t * 2)(0, shard_elems)
            rc = lib.mcclAllToAllv(sync.send_win, send_counts, sdispls, sync.recv_win, recv_counts, rdispls,
                                   _DTYPE[full.dtype], sync.comm, ace_ptr)
            if rc != 0:
                raise RuntimeError(f"mcclAllToAllv(all-gather) failed rc={rc} {_mccl_error(rc)}")
            dst = full[peer * shard_elems:(peer + 1) * shard_elems]
            _memcpy(_ptr(dst.data_ptr()), _ptr(sync.recv_win.value + peer * shard_bytes), shard_bytes, ace_ptr)
        event = ace_stream.record_event()
    return _AceHandle(event)


def _ace_reduce_scatter(bucket_group, sync):
    lib, _ = _libs()
    copy_stream, ace_stream = _copy_stream(), _stream()
    buckets = bucket_group.buckets
    largest = max(bucket.grad_data.numel() * bucket.grad_data.element_size() for bucket in buckets)
    sync.ensure(2 * largest)
    # One staging buffer per process group, reused sequentially: bucket k's add is
    # queued on the ACE stream before bucket k+1's receive overwrites the buffer.
    # Keeping a per-bucket buffer until wait() would hold ~7 GB for 46 buckets and
    # push the 80 GiB cards over (the first aceparamgrad attempt stalled at 81 GB).
    if sync.stage is None or sync.stage.numel() * sync.stage.element_size() < largest // 2:
        sync.stage = torch.empty(largest // 2 // buckets[0].grad_data.element_size(),
                                 dtype=buckets[0].grad_data.dtype, device="musa")
    copy_stream.wait_stream(torch.cuda.current_stream())
    copy_ptr = _ptr(copy_stream.musa_stream)
    ace_ptr = _ptr(ace_stream.musa_stream)
    peer = 1 - sync.rank
    with torch.cuda.stream(copy_stream):
        for bucket in buckets:
            grad = bucket.grad_data
            shard_elems = grad.numel() // 2
            shard_bytes = shard_elems * grad.element_size()
            # The peer owns shard `peer`; its contribution sits in my grad_data there.
            src = grad[peer * shard_elems:(peer + 1) * shard_elems]
            _memcpy(_ptr(sync.send_win.value + peer * shard_bytes), _ptr(src.data_ptr()), shard_bytes, copy_ptr)
    _settle_copy_stream(copy_ptr)
    ace_stream.wait_stream(copy_stream)
    with torch.cuda.stream(ace_stream):
        for bucket in buckets:
            grad = bucket.grad_data
            shard_elems = grad.numel() // 2
            # counts and displacements are in elements of the dtype
            send_counts = (ctypes.c_size_t * 2)(*[shard_elems if dst == peer else 0 for dst in range(2)])
            recv_counts = (ctypes.c_size_t * 2)(*[shard_elems if src == peer else 0 for src in range(2)])
            # global_sdispls[src * 2 + dst]: rank 0 sends its second half to rank 1,
            # rank 1 its first half to rank 0.
            sdispls = (ctypes.c_size_t * 4)(0, shard_elems, 0, 0)
            rdispls = (ctypes.c_size_t * 2)(0, shard_elems)
            rc = lib.mcclAllToAllv(sync.send_win, send_counts, sdispls, sync.recv_win, recv_counts, rdispls,
                                   _DTYPE[grad.dtype], sync.comm, ace_ptr)
            if rc != 0:
                raise RuntimeError(f"mcclAllToAllv(reduce-scatter) failed rc={rc} {_mccl_error(rc)}")
            # Data from the peer lands at rdispls[peer] = peer * shard. Stage it and add
            # it into my shard right here, in ACE stream order after the memcpy.
            part = sync.stage[:shard_elems]
            shard_bytes = shard_elems * grad.element_size()
            _memcpy(_ptr(part.data_ptr()), _ptr(sync.recv_win.value + peer * shard_bytes), shard_bytes, ace_ptr)
            grad[sync.rank * shard_elems:(sync.rank + 1) * shard_elems].add_(part)
        event = ace_stream.record_event()
    return _AceHandle(event)


def install():
    from megatron.core.distributed import param_and_grad_buffer as pgb

    if getattr(pgb._ParamAndGradBucketGroup, "_ace_patched", False):
        return
    orig_param = pgb._ParamAndGradBucketGroup.start_param_sync
    orig_grad = pgb._ParamAndGradBucketGroup.start_grad_sync
    want_grad = os.environ.get("QWEN_ACE_GRAD", "0") == "1"

    def start_param_sync(self, force_sync=False):
        sync = _pair_sync(self)
        if sync is None:
            return orig_param(self, force_sync)
        assert self.ddp_config.overlap_param_gather
        handle = _ace_all_gather(self, sync)
        if force_sync:  # first step gathers everything before the forward starts
            handle.wait()
            self.param_gather_handle = None
        else:
            self.param_gather_handle = handle
        self.param_gather_dispatched = True

    def start_grad_sync(self, force_all_reduce=False):
        sync = _pair_sync(self) if want_grad else None
        if sync is None or force_all_reduce:
            return orig_grad(self, force_all_reduce)
        if self.is_first_batch and self.grad_reduce_handle is not None:
            return
        previous = self.previous_grad_reduce_bucket_group
        if previous is not None and previous.grad_reduce_handle is not None:
            previous.finish_grad_sync(force_all_reduce=force_all_reduce)
        assert self.grad_reduce_handle is None, "Should not have multiple communication calls outstanding at once"
        with torch.no_grad():
            for bucket in self.buckets:
                if bucket.gradient_scaling_factor != 1.0:
                    bucket.grad_data *= bucket.gradient_scaling_factor
        handle = _ace_reduce_scatter(self, sync)
        if self.ddp_config.overlap_grad_reduce:
            self.grad_reduce_handle = handle
        else:
            handle.wait()

    pgb._ParamAndGradBucketGroup.start_param_sync = start_param_sync
    pgb._ParamAndGradBucketGroup.start_grad_sync = start_grad_sync
    pgb._ParamAndGradBucketGroup._ace_patched = True
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"QWEN_ACE_SYNC active: copy-engine param all-gather for 2-rank groups, grad={want_grad}", flush=True)
