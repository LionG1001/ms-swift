"""All-to-all on the S5000 copy engine.

Shader MCCL (mcclKernel_SendRecv) runs on the same multiprocessors as GroupGEMM.
A separate stream then only interleaves the two kernels; the step time stays the sum.
MCCL over ACE uses mcclAceCommInitRank and moves the bytes on the Async Copy Engine,
which can run while GroupGEMM occupies the multiprocessors.

The send buffer has to be symmetric memory from mcclMemAlloc, registered with
MCCL_WIN_COLL_SYMMETRIC. Ordinary caching-allocator tensors are copied in and out.

mcclAllToAllv names its third argument global_sdispls. On this MCCL build the
copy engine indexes it as global_sdispls[src * nranks + dst]: the element
offset in rank src's send buffer of the bytes destined for rank dst. Every
rank has to pass that full nranks*nranks table. A local prefix sum only
matches when every rank sends the same counts, which MoE routing does not.
"""
from __future__ import annotations

import ctypes
from typing import Dict, Sequence

import torch
import torch.distributed as dist

_DTYPE = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int32: 2,
    torch.int64: 4,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}

_COMM: Dict[int, "_AceComm"] = {}
_STREAM = None
_COPY_STREAM = None
_LIB = None
_MUSA = None


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 128)]


class _AceComm:
    def __init__(self, comm):
        self.comm = comm
        # Two windows so a hidden-state all-to-all and the matching probs all-to-all
        # can be in flight together. A third launch must wait first.
        self.send = [None, None]
        self.recv = [None, None]
        self.cap = 0
        self.next_slot = 0


def _libs():
    global _LIB, _MUSA
    if _LIB is None:
        _LIB = ctypes.CDLL("libmccl.so.2")
        _MUSA = ctypes.CDLL("libmusart.so")
        _LIB.mcclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
        _LIB.mcclGetUniqueId.restype = ctypes.c_int
        _LIB.mcclAceCommInitRank.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            _UniqueId,
            ctypes.c_int,
        ]
        _LIB.mcclAceCommInitRank.restype = ctypes.c_int
        _LIB.mcclGetErrorString.argtypes = [ctypes.c_int]
        _LIB.mcclGetErrorString.restype = ctypes.c_char_p
        _LIB.mcclMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        _LIB.mcclMemAlloc.restype = ctypes.c_int
        _LIB.mcclCommWindowRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        _LIB.mcclCommWindowRegister.restype = ctypes.c_int
        _LIB.mcclAllToAllv.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _LIB.mcclAllToAllv.restype = ctypes.c_int
        _MUSA.musaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _MUSA.musaMemcpyAsync.restype = ctypes.c_int
        _MUSA.musaGetErrorString.argtypes = [ctypes.c_int]
        _MUSA.musaGetErrorString.restype = ctypes.c_char_p
        _MUSA.musaStreamSynchronize.argtypes = [ctypes.c_void_p]
        _MUSA.musaStreamSynchronize.restype = ctypes.c_int
    return _LIB, _MUSA


def _check(rc, what):
    if rc == 0:
        return
    lib, musa = _libs()
    err = lib.mcclGetErrorString(rc)
    text = err.decode() if err else ""
    if not text:
        musa_err = musa.musaGetErrorString(rc)
        text = musa_err.decode() if musa_err else ""
    raise RuntimeError(f"{what} failed: rc={rc} {text}")


def _as_counts(values: Sequence[int]) -> ctypes.Array:
    arr = (ctypes.c_size_t * len(values))()
    for i, value in enumerate(values):
        arr[i] = int(value)
    return arr


def _displs(counts: ctypes.Array) -> ctypes.Array:
    out = (ctypes.c_size_t * len(counts))()
    running = 0
    for i, count in enumerate(counts):
        out[i] = running
        running += int(count)
    return out


def _global_sdispls(group, send_rows, row: int) -> ctypes.Array:
    """Element offsets global_sdispls[src * nranks + dst] for every rank."""
    world = dist.get_world_size(group)
    local = torch.tensor(
        [int(v) * row for v in send_rows],
        dtype=torch.int64,
        device=torch.cuda.current_device(),
    )
    matrix = torch.empty(world * world, dtype=torch.int64, device=local.device)
    dist.all_gather_into_tensor(matrix, local, group=group)
    rows = matrix.view(world, world).tolist()
    flat = [0] * (world * world)
    for src, counts in enumerate(rows):
        running = 0
        for dst, count in enumerate(counts):
            flat[src * world + dst] = running
            running += int(count)
    return _as_counts(flat)


def _stream():
    global _STREAM
    # megatron's import swaps torch.cuda.Stream onto the MUSA stream type.
    if _STREAM is None:
        _STREAM = torch.cuda.Stream()
    return _STREAM


def _copy_stream():
    global _COPY_STREAM
    # Distinct from the all-to-all stream. Synchronizing the memcpy must not
    # drain an AllToAllv already queued on the copy engine, or the following
    # GroupGEMM cannot overlap that all-to-all.
    if _COPY_STREAM is None:
        _COPY_STREAM = torch.cuda.Stream()
    return _COPY_STREAM


def _alloc_window(lib, comm, nbytes: int) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p()
    _check(lib.mcclMemAlloc(ctypes.byref(ptr), nbytes), "mcclMemAlloc")
    win = ctypes.c_void_p()
    _check(
        lib.mcclCommWindowRegister(comm, ptr, nbytes, ctypes.byref(win), 1),
        "mcclCommWindowRegister",
    )
    return ptr


def _grow(state: _AceComm, nbytes: int, group):
    # Symmetric windows must be the same size and the same virtual address on
    # every rank. A rank that sends nothing still has to allocate the largest
    # buffer in the group, or mcclCommWindowRegister returns a MUSA error.
    need = torch.tensor([int(nbytes)], dtype=torch.int64, device=torch.cuda.current_device())
    dist.all_reduce(need, op=dist.ReduceOp.MAX, group=group)
    nbytes = int(need.item())
    if nbytes <= state.cap:
        return
    lib, _ = _libs()
    # Old windows are leaked; the MoE token count is fixed after the first
    # step, so this happens once.
    for slot in (0, 1):
        state.send[slot] = _alloc_window(lib, state.comm, nbytes)
        state.recv[slot] = _alloc_window(lib, state.comm, nbytes)
    state.cap = nbytes


def ace_comm(group) -> _AceComm:
    """Create the ACE communicator for this process group. Collective.

    Keyed by the rank set: Megatron hands out one ProcessGroup object per DDP
    bucket group, so keying by id(group) built one communicator (with its own
    buffers) per bucket — in the PP2 run that was ~28 communicators and, with the
    per-group symmetric windows of qwen_ace_sync, ~36 GB of device memory.
    The unique id is exchanged through the default store so the creation does not
    depend on both ranks passing the same group object first."""
    ranks = tuple(dist.get_process_group_ranks(group))
    key = ranks
    state = _COMM.get(key)
    if state is not None:
        return state
    lib, _ = _libs()
    group_rank = dist.get_rank(group)
    store_key = ("qwen_ace_uid_" + "_".join(str(r) for r in ranks)).encode()
    store = torch.distributed.distributed_c10d._get_default_store()
    if group_rank == 0:
        uid = _UniqueId()
        _check(lib.mcclGetUniqueId(ctypes.byref(uid)), "mcclGetUniqueId")
        raw = bytes((ctypes.c_ubyte * 128).from_address(ctypes.addressof(uid)))
        store.set(store_key, raw)
    else:
        import time as _time
        deadline = _time.time() + 300
        while True:
            try:
                raw = store.get(store_key)
                break
            except Exception:
                if _time.time() > deadline:
                    raise
                _time.sleep(0.05)
    uid = _UniqueId()
    ctypes.memmove(ctypes.addressof(uid), raw, 128)
    comm = ctypes.c_void_p()
    _check(
        lib.mcclAceCommInitRank(ctypes.byref(comm), len(ranks), uid, group_rank),
        "mcclAceCommInitRank",
    )
    # One token of symmetric memory so the windows exist before the first layer.
    state = _AceComm(comm)
    _grow(state, 4096, group)
    _COMM[key] = state
    return state


class AceAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, send, group, send_counts, recv_counts):
        recv = _launch(send, group, send_counts, recv_counts)
        ctx.group = group
        ctx.send_counts = tuple(int(v) for v in send_counts)
        ctx.recv_counts = tuple(int(v) for v in recv_counts)
        return recv

    @staticmethod
    def backward(ctx, grad):
        # Backward runs after the consumer, so the returned gradient has to be ready.
        grad_in = _launch(grad.contiguous(), ctx.group, ctx.recv_counts, ctx.send_counts)
        wait_tensor(grad_in)
        return grad_in, None, None, None


def _launch(send, group, send_token_counts, recv_token_counts):
    send = send.contiguous()
    if send.dtype not in _DTYPE:
        raise RuntimeError(f"ACE all-to-all has no MCCL dtype for {send.dtype}")
    row = 1 if send.dim() == 1 else int(send.shape[1])
    if send.dim() > 2:
        raise RuntimeError(f"ACE all-to-all expects 1D or 2D, got {tuple(send.shape)}")
    send_rows = [int(v) for v in send_token_counts]
    recv_rows = [int(v) for v in recv_token_counts]
    send_counts = _as_counts([v * row for v in send_rows])
    recv_counts = _as_counts([v * row for v in recv_rows])
    if sum(send_rows) != send.shape[0]:
        raise RuntimeError(
            f"ACE send counts sum to {sum(send_rows)} rows, tensor has {send.shape[0]}"
        )
    self_rank = dist.get_rank(group)
    if send_rows[self_rank] != recv_rows[self_rank]:
        raise RuntimeError("local all-to-all row count does not match on send and recv")
    # Collective: every rank needs every other rank's send counts to fill
    # global_sdispls. This is a few dozen integers, before the copy engine starts.
    sdispls = _global_sdispls(group, send_rows, row)
    lib, musa = _libs()
    state = ace_comm(group)
    nbytes = max(sum(send_rows), sum(recv_rows)) * row * send.element_size()
    _grow(state, max(nbytes, 4096), group)
    rdispls = _displs(recv_counts)
    slot = state.next_slot
    state.next_slot = 1 - slot
    send_buf = state.send[slot]
    recv_buf = state.recv[slot]
    copy_stream = _copy_stream()
    ace_stream = _stream()
    copy_stream.wait_stream(torch.cuda.current_stream())
    copy_ptr = ctypes.c_void_p(copy_stream.musa_stream)
    ace_ptr = ctypes.c_void_p(ace_stream.musa_stream)
    with torch.cuda.stream(copy_stream):
        out_shape = (sum(recv_rows),) if send.dim() == 1 else (sum(recv_rows), send.shape[1])
        recv = torch.empty(out_shape, dtype=send.dtype, device=send.device)
        if send.numel():
            _check(
                musa.musaMemcpyAsync(
                    send_buf,
                    ctypes.c_void_p(send.data_ptr()),
                    send.numel() * send.element_size(),
                    3,
                    copy_ptr,
                ),
                "musaMemcpyAsync send",
            )
    # ACE reads the symmetric window from the host launch. The memcpy has to
    # land first. This stream has no AllToAllv on it, so the wait does not
    # drain the copy-engine collective the GroupGEMM is meant to overlap.
    _check(musa.musaStreamSynchronize(copy_ptr), "musaStreamSynchronize send")
    ace_stream.wait_stream(copy_stream)
    with torch.cuda.stream(ace_stream):
        _check(
            lib.mcclAllToAllv(
                send_buf,
                send_counts,
                sdispls,
                recv_buf,
                recv_counts,
                rdispls,
                _DTYPE[send.dtype],
                state.comm,
                ace_ptr,
            ),
            "mcclAllToAllv",
        )
        if recv.numel():
            _check(
                musa.musaMemcpyAsync(
                    ctypes.c_void_p(recv.data_ptr()),
                    recv_buf,
                    recv.numel() * recv.element_size(),
                    3,
                    ace_ptr,
                ),
                "musaMemcpyAsync recv",
            )
        event = ace_stream.record_event()
    # Do not wait on the compute stream here. The caller waits when it is
    # about to read the tensor. GroupGEMM queued after that, and before the
    # next launch samples the compute stream, overlaps the next all-to-all.
    send.record_stream(copy_stream)
    send.record_stream(ace_stream)
    recv.record_stream(ace_stream)
    recv._ace_event = event
    recv._ace_keepalive = (send_counts, recv_counts, sdispls, rdispls)
    return recv


def wait_tensor(tensor: torch.Tensor):
    event = getattr(tensor, "_ace_event", None)
    if event is None:
        return tensor
    torch.cuda.current_stream().wait_event(event)
    tensor.record_stream(torch.cuda.current_stream())
    tensor._ace_event = None
    tensor._ace_keepalive = None
    return tensor


def all_to_all(send, group, send_counts, recv_counts):
    return AceAllToAll.apply(send, group, list(send_counts), list(recv_counts))
