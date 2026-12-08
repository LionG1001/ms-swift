"""Route cross-node traffic away from MCCL's Socket transport in the PP4 run.

On this MCCL 2.11.4 build the RoCE (NET/IB) transport crashes at init with 8
ranks per node ("stack smashing detected"), and the Socket transport moves a
32 MiB point-to-point message in 1.8-3.9 s (probe_p2p: should be ~15 ms), while
small collectives on it are fine. Megatron's pipeline Send/Recv carries one
32 MiB activation tensor per micro-batch between stages, i.e. every stage
boundary; over Socket that alone made a step take 13.6 s (m=2) to 59 s (m=8).

This patch keeps MCCL for everything inside a node (EP All-Gather/ReduceScatter,
dense DP groups, P2P transport) and sends inter-node traffic over gloo:

* `_p2p_ops` / `_p2p_buf_ops` (megatron.core.pipeline_parallel.p2p_communication):
  staged copies through pinned host memory, gloo isend/irecv between the
  pipeline-neighbour global ranks, copy back to the device in wait().
* `torch.distributed.all_reduce / broadcast / all_gather` on a group whose ranks
  span more than one node, for tensors up to 1 MiB: the same staging through
  gloo. Larger cross-node collectives still go to MCCL (none are expected with
  untied embeddings and per-node DP/EP groups).

A single gloo group over all ranks is created right after init_process_group
(collective, same point on every rank). Ranks are grouped into nodes by
QWEN_RANKS_PER_NODE (default 8).
"""

import os
import time

import torch
import torch.distributed as dist
from megatron.core.pipeline_parallel import p2p_communication as _pc

_gloo = None
_ranks_per_node = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("QWEN_RANKS_PER_NODE", "8")))
_cross_node_cache = {}
_send_buf = {}
_recv_buf = {}
_pinned_ok = True


def _gloo_group():
    global _gloo
    if _gloo is None:
        _gloo = dist.new_group(list(range(dist.get_world_size())), backend="gloo")
    return _gloo


_stream_groups = None
_stream_split = os.environ.get("QWEN_GLOO_STREAM_GROUPS", "0") == "1"


def _build_stream_groups():
    """One 2-rank gloo group per (pipeline pair, direction); collective, call on every rank.

    torch's gloo backend numbers point-to-point messages from a single counter per process
    group that sends and receives share, so call k on one end must be the mirror of call k on
    the other. The interleaved schedule with overlap_p2p_comm breaks that: during warm-up the
    first stage sends vp*pp-rank*vp times before its first receive (7 for PP2xVP2) while the
    last stage receives 3 times before its first send, so at some k both sides are sending and
    both wait forever (r236: both nodes at 0% GPU in step 1). One group per direction gives
    each direction its own counter, and within a direction both ends post in schedule order.
    """
    global _stream_groups
    groups = {}
    world = dist.get_world_size()
    for a in range(world):
        b = a + _ranks_per_node
        if b >= world:
            continue
        for stream in ("fwd", "grad"):
            groups[(a, b, stream)] = dist.new_group([a, b], backend="gloo")
    _stream_groups = groups
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"QWEN_GLOO_STREAM_GROUPS active: {len(groups)} two-rank groups (fwd/grad per pipeline pair)", flush=True)


def _group_for(peer, stream):
    if not _stream_split:
        return _gloo_group()
    if _stream_groups is None:
        _build_stream_groups()
    me = dist.get_rank()
    group = _stream_groups.get((min(me, peer), max(me, peer), stream))
    return group if group is not None else _gloo_group()


def _cross_node(group):
    key = id(group)
    if key not in _cross_node_cache:
        try:
            ranks = dist.get_process_group_ranks(group)
        except Exception:
            ranks = list(range(dist.get_world_size()))
        _cross_node_cache[key] = len({r // _ranks_per_node for r in ranks}) > 1
    return _cross_node_cache[key]


def _host_like(tensor):
    # Pageable host memory on purpose: on this MUSA stack the CPU reads MUSA-pinned
    # memory at 6-124 MiB/s (probe_pinned_send), which throttled every userspace
    # transport (gloo, MCCL Socket, this TCP path) to ~1/15 of raw TCP. A pageable
    # buffer costs ~10 ms per 32 MiB D2H and then sends at ~2 GB/s.
    return torch.empty(tensor.shape, dtype=tensor.dtype)


def _host_buffer(cache, tensor):
    # Two buffers per shape, used round-robin, so a send and a receive of the same
    # shape can be in flight together; sequential use never overwrites in-flight data.
    key = (tuple(tensor.shape), tensor.dtype)
    pool = cache.setdefault(key, {"next": 0, "bufs": []})
    if len(pool["bufs"]) < 2:
        pool["bufs"].append(_host_like(tensor))
    buf = pool["bufs"][pool["next"] % 2]
    pool["next"] += 1
    return buf


_debug = os.environ.get("QWEN_GLOO_DEBUG", "0") == "1"
_rank = os.environ.get("RANK", "?")


def _dbg(msg):
    if _debug:
        print(f"[gloo-p2p r{_rank} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _StagedReq:
    def __init__(self, work, host, device_tensor, what):
        self.work = work
        self.host = host
        self.device_tensor = device_tensor
        self.what = what
        _dbg(f"posted {what}")

    def wait(self):
        t0 = time.perf_counter()
        self.work.wait()
        if self.device_tensor is not None:
            # Megatron allocates the receive tensor as a leaf with requires_grad=True;
            # batch_isend_irecv writes its storage without autograd, so do the same.
            with torch.no_grad():
                self.device_tensor.copy_(self.host)
        _dbg(f"done {self.what} wait={(time.perf_counter() - t0) * 1e3:.1f}ms")
        return self

    def is_completed(self):
        return self.work.is_completed()


def _staged_isend(tensor, dst, stream="fwd"):
    host = _host_buffer(_send_buf, tensor)
    host.copy_(tensor)
    return _StagedReq(dist.isend(host, dst, group=_group_for(dst, stream)), host, None,
                      f"isend {tuple(tensor.shape)} {tensor.dtype} {stream} -> rank {dst}")


def _staged_irecv(tensor, src, stream="fwd"):
    host = _host_buffer(_recv_buf, tensor)
    return _StagedReq(dist.irecv(host, src, group=_group_for(src, stream)), host, tensor,
                      f"irecv {tuple(tensor.shape)} {tensor.dtype} {stream} <- rank {src}")


def install_faulthandler():
    """Dump every thread's stack on SIGUSR1 (QWEN_FAULTHANDLER=1), for hangs in collectives."""
    if os.environ.get("QWEN_FAULTHANDLER", "0") != "1":
        return
    try:
        import faulthandler
        import signal

        rank = os.environ.get("RANK", "0")
        # One file per rank: a shared node log shreds the dump from 8 ranks into
        # unreadable fragments (r142).
        path = os.environ.get("QWEN_FAULTHANDLER_DIR", "/tmp") + f"/faulthandler.rank{rank}.log"
        handle = open(path, "w")
        faulthandler.register(signal.SIGUSR1, file=handle, all_threads=True)
        print(f"QWEN_FAULTHANDLER armed on SIGUSR1 -> {path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"QWEN_FAULTHANDLER not armed: {exc}", flush=True)

_impl_logged = False


def _log_impl_once():
    """Print, at the first p2p call, which implementation actually handles the pipeline traffic.

    "QWEN_GLOO_P2P active" is printed by install() under both transports, so it proves nothing;
    r234/r236/r238 were labelled gloo and ran on TCP. This line is the evidence to grep for."""
    global _impl_logged
    if _impl_logged:
        return
    _impl_logged = True
    if int(os.environ.get("RANK", "0")) in (0, _ranks_per_node):
        s, r = _staged_isend, _staged_irecv
        print(f"QWEN_P2P_IMPL rank {os.environ.get('RANK')}: isend={s.__module__}.{s.__name__} "
              f"irecv={r.__module__}.{r.__name__} dict={os.environ.get('QWEN_P2P_DICT', '0')} "
              f"stream_groups={_stream_split}", flush=True)


def _p2p_ops(*, tensor_send_prev, tensor_recv_prev, tensor_send_next, tensor_recv_next, group, prev_pipeline_rank, next_pipeline_rank):
    _log_impl_once()
    # Megatron 0.19's _communicate builds `reqs = []` when batch_p2p_comm is set and
    # `reqs = {}` otherwise, then requires the return value to have the same shape
    # (list -> extend, dict -> update). QWEN_P2P_DICT=1 selects the dict shape, which is
    # what --batch_p2p_comm false (and hence the interleaved schedule / --overlap_p2p_comm)
    # needs: {'prev': [...], 'next': [...]}.
    # Activations travel prev -> next, gradients next -> prev; the stream name only picks the
    # group (and so the tag counter) under QWEN_GLOO_STREAM_GROUPS=1, it changes nothing else.
    if os.environ.get("QWEN_P2P_DICT", "0") == "1":
        # --batch_p2p_comm false (interleaved virtual pipeline / --overlap_p2p_comm) makes
        # Megatron's _communicate build `reqs = {}` and `reqs.update(p2p_reqs)`, and the
        # interleaved schedule then pops handles by operation name:
        # recv_prev / send_next in the forward path, send_prev / recv_next in the backward path
        # (schedules.py:1584-2018). Each value must be a single object with .wait().
        # Built on its own: the earlier version also built the list-mode requests first and
        # dropped them, which posted every send and receive twice (double traffic, and a second
        # set of tag slots in the gloo counter).
        reqs = {}
        if tensor_send_next is not None:
            reqs["send_next"] = _staged_isend(tensor_send_next, next_pipeline_rank, "fwd")
        if tensor_recv_prev is not None:
            reqs["recv_prev"] = _staged_irecv(tensor_recv_prev, prev_pipeline_rank, "fwd")
        if tensor_send_prev is not None:
            reqs["send_prev"] = _staged_isend(tensor_send_prev, prev_pipeline_rank, "grad")
        if tensor_recv_next is not None:
            reqs["recv_next"] = _staged_irecv(tensor_recv_next, next_pipeline_rank, "grad")
        return reqs
    prev_reqs, next_reqs = [], []
    if tensor_send_prev is not None:
        prev_reqs.append(_staged_isend(tensor_send_prev, prev_pipeline_rank, "grad"))
    if tensor_recv_prev is not None:
        prev_reqs.append(_staged_irecv(tensor_recv_prev, prev_pipeline_rank, "fwd"))
    if tensor_send_next is not None:
        next_reqs.append(_staged_isend(tensor_send_next, next_pipeline_rank, "fwd"))
    if tensor_recv_next is not None:
        next_reqs.append(_staged_irecv(tensor_recv_next, next_pipeline_rank, "grad"))
    return prev_reqs + next_reqs


class _HandleSet:
    """One waitable handle covering the send/recv requests of one pipeline direction."""

    def __init__(self, reqs):
        self.reqs = [r for r in reqs if r is not None]

    def wait(self):
        for req in self.reqs:
            req.wait()

    def is_completed(self):
        return all(req.is_completed() if hasattr(req, "is_completed") else True for req in self.reqs)

    def __len__(self):
        return len(self.reqs)


def _ranks_of(group):
    try:
        return list(dist.get_process_group_ranks(group))
    except Exception:
        return list(range(dist.get_world_size()))


def _send(host, dst):
    dist.isend(host, dst, group=_gloo_group()).wait()


def _recv(host, src):
    dist.irecv(host, src, group=_gloo_group()).wait()


def _subgroup_all_reduce(host, ranks):
    """Sum across a subgroup's members via point-to-point on the global gloo group.

    The MCCL subgroup (e.g. the 4-rank pipeline group) spans nodes and its
    Socket transport is slow; a gloo *subgroup* cannot be created lazily
    (new_group is collective on every rank), so the reduction is done with
    sends/receives between the members only: everyone but the first rank sends
    to it, it sums and sends the result back.
    """
    me = dist.get_rank()
    root = ranks[0]
    if me == root:
        for src in ranks[1:]:
            buf = torch.empty_like(host)
            _recv(buf, src)
            host += buf
        for dst in ranks[1:]:
            _send(host, dst)
    else:
        _send(host, root)
        _recv(host, root)


def _subgroup_broadcast(host, ranks, src):
    me = dist.get_rank()
    if me == src:
        for dst in ranks:
            if dst != me:
                _send(host, dst)
    else:
        _recv(host, src)


def _staged_collective(kind):
    """all_reduce / broadcast on a cross-node MCCL *subgroup* for small device tensors.

    Only groups whose ranks form a pipeline chain (the 4-rank PP group) are
    redirected, over the persistent TCP peers of qwen_tcp_p2p; everything else
    (the full world, intra-node groups, other cross-node groups) stays on MCCL,
    whose Socket transport is adequate for scalars.
    """
    original = getattr(dist, kind)

    def wrapped(tensor, *args, **kwargs):
        import qwen_tcp_p2p as _tcp  # imported by sft_main before any collective runs
        group = kwargs.get("group", args[0] if args and not isinstance(args[0], dist.ReduceOp) else None)
        try:
            if group is None or group is dist.group.WORLD or tensor.device.type != "musa":
                return original(tensor, *args, **kwargs)
            ranks = _ranks_of(group)
            if tensor.numel() * tensor.element_size() > (1 << 20) or len({r // _ranks_per_node for r in ranks}) < 2:
                return original(tensor, *args, **kwargs)
            op = kwargs.get("op", next((a for a in args if isinstance(a, dist.ReduceOp)), dist.ReduceOp.SUM))
            if op not in (dist.ReduceOp.SUM, dist.ReduceOp.AVG) or not _tcp.is_chain(ranks, _ranks_per_node) or not _tcp._peers:
                return original(tensor, *args, **kwargs)
        except Exception:
            return original(tensor, *args, **kwargs)
        host = tensor.detach().to("cpu")
        _dbg(f"small {kind} numel={tensor.numel()} ranks={ranks} via tcp chain start")
        if kind == "all_reduce":
            _tcp.chain_all_reduce(host, ranks, _ranks_per_node)
            if op == dist.ReduceOp.AVG:
                host /= len(ranks)
        else:
            src = kwargs.get("src", next((a for a in args if isinstance(a, int)), ranks[0]))
            _tcp.chain_broadcast(host, ranks, src, _ranks_per_node)
        tensor.copy_(host)
        _dbg(f"small {kind} via tcp chain done")
        return None

    return wrapped


def install():
    global _pinned_ok
    if getattr(_pc, "_gloo_patched", False):
        return
    _pc._p2p_ops = _p2p_ops
    _pc._p2p_buf_ops = _p2p_ops
    # Megatron 0.19 selects _batched_p2p_ops at call time from the module globals
    # (p2p_communication.py:376). swift's own patch (_patch__batched_p2p_ops, run
    # during megatron init, i.e. after this install) replaces it with a wrapper
    # that drops the pipeline group (group=None -> the 32-rank world). Wrap that
    # patch so ours is applied right after it; torch.distributed.isend/irecv are
    # left untouched because torch's P2POp checks their identity.
    import swift.megatron.init as _swift_init
    original_swift_patch = _swift_init._patch__batched_p2p_ops

    def _patch_then_gloo():
        original_swift_patch()
        _pc._batched_p2p_ops = _p2p_ops
        if int(os.environ.get("RANK", "0")) == 0:
            print("QWEN_GLOO_P2P: pipeline _batched_p2p_ops re-pointed to gloo after swift's patch", flush=True)

    _swift_init._patch__batched_p2p_ops = _patch_then_gloo
    _pc._batched_p2p_ops = _p2p_ops
    for kind in ("all_reduce", "broadcast"):
        setattr(dist, kind, _staged_collective(kind))
    original_init = dist.init_process_group

    def init_process_group(*args, **kwargs):
        result = original_init(*args, **kwargs)
        _gloo_group()
        if _stream_split:
            _build_stream_groups()      # collective: every rank is here at the same point
        return result

    dist.init_process_group = init_process_group
    _pc._gloo_patched = True
    # QWEN_FAULTHANDLER=1 only ever exported the variable; nothing called this, so SIGUSR1
    # killed the workers with the default action (r236, exit 138) instead of dumping stacks.
    install_faulthandler()
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"QWEN_GLOO_P2P active: pipeline Send/Recv and <=1 MiB cross-node collectives via gloo ({_ranks_per_node} ranks/node)", flush=True)
