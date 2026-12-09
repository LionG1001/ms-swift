"""Route pipeline P2P and small cross-node collectives through alternate transports.

Gloo stages transfers through pageable host memory and copies received tensors
back to their device in wait(). Configured RoCE rails handle the batched
pipeline exchange. Intra-node collectives and larger cross-node tensor
collectives keep their original backend.

The Gloo group includes every rank and is created collectively after
init_process_group. QWEN_RANKS_PER_NODE defines the node boundaries.
"""

import os
import time
import torch
import torch.distributed as dist
from functools import partial
from megatron.core.pipeline_parallel import p2p_communication as _pc

if os.environ.get('QWEN_ROCE_RAILS'):
    from qwen_roce_p2p import exchange as _roce_exchange
else:
    _roce_exchange = None

_gloo = None
_ranks_per_node = int(os.environ.get('QWEN_RANKS_PER_NODE', os.environ.get('QWEN_RANKS_PER_NODE', '8')))
_cross_node_cache = {}
_send_buf = {}
_recv_buf = {}
_pinned_ok = True


def _gloo_group():
    global _gloo
    if _gloo is None:
        _gloo = dist.new_group(list(range(dist.get_world_size())), backend='gloo')
    return _gloo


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
    # Use pageable host buffers for the CPU reads performed by socket transports.
    return torch.empty(tensor.shape, dtype=tensor.dtype)


def _host_buffer(cache, tensor):
    # Two buffers per shape, used round-robin, so a send and a receive of the same
    # shape can be in flight together; sequential use never overwrites in-flight data.
    key = (tuple(tensor.shape), tensor.dtype)
    pool = cache.setdefault(key, {'next': 0, 'bufs': []})
    if len(pool['bufs']) < 2:
        pool['bufs'].append(_host_like(tensor))
    buf = pool['bufs'][pool['next'] % 2]
    pool['next'] += 1
    return buf


_debug = os.environ.get('QWEN_GLOO_DEBUG', '0') == '1'
_rank = os.environ.get('RANK', '?')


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


def _staged_isend(tensor, dst):
    host = _host_buffer(_send_buf, tensor)
    host.copy_(tensor)
    return _StagedReq(
        dist.isend(host, dst, group=_gloo_group()), host, None,
        f"isend {tuple(tensor.shape)} {tensor.dtype} -> rank {dst}")


def _staged_irecv(tensor, src):
    host = _host_buffer(_recv_buf, tensor)
    return _StagedReq(
        dist.irecv(host, src, group=_gloo_group()), host, tensor,
        f"irecv {tuple(tensor.shape)} {tensor.dtype} <- rank {src}")


def install_faulthandler():
    """Dump every thread's stack on SIGUSR1 (QWEN_FAULTHANDLER=1), for hangs in collectives."""
    if os.environ.get('QWEN_FAULTHANDLER', '0') != '1':
        return
    try:
        import faulthandler
        import signal

        rank = os.environ.get('RANK', '0')
        # One file per rank: a shared node log shreds the dump from 8 ranks into
        # unreadable fragments (r142).
        path = os.environ.get('QWEN_FAULTHANDLER_DIR', '/tmp') + f"/faulthandler.rank{rank}.log"
        handle = open(path, 'w')
        faulthandler.register(signal.SIGUSR1, file=handle, all_threads=True)
        print(f"QWEN_FAULTHANDLER armed on SIGUSR1 -> {path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"QWEN_FAULTHANDLER not armed: {exc}", flush=True)


def _p2p_ops(
    *,
    tensor_send_prev,
    tensor_recv_prev,
    tensor_send_next,
    tensor_recv_next,
    group,
    prev_pipeline_rank,
    next_pipeline_rank,
    named_handles=False,
):
    if _roce_exchange is not None and not named_handles:
        _roce_exchange(tensor_send_prev, tensor_recv_prev, tensor_send_next, tensor_recv_next)
        return []
    operations = {
        'send_prev': (_staged_isend, tensor_send_prev, prev_pipeline_rank),
        'recv_prev': (_staged_irecv, tensor_recv_prev, prev_pipeline_rank),
        'send_next': (_staged_isend, tensor_send_next, next_pipeline_rank),
        'recv_next': (_staged_irecv, tensor_recv_next, next_pipeline_rank),
    }
    # Megatron's non-batched schedule looks up individual work handles by name.
    if named_handles:
        reqs = {}
        for name in ('send_next', 'recv_prev', 'send_prev', 'recv_next'):
            submit, tensor, peer = operations[name]
            if tensor is not None:
                reqs[name] = submit(tensor, peer)
        return reqs
    return [submit(tensor, peer) for submit, tensor, peer in operations.values() if tensor is not None]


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
        group = kwargs.get('group', args[0] if args and not isinstance(args[0], dist.ReduceOp) else None)
        try:
            if group is None or group is dist.group.WORLD or tensor.device.type != 'musa':
                return original(tensor, *args, **kwargs)
            ranks = _ranks_of(group)
            if tensor.numel() * tensor.element_size() > (1 << 20) or len({r // _ranks_per_node for r in ranks}) < 2:
                return original(tensor, *args, **kwargs)
            op = kwargs.get('op', next((a for a in args if isinstance(a, dist.ReduceOp)), dist.ReduceOp.SUM))
            if op not in (dist.ReduceOp.SUM,
                          dist.ReduceOp.AVG) or not _tcp.is_chain(ranks, _ranks_per_node) or not _tcp._peers:
                return original(tensor, *args, **kwargs)
        except Exception:
            return original(tensor, *args, **kwargs)
        host = tensor.detach().to('cpu')
        _dbg(f"small {kind} numel={tensor.numel()} ranks={ranks} via tcp chain start")
        if kind == 'all_reduce':
            _tcp.chain_all_reduce(host, ranks, _ranks_per_node)
            if op == dist.ReduceOp.AVG:
                host /= len(ranks)
        else:
            src = kwargs.get('src', next((a for a in args if isinstance(a, int)), ranks[0]))
            _tcp.chain_broadcast(host, ranks, src, _ranks_per_node)
        tensor.copy_(host)
        _dbg(f"small {kind} via tcp chain done")
        return None

    return wrapped


def install():
    if os.environ.get('QWEN_GLOO_P2P', '1') != '1' or getattr(_pc, '_gloo_patched', False):
        return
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
        if int(os.environ.get('RANK', '0')) == 0:
            print("QWEN_GLOO_P2P: pipeline _batched_p2p_ops re-pointed to gloo after swift's patch", flush=True)

    _swift_init._patch__batched_p2p_ops = _patch_then_gloo
    _pc._batched_p2p_ops = _p2p_ops
    _pc._p2p_ops = partial(_p2p_ops, named_handles=True)
    for kind in ('all_reduce', 'broadcast'):
        setattr(dist, kind, _staged_collective(kind))
    original_init = dist.init_process_group

    def init_process_group(*args, **kwargs):
        result = original_init(*args, **kwargs)
        _gloo_group()
        return result

    dist.init_process_group = init_process_group
    _pc._gloo_patched = True
    if int(os.environ.get('RANK', '0')) == 0:
        print(
            f"QWEN_GLOO_P2P active: pipeline Send/Recv and <=1 MiB cross-node collectives via gloo "
            f"({_ranks_per_node} ranks/node)",
            flush=True)
