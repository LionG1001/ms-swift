"""Use an independent two-rank RoCE communicator for each fixed-shape PP2 lane."""

import atexit
import os
import socket
import subprocess
import sys
from contextlib import nullcontext
from datetime import timedelta
from multiprocessing.connection import Connection
from pathlib import Path

_ELEMENTS_PER_SAMPLE = 8192 * 2048
_lane = None


def _read(connection, timeout):
    if not connection.poll(timeout):
        raise TimeoutError('PP2 RoCE worker has not responded')
    return connection.recv()


def _worker(connection, device, rank, address, capacity):
    import torch
    import torch.distributed as dist
    import torch.multiprocessing  # noqa: F401
    import torch_musa  # noqa: F401

    torch.musa.set_device(device)
    dist.init_process_group(
        'mccl',
        init_method=address,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    send = torch.empty(capacity, dtype=torch.bfloat16, device=f"musa:{device}")
    recv = torch.empty_like(send)
    connection.send((send, recv))
    peer = 1 - rank
    while sizes := connection.recv():
        send_elements, recv_elements = sizes
        ops = []
        if send_elements:
            ops.append(dist.P2POp(dist.isend, send[:send_elements], peer))
        if recv_elements:
            ops.append(dist.P2POp(dist.irecv, recv[:recv_elements], peer))
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        torch.musa.synchronize()
        connection.send(True)
    dist.destroy_process_group()
    connection.close()


class _Lane:

    def __init__(self, rails, port, rank, local_rank):
        import torch
        import torch.multiprocessing  # noqa: F401

        hca, interface = rails[local_rank].split('@')
        worker_env = dict(os.environ)
        worker_env['TORCHELASTIC_USE_AGENT_STORE'] = 'False'
        # Only the worker exports these dedicated IPC buffers.
        worker_env['PYTORCH_MUSA_ALLOC_CONF'] = 'expandable_segments:False'
        worker_env['MCCL_IB_ROCE_VERSION_NUM'] = '2'
        worker_env['MCCL_DEBUG'] = 'INFO'
        worker_env['MCCL_DEBUG_SUBSYS'] = 'INIT,NET'
        bootstrap = os.environ.get('QWEN_ROCE_BOOTSTRAP_IFNAME') or interface
        for prefix in ('MCCL', 'NCCL'):
            worker_env[f"{prefix}_NET"] = 'IB'
            worker_env[f"{prefix}_IB_HCA"] = f"={hca}:1"
            worker_env[f"{prefix}_SOCKET_IFNAME"] = bootstrap
            worker_env[f"{prefix}_IB_DISABLE"] = '0'
            worker_env[f"{prefix}_IB_GID_INDEX"] = '3'

        capacity = _ELEMENTS_PER_SAMPLE * int(os.environ.get('MICRO_BATCH', '1'))
        host, child = socket.socketpair()
        self.control = Connection(host.detach())
        worker_rank = rank // len(rails)
        address = f"tcp://{os.environ['MASTER_ADDR']}:{port + local_rank}"
        with child:
            fd = child.fileno()
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(fd),
                    str(local_rank),
                    str(worker_rank), address,
                    str(capacity)
                ],
                env=worker_env,
                pass_fds=(fd, ),
            )
        try:
            self.send, self.recv = _read(self.control, 120)
        except BaseException:
            self.close()
            raise
        self.torch = torch
        self.mark = torch.profiler.record_function if os.environ.get('S5000_PROFILE') == '1' else nullcontext
        print(f"QWEN_ROCE_P2P rank={rank} hca={hca} ifname={interface} ready", flush=True)
        atexit.register(self.close)

    def exchange(self, send, recv):
        torch = self.torch
        for tensor in (send, recv):
            if tensor is not None and (tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                                       or tensor.numel() > self.send.numel() or tensor.device != self.send.device):
                raise ValueError('PP2 RoCE expects contiguous BF16 PP activations on this GPU')
        send_elements = send.numel() if send is not None else 0
        recv_elements = recv.numel() if recv is not None else 0
        stream = torch.musa.current_stream()
        if send_elements:
            with self.mark('QWEN_ROCE_SEND_STAGE'), torch.no_grad():
                self.send[:send_elements].copy_(send.view(-1), non_blocking=True)
                stream.synchronize()
        with self.mark('QWEN_ROCE_WAIT_TRANSFER'):
            self.control.send((send_elements, recv_elements))
            if _read(self.control, 60) is not True:
                raise RuntimeError('PP2 RoCE worker failed to acknowledge transfer')
        if recv_elements:
            with self.mark('QWEN_ROCE_RECV_STAGE'), torch.no_grad():
                recv.view(-1).copy_(self.recv[:recv_elements], non_blocking=True)
                stream.synchronize()

    def close(self):
        self.send = self.recv = None
        if self.process.poll() is None:
            try:
                self.control.send(None)
                self.process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.control.close()


def exchange(tensor_send_prev, tensor_recv_prev, tensor_send_next, tensor_recv_next):
    global _lane
    if tensor_send_prev is not None and tensor_send_next is not None:
        raise ValueError('PP2 RoCE supports only one send peer per rank')
    if tensor_recv_prev is not None and tensor_recv_next is not None:
        raise ValueError('PP2 RoCE supports only one receive peer per rank')
    send = tensor_send_prev if tensor_send_prev is not None else tensor_send_next
    recv = tensor_recv_prev if tensor_recv_prev is not None else tensor_recv_next
    if send is None and recv is None:
        return
    if _lane is None:
        rails = os.environ['QWEN_ROCE_RAILS'].split(',')
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        if int(os.environ['WORLD_SIZE']) != 2 * len(rails) or rank % len(rails) != local_rank:
            raise ValueError('PP2 RoCE requires two nodes with one rail per local GPU rank')
        port = int(os.environ['MASTER_PORT']) + 300
        _lane = _Lane(rails, port, rank, local_rank)
    _lane.exchange(send, recv)


def _batched_p2p_ops(
    *,
    tensor_send_prev,
    tensor_recv_prev,
    tensor_send_next,
    tensor_recv_next,
    group,
    prev_pipeline_rank,
    next_pipeline_rank,
):
    exchange(tensor_send_prev, tensor_recv_prev, tensor_send_next, tensor_recv_next)
    return []


def _unbatched_p2p_ops(**kwargs):
    raise RuntimeError('This PP2 recipe requires Megatron batch_p2p_comm with overlap_p2p_comm disabled')


def install():
    from megatron.core.pipeline_parallel import p2p_communication

    import swift.megatron.init as swift_init

    if getattr(p2p_communication, '_omni_pp2_installed', False):
        return
    original_swift_patch = swift_init._patch__batched_p2p_ops

    def patch_batched_p2p():
        # Swift replaces this hook during initialization to use the world group.
        original_swift_patch()
        p2p_communication._batched_p2p_ops = _batched_p2p_ops

    swift_init._patch__batched_p2p_ops = patch_batched_p2p
    p2p_communication._batched_p2p_ops = _batched_p2p_ops
    p2p_communication._p2p_buf_ops = _batched_p2p_ops
    p2p_communication._p2p_ops = _unbatched_p2p_ops
    p2p_communication._omni_pp2_installed = True
    if os.environ.get('RANK', '0') == '0':
        print('QWEN_PP2: batched tensors via MCCL RoCE', flush=True)


if __name__ == '__main__':
    fd, lane, rank, address, capacity = sys.argv[1:]
    _worker(Connection(int(fd)), int(lane), int(rank), address, int(capacity))
