"""Eight local IPC paths, with a stream-ordered rank fence between phases."""

import ctypes as C
import os
import socket
import torch
import torch.distributed as dist


def check(code):
    if code:
        raise RuntimeError(f'EDP2 IPC returned {code}')


class Pair:

    def __init__(self, group, limit=256):
        self.lib = library = C.CDLL(os.environ['QWEN_EDP2_LIBRARY'])
        p, i = C.c_void_p, C.c_int
        for name, args in [
            ('create', [C.POINTER(p), i, i, p]),
            ('attach', [p, p]),
            ('transfer', [p, p, p, i, i, i, p]),
            ('detach', [p]),
            ('dispose', [p]),
        ]:
            f = getattr(library, name)
            f.argtypes = args
            f.restype = i
        library.handle_size.restype = C.c_size_t
        self.group = group
        self.rank = r = dist.get_rank(group)
        self.handle = p()
        self.dev = torch.device('musa', torch.musa.current_device())
        if r != self.dev.index or dist.get_world_size(group) != 8:
            raise RuntimeError('Need one local group')
        self.limit = limit
        self.fence = torch.zeros(1, dtype=torch.int32, device=self.dev)
        handle = C.create_string_buffer(library.handle_size())
        check(library.create(C.byref(self.handle), r, limit * 65536, handle))
        peers = [None] * 8
        dist.all_gather_object(peers, (socket.gethostname(), r, limit, handle.raw), group=group)
        if len(set(k[0] for k in peers)) != 1 or [(k[1], k[2]) for k in peers] != [(j, limit) for j in range(8)]:
            raise RuntimeError('Expected all IPC peers to share a host and layout')
        check(library.attach(self.handle, b''.join(k[3] for k in peers)))
        self.sync()

    def sync(self):
        dist.all_reduce(self.fence, group=self.group)

    def transfer(self, tensor, reduce, chunk=256, blocks=480):
        if not (tensor.device == self.dev and tensor.is_contiguous() and tensor.dtype == torch.bfloat16
                and tensor.numel() % 16 == 0 and 1 <= chunk <= self.limit):
            raise RuntimeError('Expected contiguous aligned BF16 pair buffer')
        a, b = tensor.view(-1).chunk(2)
        if bool(self.rank // 4) ^ bool(reduce):
            a, b = b, a
        self.move(a, b, reduce, chunk, blocks)

    def move(self, a, b, reduce, chunk, blocks):
        if a.numel() != b.numel() or a.numel() % 8:
            raise ValueError('shard length')
        src, dst = a.data_ptr(), b.data_ptr()
        stream = torch.musa.current_stream().musa_stream
        total = a.numel() // 8
        step = chunk * 65536
        for k in range(0, total, step):
            n = min(step, total - k)
            for phase in (0, 2 if reduce else 1):
                check(self.lib.transfer(self.handle, src + 16 * k, dst + 16 * k, n, phase, blocks, stream))
                self.sync()

    def close(self):
        torch.musa.synchronize()
        dist.barrier(group=self.group)
        check(self.lib.detach(self.handle))
        dist.barrier(group=self.group)
        check(self.lib.dispose(self.handle))
