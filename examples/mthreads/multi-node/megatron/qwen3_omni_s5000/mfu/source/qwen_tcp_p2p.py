"""Pipeline point-to-point over plain TCP sockets for the multi-node PP run (v2: streaming).

Measured on this cluster (probes in collect/probe_*): MCCL's RoCE transport crashes at
init with 8 ranks/node, its Socket transport and gloo crawl because the CPU reads MUSA
pinned memory at 6-124 MiB/s, while raw TCP over bond0 does 2.6 GB/s (400 GbE ports
4 GB/s). Megatron's non-interleaved 1F1B schedule also forces overlap_p2p_comm=False:
send_forward_recv_backward posts both and waits, and a blocking 32 MiB sendall stalls
until the receiver posts its receive (kernel socket buffers hold a few MB), so every
micro-batch paid the transfer (~100-150 ms for 8 ranks) on the critical path.

This module keeps MCCL inside the node and sends inter-node pipeline traffic over
persistent TCP connections between each rank and its prev/next-stage peers:

* data socket per direction, framed (8-byte length + body); the receiver thread
  pre-reads continuously into a ring of pageable host buffers, so the transfer
  runs as soon as the sender produces it; irecv() hands out the next ring slot
  and wait() only copies host -> device;
* isend() copies device -> pageable host ring (10 ms per 32 MiB) and returns; the
  sender thread writes header + body in the background; wait() is a no-op unless
  the ring is exhausted;
* a separate control socket per peer carries the small chain collectives
  (all_reduce / broadcast of the 4-rank PP group) with blocking framed I/O.

QWEN_P2P_TRANSPORT=tcp (default) selects this path; qwen_gloo_p2p.py keeps the
hook that re-points Megatron's _batched_p2p_ops/_p2p_ops after swift's own patch.
"""

import os
import queue
import socket
import struct
import threading
import time

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

import qwen_gloo_p2p as _g

_transport = os.environ.get("QWEN_P2P_TRANSPORT", "tcp")
_dbg = _g._dbg
_peers = {}  # peer global rank -> _Peer


def _pin_tcp_thread():
    # Helper threads stay off the main thread's cores (qwen_cpu_pin, QWEN_CPU_PIN=1).
    try:
        import qwen_cpu_pin
        cpus = qwen_cpu_pin.tcp_thread_cpus()
        if cpus:
            os.sched_setaffinity(0, cpus)
    except Exception:
        pass
_HEADER = struct.Struct("<Q")


def _set_sock_opts(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    except OSError:
        pass
    sock.settimeout(None)


def _read_exact(sock, view, nbytes):
    got = 0
    while got < nbytes:
        n = sock.recv_into(view[got:], nbytes - got)
        if n == 0:
            raise ConnectionError(f"connection closed after {got}/{nbytes} bytes")
        got += n


class _Peer:
    """Two data sockets (one per direction) and two control sockets with one pipeline peer.

    QWEN_TCP_ASYNC=1 (default) keeps the main thread off the staging path: the send
    thread does the device->host copy into the send ring itself (the pageable copy
    releases the GIL), and the receive thread lands every message in a device-side
    ring so the main thread only pays a fast device-to-device copy in wait_recv.
    Per micro-batch that used to block the bottleneck stage for ~30-40 ms."""

    def __init__(self, rank, send_sock, recv_sock, ctrl_send_sock, ctrl_recv_sock,
                 ring=None, dev_ring=None):
        ring = ring or int(os.environ.get("QWEN_TCP_RING", "4"))
        dev_ring = dev_ring or int(os.environ.get("QWEN_TCP_DEV_RING", "2"))
        self.rank = rank
        self.send_sock = send_sock
        self.recv_sock = recv_sock
        self.ctrl_send_sock = ctrl_send_sock
        self.ctrl_recv_sock = ctrl_recv_sock
        self.ring = ring
        self.async_mode = os.environ.get("QWEN_TCP_ASYNC", "1") == "1"
        self.dev = torch.musa.current_device()
        self.send_q = queue.Queue()
        self.send_slots = [None] * ring  # host buffers in flight to the sender thread
        self.send_free = queue.Queue()
        for i in range(ring):
            self.send_free.put(i)
        self.recv_slots = [None] * self.ring  # [buffer, nbytes, fills, device view] per slot
        self.recv_total = 0  # messages handed out by irecv(): message n lands in slot n % ring
        self.recv_errors = []
        self.recv_cond = threading.Condition()
        self.n_dev = dev_ring
        self.dev_ring = [None] * dev_ring
        self.dev_busy = [False] * dev_ring  # device slot not yet consumed by wait_recv
        self.dev_events = [None] * dev_ring  # event after the consumer's D2D copy of that slot
        threading.Thread(target=self._send_loop, name=f"tcp-p2p-send-{rank}", daemon=True).start()
        threading.Thread(target=self._recv_loop, name=f"tcp-p2p-recv-{rank}", daemon=True).start()

    # -- data plane -----------------------------------------------------------------
    def _send_loop(self):
        _pin_tcp_thread()
        torch.musa.set_device(self.dev)
        while True:
            item = self.send_q.get()
            idx = None
            try:
                nbytes = item[1]
                if self.async_mode:
                    tensor = item[0].detach()
                    idx = self.send_free.get()
                    buf = self.send_slots[idx]
                    if buf is None or len(buf) < nbytes:
                        buf = bytearray(max(nbytes, 1))
                        self.send_slots[idx] = buf
                    host = torch.frombuffer(memoryview(buf), dtype=tensor.dtype)[:tensor.numel()].view(tensor.shape)
                    host.copy_(tensor)  # pageable D2H, GIL released; overlaps the main thread
                else:
                    idx = item[0]
                    buf = self.send_slots[idx]
                self.send_sock.sendall(_HEADER.pack(nbytes))
                self.send_sock.sendall(memoryview(buf).cast("B")[:nbytes])
            except Exception as exc:
                _dbg(f"send to rank {self.rank} failed: {exc!r}")
            finally:
                if idx is not None:
                    self.send_free.put(idx)

    def _recv_loop(self):
        _pin_tcp_thread()
        torch.musa.set_device(self.dev)
        slot = 0
        hdr = bytearray(_HEADER.size)
        while True:
            try:
                _read_exact(self.recv_sock, memoryview(hdr), _HEADER.size)
                nbytes = _HEADER.unpack(hdr)[0]
                entry = self.recv_slots[slot]
                if entry is None:
                    entry = [bytearray(max(nbytes, 1)), nbytes, 0, None]
                    self.recv_slots[slot] = entry
                elif len(entry[0]) < nbytes:
                    entry[0] = bytearray(nbytes)
                entry[1] = nbytes
                _read_exact(self.recv_sock, memoryview(entry[0]), nbytes)
                if self.async_mode:
                    # Land on the GPU right away; wait for the main thread to release the slot.
                    # Release only means "the consumer's D2D copy is enqueued": its completion
                    # event is synchronised here, off the main thread, before the slot is reused.
                    dslot = slot % self.n_dev
                    with self.recv_cond:
                        while self.dev_busy[dslot] and not self.recv_errors:
                            self.recv_cond.wait(0.5)
                        self.dev_busy[dslot] = True
                    ev = self.dev_events[dslot]
                    if ev is not None:
                        ev.synchronize()
                    dev = self.dev_ring[dslot]
                    if dev is None or dev.numel() < nbytes:
                        dev = torch.empty(max(nbytes, 1), dtype=torch.uint8, device="musa")
                        self.dev_ring[dslot] = dev
                    host_u8 = torch.frombuffer(memoryview(entry[0]), dtype=torch.uint8)[:nbytes]
                    dev[:nbytes].copy_(host_u8)  # pageable H2D on this thread; stream-ordered
                    entry[3] = (dslot, dev[:nbytes], None)  # the consumer records an event after its D2D copy
            except Exception as exc:
                _dbg(f"recv from rank {self.rank} failed: {exc!r}")
                with self.recv_cond:
                    self.recv_errors.append(exc)
                    self.recv_cond.notify_all()
                return
            with self.recv_cond:
                entry[2] += 1
                self.recv_cond.notify_all()
            slot = (slot + 1) % self.ring

    def post_send(self, host, nbytes):
        """Stage a host tensor for sending; returns once it is in the send ring."""
        idx = self.send_free.get()
        buf = self.send_slots[idx]
        if buf is None or len(buf) < nbytes:
            buf = bytearray(max(nbytes, 1))
            self.send_slots[idx] = buf
        memoryview(buf)[:nbytes] = memoryview(host.numpy()).cast("B")[:nbytes]
        self.send_q.put((idx, nbytes))

    def post_send_tensor(self, tensor):
        """Queue a device tensor; the send thread stages and sends it."""
        self.send_q.put((tensor, tensor.numel() * tensor.element_size()))

    def post_recv(self):
        """Reserve the receive slot of the next message in stream order; returns (entry, expected fills)."""
        n = self.recv_total
        self.recv_total = n + 1
        slot = n % self.ring
        entry = self.recv_slots[slot]
        if entry is None:
            entry = [bytearray(1), 0, 0, None]
            self.recv_slots[slot] = entry
        return entry, n // self.ring + 1

    def wait_recv(self, entry, expected, tensor):
        with self.recv_cond:
            while entry[2] < expected and not self.recv_errors:
                self.recv_cond.wait(1.0)
            if self.recv_errors:
                raise RuntimeError(f"pipeline receive from rank {self.rank} failed: {self.recv_errors[0]!r}")
            nbytes = entry[1]
            landed = entry[3] if self.async_mode else None
        with torch.no_grad():
            if landed is not None:
                dslot, dev, _ = landed
                tensor.view(torch.uint8).reshape(-1).copy_(dev)
                ev = torch.musa.Event()
                ev.record()  # the D2D copy above is enqueued, not done: the slot is released
                with self.recv_cond:  # only after the reader thread has seen this event
                    self.dev_events[dslot] = ev
                    self.dev_busy[dslot] = False
                    self.recv_cond.notify_all()
            else:
                host = torch.frombuffer(memoryview(entry[0])[:nbytes], dtype=tensor.dtype).view(tensor.shape)
                tensor.copy_(host)

    # -- control plane (small collectives) ------------------------------------------
    def ctrl_send(self, host, nbytes):
        self.ctrl_send_sock.sendall(_HEADER.pack(nbytes) + memoryview(host.numpy()).cast("B")[:nbytes])

    def ctrl_recv(self, host, nbytes):
        hdr = bytearray(_HEADER.size)
        _read_exact(self.ctrl_recv_sock, memoryview(hdr), _HEADER.size)
        n = _HEADER.unpack(hdr)[0]
        if n != nbytes:
            raise RuntimeError(f"control message size {n} != {nbytes}")
        _read_exact(self.ctrl_recv_sock, memoryview(host.numpy()).cast("B"), nbytes)


def _local_ip(master_addr):
    """Address for the pipeline sockets: the interface reaching MASTER_ADDR (bond0 by default),
    or the interface named by QWEN_TCP_IFNAME (e.g. a 400 GbE port on the same subnet)."""
    ifname = os.environ.get("QWEN_TCP_IFNAME", "")
    if ifname:
        import fcntl
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        packed = struct.pack("256s", ifname[:15].encode())
        try:
            return socket.inet_ntoa(fcntl.ioctl(probe.fileno(), 0x8915, packed)[20:24])  # SIOCGIFADDR
        finally:
            probe.close()
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((master_addr, 9))
        return probe.getsockname()[0]
    finally:
        probe.close()


def _connect(peer_ip, peer_port, deadline_s=240):
    deadline = time.time() + deadline_s
    while True:
        try:
            sock = socket.create_connection((peer_ip, int(peer_port)), timeout=10)
            sock.settimeout(None)
            return sock
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.05)


def _peers_of(rank, world, stride):
    return [p for p in (rank - stride, rank + stride) if 0 <= p < world]


def setup_tcp_mesh():
    """Connect every rank to its prev/next pipeline peer (2 data + 2 control sockets). Collective.

    One listening port per peer: rank r listens on base_r + k for its k-th peer, and
    when r connects to peer p it uses base_p + (index of r in p's peer list), so every
    listener serves exactly one peer and accepted sockets never have to be matched by
    source address (that matching failed intermittently for the last ranks)."""
    global _peers
    if _peers:
        return _peers
    rank, world = dist.get_rank(), dist.get_world_size()
    stride = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
    local_rank = int(os.environ.get("LOCAL_RANK", rank % stride))
    master_addr = os.environ["MASTER_ADDR"]
    base_port = int(os.environ.get("MASTER_PORT", "29500")) + 200 + local_rank
    ip = _local_ip(master_addr)
    store = c10d._get_default_store()
    store.set(f"qwen_tcp_p2p_addr_{rank}", f"{ip}:{base_port}".encode())
    dist.barrier(group=_g._gloo_group())
    peers = _peers_of(rank, world, stride)
    listeners = []  # (peer rank, listener socket, queue)
    accepted = {}

    def accept_loop(peer, sock, q):
        # Never let the accept thread die: with hundreds of MCCL Socket connections per
        # rank the fd limit can be hit (accept -> EMFILE), and a dead accept loop leaves
        # the peer's connects succeeding in the kernel backlog while q.get() times out.
        errors = 0
        while True:
            try:
                conn, addr = sock.accept()
            except OSError as exc:
                errors += 1
                if errors in (1, 10, 100):
                    _dbg(f"accept for peer {peer} failed ({exc!r}); retrying")
                time.sleep(0.05 if errors < 100 else 0.5)
                continue
            errors = 0
            try:
                _set_sock_opts(conn)
                q.put(conn)
                _dbg(f"accepted connection from {addr[0]} for peer {peer}")
            except Exception as exc:
                _dbg(f"accept handling for peer {peer} failed: {exc!r}")

    for k, peer in enumerate(peers):
        lst = socket.socket()
        lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lst.bind((ip, base_port + k))
        lst.listen(16)
        q = queue.Queue()
        accepted[peer] = q
        threading.Thread(target=accept_loop, args=(peer, lst, q), name=f"tcp-p2p-accept-{peer}", daemon=True).start()
        listeners.append((peer, lst, q))
    for peer in peers:
        peer_ip, peer_base = store.get(f"qwen_tcp_p2p_addr_{peer}").decode().split(":")
        port = int(peer_base) + _peers_of(peer, world, stride).index(rank)
        q = accepted[peer]
        # Each side connects data-then-control to the peer's dedicated listener; the two
        # connections land in that listener's queue in order. A missing connection is
        # retried on a fresh port (both sides time out together and move to the next
        # offset): the symptom seen in r40-r42 was a peer connect completing at the TCP
        # level while this side's accept() never returned, for one or two ranks per run.
        data_recv = None
        for attempt in range(3):
            offset = 100 * attempt
            if attempt:
                _dbg(f"mesh retry {attempt}: rebuilding listeners on port+{offset} for peer {peer}")
                for lst_peer, lst, _ in listeners:
                    if lst_peer == peer:
                        lst.close()
                lst = socket.socket()
                lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                lst.bind((ip, base_port + peers.index(peer) + offset))
                lst.listen(16)
                for i, (lp, _, _) in enumerate(listeners):
                    if lp == peer:
                        listeners[i] = (peer, lst, q)
                threading.Thread(target=accept_loop, args=(peer, lst, q), name=f"tcp-p2p-accept-{peer}-{attempt}", daemon=True).start()
                # No barrier here: only the ranks that timed out take this path, and the peer's
                # own retry connect waits for this listener through _connect's 240 s loop.
            data_send = _connect(peer_ip, port + offset)
            try:
                data_recv = q.get(timeout=180 if attempt < 2 else 240)
                break
            except queue.Empty:
                data_send.close()
                _dbg(f"mesh timeout (attempt {attempt}): no data connection from peer {peer} on {ip}:{base_port + peers.index(peer) + offset}")
                if attempt == 2:
                    raise
        ctrl_send = _connect(peer_ip, port + offset)
        try:
            ctrl_recv = q.get(timeout=240)
        except queue.Empty:
            _dbg(f"mesh timeout: no control connection from peer {peer}")
            raise
        for s in (data_send, data_recv, ctrl_send, ctrl_recv):
            _set_sock_opts(s)
        _peers[peer] = _Peer(peer, data_send, data_recv, ctrl_send, ctrl_recv)
    _dbg(f"tcp mesh ready: {sorted(_peers)} from {ip}:{base_port}(+{len(peers) - 1})")
    return _peers


class _TcpReq:
    def __init__(self, done, device_tensor, what):
        self.done = done
        self.device_tensor = device_tensor
        self.what = what
        _dbg(f"posted {what}")

    def wait(self):
        t0 = time.perf_counter()
        self.done()
        _dbg(f"done {self.what} wait={(time.perf_counter() - t0) * 1e3:.1f}ms")
        return self

    def is_completed(self):
        return True


def tcp_isend(tensor, dst):
    peer = _peers[dst]
    if peer.async_mode:
        # Clone on the GPU first (stream-ordered, ~0.1 ms for 32 MiB): the caller's wait()
        # returns immediately and the caller's tensor may be reused or overwritten while the
        # send thread is still staging it (NaN gradients in r64). The clone is owned by the
        # send queue until the staging copy has consumed it.
        peer.post_send_tensor(tensor.detach().clone())
        return _TcpReq(lambda: None, None, f"tcp isend (async) {tuple(tensor.shape)} {tensor.dtype} -> rank {dst}")
    host = _g._host_buffer(_g._send_buf, tensor)
    host.copy_(tensor)
    peer.post_send(host.view(torch.uint8).reshape(-1), tensor.numel() * tensor.element_size())
    return _TcpReq(lambda: None, None, f"tcp isend {tuple(tensor.shape)} {tensor.dtype} -> rank {dst}")


def tcp_irecv(tensor, src):
    peer = _peers[src]
    entry, expected = peer.post_recv()
    return _TcpReq(lambda: peer.wait_recv(entry, expected, tensor), tensor, f"tcp irecv {tuple(tensor.shape)} {tensor.dtype} <- rank {src}")


def is_chain(ranks, stride):
    """True when the ranks ascend along the pipeline (each consecutive pair is r, r+stride)."""
    ranks = sorted(ranks)
    return len(ranks) >= 2 and all(b - a == stride for a, b in zip(ranks, ranks[1:]))


def chain_all_reduce(host, ranks, stride):
    """Sum a small host tensor across a pipeline-chain group: partial sums travel
    forward to the end of the chain, the total travels back (control sockets)."""
    me = dist.get_rank()
    ranks = sorted(ranks)
    i = ranks.index(me)
    nbytes = host.numel() * host.element_size()
    mine = host.clone()
    if i > 0:
        _peers[me - stride].ctrl_recv(host, nbytes)
        host += mine
    else:
        host.copy_(mine)
    if i < len(ranks) - 1:
        _peers[me + stride].ctrl_send(host, nbytes)
        _peers[me + stride].ctrl_recv(host, nbytes)
    if i > 0:
        _peers[me - stride].ctrl_send(host, nbytes)


def chain_broadcast(host, ranks, src, stride):
    """Broadcast a small host tensor from src along a pipeline-chain group (control sockets)."""
    me = dist.get_rank()
    ranks = sorted(ranks)
    i, s = ranks.index(me), ranks.index(src)
    nbytes = host.numel() * host.element_size()
    if i > s:
        _peers[me - stride].ctrl_recv(host, nbytes)
        if i + 1 < len(ranks):
            _peers[me + stride].ctrl_send(host, nbytes)
    elif i < s:
        _peers[me + stride].ctrl_recv(host, nbytes)
        if i - 1 >= 0:
            _peers[me - stride].ctrl_send(host, nbytes)
    else:
        if s + 1 < len(ranks):
            _peers[me + stride].ctrl_send(host, nbytes)
        if s - 1 >= 0:
            _peers[me - stride].ctrl_send(host, nbytes)


def install():
    if _transport != "tcp":
        return
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = hard if hard != resource.RLIM_INFINITY else 65535
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            _dbg(f"RLIMIT_NOFILE raised {soft} -> {target}")
    except Exception as exc:
        _dbg(f"RLIMIT_NOFILE not changed: {exc!r}")
    _g._staged_isend = tcp_isend
    _g._staged_irecv = tcp_irecv
    original_init = dist.init_process_group

    def init_process_group(*args, **kwargs):
        result = original_init(*args, **kwargs)
        setup_tcp_mesh()
        return result

    dist.init_process_group = init_process_group
    if int(os.environ.get("RANK", "0")) == 0:
        print("QWEN_TCP_P2P v2 active: streaming framed TCP sockets (pre-reading receiver, background sender)", flush=True)
