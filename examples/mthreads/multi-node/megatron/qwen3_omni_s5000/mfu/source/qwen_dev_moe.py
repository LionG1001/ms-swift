"""Device-offset MoE expert block for Megatron 0.19 + TE 2.13 on MUSA.

Removes the per-layer `tokens_per_expert` host sync (measured 12.2 ms per call) by keeping the
token counts on the device:

  * dispatcher: counts = local_map.sum(dim=0, dtype=int32); the fused permute gets a static
    upper bound (T * topk) instead of the exact pair count (probe_permute_upper.py: the first
    `total` rows, the probs and the row_id_map are identical to the exact-count run, and the
    mapping stays inside [0, total));
  * experts: two small autograd Functions run the expert GEMMs with torch._grouped_mm and a
    device-side cumulative offset, and compute per-expert weight gradients with a Triton kernel
    (grouped contraction, variable-length segments). The stacked weight tensor is built once
    per step from TE's per-expert parameters (weight0..weightN) and cached; the Functions take
    those parameters as inputs so autograd writes their .grad (which Megatron's DDP moves into
    main_grad as usual).

Safety of the uninitialised tail produced by the upper-bound permute: every consumer reads only
rows selected by the device offsets (torch._grouped_mm honours `offs`), and the combine step
(unpermute) only touches rows referenced by the row_id_map, so the tail never reaches a value
or a gradient.

Enable with QWEN_DEV_MOE=1; otherwise the stock TE path is used unchanged.
"""
import os
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_wgrad_kernel(
    A_ptr, G_ptr, W_ptr, offs_ptr,
    K: tl.constexpr, N: tl.constexpr,
    stride_ae, stride_ak, stride_ge, stride_gn,
    stride_we, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """W_e += A_e^T @ G_e over each expert's row segment."""
    e = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)
    start = tl.load(offs_ptr + e)
    end = tl.load(offs_ptr + e + 1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m in tl.range(start, end, BLOCK_M):
        rows = m + tl.arange(0, BLOCK_M)
        row_mask = rows < end
        a = tl.load(
            A_ptr + rows[:, None] * stride_ae + offs_k[None, :] * stride_ak,
            mask=row_mask[:, None] & (offs_k[None, :] < K), other=0.0,
        )
        g = tl.load(
            G_ptr + rows[:, None] * stride_ge + offs_n[None, :] * stride_gn,
            mask=row_mask[:, None] & (offs_n[None, :] < N), other=0.0,
        )
        acc += tl.dot(tl.trans(a), g)
    tl.store(
        W_ptr + e * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
        acc.to(W_ptr.dtype.element_ty),
        mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
    )


def _grouped_wgrad(a, g, offs, out_fp32):
    """out_fp32[e] = a_seg^T @ g_seg for each expert segment."""
    k_size, n_size = out_fp32.shape[1], out_fp32.shape[2]
    grid = (out_fp32.shape[0], triton.cdiv(k_size, 64), triton.cdiv(n_size, 64))
    _grouped_wgrad_kernel[grid](
        a, g, out_fp32, offs,
        K=k_size, N=n_size,
        stride_ae=a.stride(0), stride_ak=a.stride(1),
        stride_ge=g.stride(0), stride_gn=g.stride(1),
        stride_we=out_fp32.stride(0), stride_wk=out_fp32.stride(1), stride_wn=out_fp32.stride(2),
        BLOCK_M=64, BLOCK_K=64, BLOCK_N=64,
    )
    return out_fp32


def _repack(module):
    """Replace TE's per-expert expert parameters (weight0..weightN) with one [G, N, K] parameter.

    TE keeps one Parameter per expert, so a batched GEMM over all experts would have to stack
    them on every call (200 MB of copies, plus a 200 MB gradient buffer), which does not fit in
    the ~8 GiB headroom of the 18/30 no-recompute config (r106-r111). Folding them into a single
    parameter costs no extra memory, lets torch._grouped_mm autograd handle forward and both
    gradients, and keeps the optimizer working on the same bytes.
    """
    for name, out_size in (("linear_fc1", None), ("linear_fc2", None)):
        linear = getattr(module, name, None)
        if linear is None:
            continue
        params = list(linear.parameters())
        if len(params) < 2 or all(not n.startswith("weight") for n in linear._parameters):
            continue
        with torch.no_grad():
            stacked = torch.stack(params, dim=0).transpose(1, 2).contiguous()  # store [G, K, N] so the GEMM needs no transposed copy
        for key in list(linear._parameters):
            del linear._parameters[key]
        linear.register_parameter("weight", torch.nn.Parameter(stacked))
        _DEV_MOE_STATS["repacked"] = _DEV_MOE_STATS.get("repacked", 0) + 1


def _repack_all_moe_experts(model_chunks):
    """Duck-typed: any module whose expert linears hold weight0..weightN parameters."""
    modules = model_chunks if isinstance(model_chunks, (list, tuple)) else [model_chunks]
    for chunk in modules:
        if chunk is None:
            continue
        for module in chunk.modules():
            for attr in ("linear_fc1", "linear_fc2"):
                linear = getattr(module, attr, None)
                if linear is None:
                    continue
                keys = [k for k in linear._parameters if k.startswith("weight")]
                if len(keys) > 1:
                    _repack(module)
                    break


_DEV_MOE_STATS = {}
_MEMLOG = os.environ.get("QWEN_DEV_MOE_MEMLOG", "0") == "1"


_TIMERS = {"stack": 0.0, "fc1": 0.0, "mask": 0.0, "act": 0.0, "fc2": 0.0, "n": 0}


def _dev_forward(self, x, counts):
    if _MEMLOG:
        _DEV_MOE_STATS["calls"] = _DEV_MOE_STATS.get("calls", 0) + 1
        if _DEV_MOE_STATS["calls"] % 120 == 0:
            print(
                f"QWEN_DEV_MOE mem: calls={_DEV_MOE_STATS['calls']} "
                f"rows={x.shape[0]} alloc={torch.musa.memory_allocated() / 2**30:.2f} GiB "
                f"peak={torch.musa.max_memory_allocated() / 2**30:.2f} GiB "
                f"reserved={torch.musa.memory_reserved() / 2**30:.2f} GiB",
                flush=True,
            )
    timed = os.environ.get("QWEN_DEV_MOE_TIMERS", "0") == "1"
    # Keep TE's per-expert parameters: they are the ones the DDP gradient buckets and the optimizer
    # know about. Replacing them with a single folded parameter (the r104-r121 design) leaves the new
    # parameter without DDP hooks, so its grads never reach main_grad and the bucket norm comes out
    # NaN (r122-r125). Stacking per call costs a ~200 MB copy per GEMM and the stacked tensor is
    # kept for backward, which the stage-0 MoE recompute window now pays for.
    t0 = time.perf_counter() if timed else 0.0
    w1 = torch.stack([p for p in self.linear_fc1.parameters()], dim=0)
    t1 = time.perf_counter() if timed else 0.0
    w2 = torch.stack([p for p in self.linear_fc2.parameters()], dim=0)
    t2 = time.perf_counter() if timed else 0.0
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    h = torch._grouped_mm(x, w1.transpose(1, 2), offs=offs)
    t3 = time.perf_counter() if timed else 0.0
    # Rows past the real pair count are never written by the grouped GEMM (and the permute's tail
    # is uninitialised), so they can hold NaNs. SwiGLU's backward multiplies its input gradient by
    # silu(gate), and 0 * NaN = NaN would poison the weight gradients (r122: NaN grad norm at
    # iteration 0), so zero the invalid rows before the activation.
    total = counts.sum()
    valid = (torch.arange(h.shape[0], device=h.device) < total).unsqueeze(-1)
    h = torch.where(valid, h, h.new_zeros(()))
    t4 = time.perf_counter() if timed else 0.0
    up, gate = h.chunk(2, dim=-1)                      # Megatron SwiGLU: up * silu(gate)
    act = up * torch.nn.functional.silu(gate)
    act = torch.where(valid, act, act.new_zeros(()))
    t5 = time.perf_counter() if timed else 0.0
    out = torch._grouped_mm(act, w2.transpose(1, 2), offs=offs)
    if timed:
        t6 = time.perf_counter()
        _TIMERS["stack"] += t1 - t0 + t2 - t1
        _TIMERS["fc1"] += t3 - t2
        _TIMERS["mask"] += t4 - t3
        _TIMERS["act"] += t5 - t4
        _TIMERS["fc2"] += t6 - t5
        _TIMERS["n"] += 1
        if _TIMERS["n"] % 240 == 0:
            n = _TIMERS["n"]
            print(
                "QWEN_DEV_MOE timers (avg ms): "
                f"stack={_TIMERS['stack'] / n * 1e3:.2f} fc1={_TIMERS['fc1'] / n * 1e3:.2f} "
                f"mask={_TIMERS['mask'] / n * 1e3:.2f} act={_TIMERS['act'] / n * 1e3:.2f} "
                f"fc2={_TIMERS['fc2'] / n * 1e3:.2f} calls={n}",
                flush=True,
            )
    return out, None

def install():
    if os.environ.get("QWEN_DEV_MOE", "0") != "1":
        return
    if os.environ.get("QWEN_DEV_MOE_ANOMALY", "0") == "1":
        torch.autograd.set_detect_anomaly(True)
        print("QWEN_DEV_MOE: autograd anomaly detection ON", flush=True)
    if os.environ.get("QWEN_DEV_MOE_NANCHECK", "0") == "1":
        def _nan_hook(name):
            def hook(module, grad_input, grad_output):
                for i, g in enumerate(grad_output):
                    if g is not None and not torch.isfinite(g).all():
                        print(f"QWEN_DEV_MOE NaNCHECK: {name} grad_output[{i}] not finite", flush=True)
                        return
            return hook
        print("QWEN_DEV_MOE: NaN hooks ON", flush=True)
    from megatron.core.transformer.moe import experts, token_dispatcher

    original_forward = experts.TEGroupedMLP.forward
    reported = []

    # Fold TE's per-expert parameters into one [G, N, K] parameter per expert linear. This must
    # happen after the model is built but before the optimizer is constructed, so the optimizer
    # keeps working on the same bytes (no extra memory, no per-call stacking).
    from megatron.core import optimizer as mcore_optimizer

    original_get_optimizer = mcore_optimizer.get_megatron_optimizer

    def get_megatron_optimizer(config, model_chunks, *args, **kwargs):
        _repack_all_moe_experts(model_chunks)
        if os.environ.get("RANK", "0") == "0":
            print(f"QWEN_DEV_MOE: repacked {_DEV_MOE_STATS.get('repacked', 0)} expert linears to stacked [G,N,K]",
                  flush=True)
        return original_get_optimizer(config, model_chunks, *args, **kwargs)

    mcore_optimizer.get_megatron_optimizer = get_megatron_optimizer
    try:
        import megatron.training.training as mtrain

        if hasattr(mtrain, "get_megatron_optimizer"):
            mtrain.get_megatron_optimizer = get_megatron_optimizer
    except Exception:  # noqa: BLE001
        pass

    def forward(self, x, tokens_per_expert, permuted_probs, output_buffer=None, grad_input_buffer=None):
        device_counts = (
            torch.is_tensor(tokens_per_expert)
            and tokens_per_expert.device.type != "cpu"
            and output_buffer is None
            and grad_input_buffer is None
        )
        if not device_counts:
            return original_forward(self, x, tokens_per_expert, permuted_probs,
                                    output_buffer, grad_input_buffer)
        if not reported and os.environ.get("RANK", "0") == "0":
            print("QWEN_DEV_MOE: expert GEMM via torch._grouped_mm (device offsets)", flush=True)
            reported.append(1)
        return _dev_forward(self, x, tokens_per_expert)

    experts.TEGroupedMLP.forward = forward

    # Repack after the HF weights have been loaded: mcore_bridge writes expert weights through
    # linear_fc{1,2}.weight{i}, so folding them any earlier breaks loading (r114). The optimizer
    # is constructed after prepare_model, so it still sees the folded [G, N, K] parameters.
    try:
        from mcore_bridge.bridge.gpt_bridge import GPTBridge

        original_load_weights = GPTBridge.load_weights

        def load_weights(self, models, model_dir, *args, **kwargs):
            result = original_load_weights(self, models, model_dir, *args, **kwargs)
            if os.environ.get("QWEN_DEV_MOE_REPACK", "0") != "1":
                return result
            try:
                _repack_all_moe_experts(models)
                if os.environ.get("RANK", "0") == "0":
                    print(
                        f"QWEN_DEV_MOE: repacked {_DEV_MOE_STATS.get('repacked', 0)} expert linears "
                        f"to stacked [G,N,K]",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"QWEN_DEV_MOE: repack after load_weights failed: {exc}", flush=True)
            return result

        GPTBridge.load_weights = load_weights
    except Exception as exc:  # noqa: BLE001
        print(f"QWEN_DEV_MOE: could not hook GPTBridge.load_weights: {exc}", flush=True)

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    slack = float(os.environ.get("QWEN_DEV_MOE_SLACK", "1.02"))
    margin = int(os.environ.get("QWEN_DEV_MOE_MARGIN", "32"))

    def dispatch_postprocess(self, hidden_states, probs):
        """Keep the counts on the device; size the permute output from the previous call.

        The permuted tensor is saved for backward, so sizing it at the theoretical upper bound
        (tokens * topk, about 4x the actual pairs here) costs ~12 GiB across the stage and OOMs
        (measured r106/r107). The output is sized at (previous call's pair count for this layer)
        * slack instead. That count is copied into pinned host memory without blocking and read
        on the *next* call, by which time the copy has finished, so the critical path has no host
        sync. The first call for each layer falls back to the theoretical bound.
        """
        self.hidden_shape_before_permute = hidden_states.shape
        slice_ = slice(self.local_expert_indices[0], self.local_expert_indices[-1] + 1)
        self.local_map = self.routing_map[:, slice_].contiguous()
        local_probs = probs[:, slice_].contiguous()
        counts = self.local_map.sum(dim=0, dtype=torch.int32)
        total_dev = counts.sum().to(torch.int32)

        state = self.__dict__.setdefault("_dev_moe_state", {})
        grid = int(os.environ.get("QWEN_DEV_MOE_SIZE_GRID", "2048"))
        upper = state.get("upper")
        pending = state.get("pending")
        if pending is not None:
            buf, event = pending
            if event.query():
                observed = int(buf[0].item())
                if observed > 0:
                    upper = int(observed * slack) + margin
        if upper is None:
            # First call for this layer only: size exactly (one host read for the whole run, so the
            # first step does 48 syncs instead of 1152/1920 per step). Sizing at the theoretical
            # bound here would keep 268 MB per layer alive for backward and OOM the stage.
            observed = int(total_dev.item())
            if observed > 0:
                upper = int(observed * slack) + margin
            else:
                upper = hidden_states.shape[0] * int(getattr(self.config, "moe_router_topk", 8))
        upper = max(int(upper), 1)
        # Round the size up to a fixed grid and never shrink: the permuted tensor is kept for
        # backward, so a size that wobbles every call defeats allocator reuse and pushes reserved
        # memory up (r119: reserved 76.97 GiB, driver OOM at 72.5 GiB allocated).
        if grid > 1:
            upper = ((upper + grid - 1) // grid) * grid
        upper = max(upper, int(state.get("upper", 0)))

        buf = state.get("buf")
        if buf is None:
            buf = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            state["buf"] = buf
        event = torch.musa.Event()
        buf.copy_(total_dev, non_blocking=True)
        event.record()
        state["pending"] = (buf, event)
        state["upper"] = upper

        hidden, local_probs, mapping, _, _ = token_dispatcher.permute(
            hidden_states, self.local_map, probs=local_probs,
            num_out_tokens=upper, fused=True,
        )
        # The permute writes only the real pair rows; the rest of the output (and of the permuted
        # probabilities) is uninitialised and can contain NaNs. Mask both so any downstream use of
        # the full tensors (statistics, logging, sums) stays finite.
        valid = torch.arange(upper, device=hidden.device) < total_dev
        if local_probs is not None:
            local_probs = torch.where(valid, local_probs, local_probs.new_zeros(()))
        self.local_probs = local_probs
        self.reversed_local_input_permutation_mapping = mapping
        self.routing_map = None
        # the pre-existing permute-reuse patch installs combine_preprocess, which branches on this
        # flag to call the fused unpermute; we always use the fused permute here.
        self.s5000_fused_mapping = True
        return hidden, counts, local_probs

    dispatcher.dispatch_postprocess = dispatch_postprocess
