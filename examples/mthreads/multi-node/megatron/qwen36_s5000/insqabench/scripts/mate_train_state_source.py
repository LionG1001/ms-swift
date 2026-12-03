"""Create a probe-only TileLang variant that outputs the per-chunk GDN state."""

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from contextlib import contextmanager


def add_training_state(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected MATE source around {old.splitlines()[0]!r}")
        source = source.replace(old, new)

    replace(
        '    raw_batch_size = T.dynamic("raw_batch_size")\n',
        '    raw_batch_size = T.dynamic("raw_batch_size")\n'
        '    num_chunks = T.dynamic("num_chunks")\n',
    )
    replace(
        '        has_initial_state: T.StridedTensor(mask_shape, mask_strides, mask_dtype),\n',
        '        has_initial_state: T.StridedTensor(mask_shape, mask_strides, mask_dtype),\n'
        '        chunk_offsets: T.Tensor(seqlens_shape, dtype=seqlen_dtype),\n'
        '        h_chunks: T.Tensor((1, num_chunks, H, DK, DV), dtype=qkva_dtype),\n'
        '        v_chunks: T.Tensor(v_shape, dtype=qkva_dtype),\n',
    )
    replace(
        '                    T.barrier_arrive(h_is_ready)\n\n'
        '                    T.barrier_wait(q_is_ready[i_s % 2], consumer_phase(i_s))\n',
        '                    T.barrier_arrive(h_is_ready)\n'
        '                    for j_k, j_v in T.Parallel(DK, DV):\n'
        '                        h_chunks[0, chunk_offsets[bb] + i_s, bh, j_k, inv_perm_dv(j_v)] = h_fragment[j_k, j_v]\n'
        '\n                    T.barrier_wait(q_is_ready[i_s % 2], consumer_phase(i_s))\n',
    )
    replace(
        '                    T.barrier_arrive(vd_is_ready)\n\n'
        '            with T.ws(1):\n',
        '                    T.barrier_arrive(vd_is_ready)\n'
        '                    for j_s, j_v in T.Parallel(block_S, DV):\n'
        '                        if seq_start_idx + i_s * block_S + j_s < seq_end_idx:\n'
        '                            v_chunks[0, seq_start_idx + i_s * block_S + j_s, bh, j_v] = uv_fragment[j_s, j_v]\n\n'
        '            with T.ws(1):\n',
    )
    replace(
        '    return tilelang_fused_chunk_gdn_prefill_kernel.with_attr("global_symbol", symbol)\n',
        '    return tilelang_fused_chunk_gdn_prefill_kernel.with_attr("global_symbol", symbol + "_train_aux_postsignal")\n',
    )
    replace(
        '    has_initial_state: torch.Tensor | None = None,\n):\n    batch_size',
        '    has_initial_state: torch.Tensor | None = None,\n'
        '    chunk_offsets: torch.Tensor | None = None,\n'
        '    chunk_count: int | None = None,\n'
        '):\n    batch_size',
    )
    replace(
        '    h = None\n\n    if output is None:',
        '    assert is_varlen and num_tokens == 16384 and output_h\n'
        '    assert chunk_offsets is not None and chunk_offsets.shape == cu_seqlens.shape\n'
        '    assert chunk_offsets.dtype == cu_seqlens.dtype and chunk_offsets.device == q.device\n'
        '    assert chunk_count is not None and chunk_count >= len(cu_seqlens) - 1\n'
        '    h = torch.empty((1, chunk_count, H, K, V), dtype=k.dtype, device=k.device)\n'
        '    v_new = torch.empty_like(v, memory_format=torch.contiguous_format)\n\n'
        '    if output is None:',
    )
    replace(
        '            has_initial_state if has_initial_state is not None else cu_seqlens,\n        )',
        '            has_initial_state if has_initial_state is not None else cu_seqlens,\n'
        '            chunk_offsets, h, v_new,\n        )',
    )
    replace('    return o, h, final_state\n', '    return o, h, final_state, v_new\n')
    return source


@contextmanager
def training_state_variant(original_path):
    name = "_insqa_mate_prefill_training_state_probe"
    with TemporaryDirectory(prefix="insqa-mate-state-") as directory:
        module_path = Path(directory) / "gdn_prefill_train_aux.py"
        source = add_training_state(Path(original_path).read_text())
        module_path.write_text(source)
        spec = importlib.util.spec_from_file_location(name, module_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            yield module.fused_chunk_gdn_prefill
        finally:
            del sys.modules[name]
