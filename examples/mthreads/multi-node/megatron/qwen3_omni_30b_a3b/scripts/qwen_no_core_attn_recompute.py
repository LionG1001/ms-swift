"""Control activation checkpointing for the Omni decoder and audio encoder."""

import os
from megatron.core.transformer.attention import Attention


def install_audio_options():
    if os.environ.get('QWEN_AUDIO_STEM_CHECKPOINT') == '1':
        from qwen_audio_stem_checkpoint import install as install_stem_checkpoint

        install_stem_checkpoint()
    if os.environ.get('QWEN_AUDIO_PACKED_QKV', '0') == '1':
        from qwen_audio_qkv import install as install_packed_qkv

        install_packed_qkv()
    if os.environ.get('QWEN_AUDIO_BOUNDARIES') == '1':
        from qwen_audio_boundaries import install as install_boundaries
        install_boundaries()
    retained = int(os.environ.get('QWEN_AUDIO_NO_CHECKPOINT_LAYERS', '0'))
    conv_chunk_size = int(os.environ.get('QWEN_AUDIO_CONV_CHUNK_SIZE', '0'))
    if retained == 0 and conv_chunk_size == 0:
        return
    if retained < 0:
        raise ValueError('QWEN_AUDIO_NO_CHECKPOINT_LAYERS must be nonnegative')
    if conv_chunk_size < 0:
        raise ValueError('QWEN_AUDIO_CONV_CHUNK_SIZE must be nonnegative')

    from swift.megatron.trainers.base import BaseMegatronTrainer

    prepare = BaseMegatronTrainer._prepare_vit_gradient_checkpointing

    def prepare_selected(self, model):
        prepare(self, model)
        audio = getattr(getattr(model, 'visual', None), 'audio_tower', None)
        if audio is None:
            return
        if conv_chunk_size:
            audio.conv_chunksize = conv_chunk_size
            if os.environ.get('RANK', '0') == '0':
                print(f"QWEN_AUDIO_CONV_CHUNK_SIZE active: {audio.conv_chunksize}", flush=True)
        if not retained:
            return
        layers = audio.layers
        if retained > len(layers) or not all(layer.gradient_checkpointing for layer in layers):
            raise ValueError('Selective Omni audio retention requires a checkpointed audio encoder')
        selected = [index * len(layers) // retained for index in range(retained)]
        for index in selected:
            layers[index].gradient_checkpointing = False
        if os.environ.get('RANK', '0') == '0':
            print(f"QWEN_AUDIO_NO_CHECKPOINT_LAYERS active: retaining encoder activations at {selected}", flush=True)

    BaseMegatronTrainer._prepare_vit_gradient_checkpointing = prepare_selected


def install():
    install_audio_options()
    if os.environ.get('QWEN_NO_COREATTN_RECOMP', '0') != '1':
        return
    stages_env = os.environ.get('QWEN_NO_COREATTN_STAGE', '')
    rank = int(os.environ.get('RANK', '0'))
    ranks_per_node = int(os.environ.get('QWEN_RANKS_PER_NODE', os.environ.get('NPROC_PER_NODE', '8')))
    stage = rank // max(ranks_per_node, 1)
    if stages_env.strip() and stage not in {int(s) for s in stages_env.split(',') if s.strip()}:
        return
    selected = os.environ.get('QWEN_COREATTN_RECOMPUTE_LAYERS', '')
    keep_checkpoint = {int(value) for value in selected.split(',') if value.strip()}
    if any(layer <= 0 for layer in keep_checkpoint):
        raise ValueError('QWEN_COREATTN_RECOMPUTE_LAYERS uses positive, one-based decoder layer indices')
    original = Attention.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if keep_checkpoint and self.layer_number in keep_checkpoint:
            if not self.checkpoint_core_attention:
                raise ValueError('A selected layer must enable core-attention checkpointing in Megatron')
            if rank == stage * ranks_per_node:
                print(f"QWEN_COREATTN_RECOMPUTE_LAYERS active on stage {stage}, layer={self.layer_number}", flush=True)
            return
        self.checkpoint_core_attention = False

    Attention.__init__ = init
    if rank == 0 or (stage == 1 and rank == ranks_per_node):
        print(
            f"QWEN_NO_COREATTN_RECOMP active on stage {stage} (rank {rank}); "
            f"retained checkpoint layer indices={sorted(keep_checkpoint)}",
            flush=True)
