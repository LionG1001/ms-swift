"""Reuse the AllGather dispatcher's permutation for activations and routing weights."""

import os
import torch


def local_expert_columns(dispatcher, values):
    if values.shape[1]==32 and getattr(dispatcher,'_routed36',False):
        return values
    logical_ids = getattr(dispatcher, '_qwen_logical_experts', None)
    if logical_ids is None:
        indices = dispatcher.local_expert_indices
        return values[:, indices[0]:indices[-1] + 1].contiguous()
    index = dispatcher._qwen_logical_expert_index
    if index is None or index.device != values.device:
        index = torch.tensor(logical_ids, dtype=torch.long, device=values.device)
        dispatcher._qwen_logical_expert_index = index
    return values.index_select(1, index)


def dispatch_with_probs(dispatcher, hidden_states, probs, permute, use_fused):
    dispatcher.hidden_shape_before_permute = hidden_states.shape
    dispatcher.local_map = local_expert_columns(dispatcher, dispatcher.routing_map)
    local_probs = local_expert_columns(dispatcher, probs)
    event,counts=dispatcher._count36
    dispatcher._count36=None
    if event.query():
        _ready36[0]+=1
    else:
        event.synchronize()
        _ready36[1]+=1
    if _ready36[0]+_ready36[1]<=2:
        assert torch.equal(counts,dispatcher.local_map.sum(dim=0).cpu())

    count = counts.sum().item()
    dispatcher.s5000_fused_mapping = use_fused and count > 0
    hidden, local_probs, mapping, _, _ = permute(
        hidden_states,
        dispatcher.local_map,
        probs=local_probs,
        num_out_tokens=count,
        fused=dispatcher.s5000_fused_mapping,
    )
    dispatcher.local_probs = local_probs
    dispatcher.reversed_local_input_permutation_mapping = mapping
    dispatcher.routing_map = None
    return hidden, counts, local_probs


def install(*, fused=False):
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAllGatherTokenDispatcher
    original_dispatch = cls.dispatch_postprocess
    original_combine = cls.combine_preprocess
    reported = False

    def dispatch(self, hidden_states, probs):
        nonlocal reported
        self.s5000_fused_mapping = False
        if self.config.moe_permute_fusion or hidden_states.device.type != 'musa':
            if getattr(self, '_qwen_logical_experts', None) is not None:
                raise RuntimeError('Omni expert placement requires the MUSA AllGather permutation')
            return original_dispatch(self, hidden_states, probs)
        use_fused = (
            fused and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and probs.dtype in (torch.float32, torch.bfloat16) and len(self.local_expert_indices) % 4 == 0
            and hidden_states.shape[-1] % 128 == 0)
        if not reported and os.environ.get('RANK', '0') == '0':
            print(f"QWEN_PERMUTE_REUSE active: AllGather mask+probability permutation, fused={use_fused}", flush=True)
            reported = True
        return dispatch_with_probs(self, hidden_states, probs, token_dispatcher.permute, use_fused)

    def combine(self, hidden_states):
        if not getattr(self, 's5000_fused_mapping', False):
            return original_combine(self, hidden_states)
        return token_dispatcher.unpermute(
            hidden_states,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map,
            fused=True,
        )

    import atexit
    hit=[0]
    atexit.register(lambda:print(f"ROUTE36 rank={os.environ['RANK']} hits={hit[0]}",flush=True))
    def token_dispatch(self,hidden_states,probs):
        group=self.tp_ep_group
        assert self.tp_size==1 and self.ep_size==4 and self.routing_map.dtype==torch.bool
        if not hasattr(self,'_order36'):
            assert tuple(self.local_expert_indices)==tuple(range(group.rank()*32,group.rank()*32+32))
            self._order36=torch.tensor(self._physical36,device=probs.device,dtype=torch.int32)
            self._inverse36=torch.tensor(self._logical36,device=probs.device,dtype=torch.int32)
        probs,self.routing_map=Route36.apply(probs,self.routing_map,self._order36,self._inverse36,group)
        assert getattr(self,'_count36',None) is None
        host=torch.empty(32,dtype=torch.int64,pin_memory=True)
        host.copy_(self.routing_map.sum(dim=0),non_blocking=True)
        done=torch.musa.Event()
        done.record()
        self._count36=done,host
        self._routed36=True
        hit[0]+=1
        hidden_states=token_dispatcher.gather_from_sequence_parallel_region(hidden_states,group=group,use_global_buffer=True)
        return hidden_states,probs
    cls.token_dispatch=token_dispatch
    cls.dispatch_postprocess = dispatch
    cls.combine_preprocess = combine

import torch, triton, triton.language as tl
import torch.distributed as dist

@triton.jit
def _pack(p,m,o,d,N:tl.constexpr):
    t=tl.program_id(0)*1024+tl.arange(0,1024)
    slot=t//(N*32)*32+t%32
    src=t//32%N*128+tl.load(o+slot).to(tl.int32)
    tl.store(d+t//(N*32)*(N*64)+t%(N*32),tl.load(p+src))
    tl.store(d+t//(N*32)*(N*64)+t%(N*32)+N*32,tl.load(m+src).to(tl.float32))

@triton.jit
def _unpack(d,p,m,N:tl.constexpr):
    t=tl.program_id(0)*1024+tl.arange(0,1024)
    src=t//(N*32)*(N*64)+t%(N*32)
    tl.store(p+t,tl.load(d+src))
    tl.store(m+t,tl.load(d+src+N*32)!=0)

@triton.jit
def _back(d,inv,out,N:tl.constexpr):
    t=tl.program_id(0)*1024+tl.arange(0,1024)
    slot=tl.load(inv+t%128).to(tl.int32)
    tl.store(out+t,tl.load(d+slot//32*(N*32)+t//128*32+slot%32))

class Route36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, probs, mask, order, inverse, group):
        n=probs.size(0);assert n%32==0 and mask.shape==probs.shape==(n,128)
        ctx.group,ctx.inverse,ctx.n=group,inverse,n
        send=probs.new_empty((4,n*64));recv=torch.empty_like(send)
        _pack[(n//8,)](probs.contiguous(),mask.contiguous(),order,send,n)
        dist.all_to_all_single(recv,send,group=group)
        p=probs.new_empty((4*n,32));m=mask.new_empty((4*n,32))
        _unpack[(n//8,)](recv,p,m,n)
        return p,m
    @staticmethod
    def backward(ctx,grad,_):
        recv=torch.empty_like(grad,memory_format=torch.contiguous_format)
        dist.all_to_all_single(recv,grad.contiguous(),group=ctx.group)
        result=grad.new_empty((ctx.n,128))
        _back[(ctx.n//8,)](recv,ctx.inverse,result,ctx.n)
        return result,None,None,None,None

import atexit
_side36=None
_ready36=[0,0]
atexit.register(lambda:print(f"COUNT36 rank={os.environ.get('RANK')} ready={_ready36[0]} waited={_ready36[1]}",flush=True))
