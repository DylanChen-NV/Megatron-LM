"""No-LoRA native MegaMoE values; merged-state replay for BF16 LoRA VJPs.

Replay uses the native quantized GEMM and activation values at *merged* weights.
It never replays the baseline unmerged nonlinear graph. Subgraph/native-fused
state equivalence still needs GPU validation before a formal training run.
"""
import time
import torch

from .attention import base_payload, frozen, projection_slice
from .core import MergeCache
from .projections import Slice, FusedProjection, fused_projection


def _fence(state, value):
    if state.sync_native and value.is_cuda:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Actor MoE fence workaround cannot be captured in a CUDA Graph')
        started = time.perf_counter()
        torch.cuda.synchronize(value.device)
        state.fence_calls += 1
        state.fence_wait_wall_s += time.perf_counter()-started


class MoEState:
    def __init__(self, owner, *, sync_native=True, prepare_implementation='reference'):
        self.owner, self.version, self.native = owner, None, None
        self.sync_native = bool(sync_native)
        self.fence_calls, self.fence_wait_wall_s = 0, 0.
        lora = owner.experts.lora
        fc1 = [getattr(owner.experts.linear_fc1, 'weight%d' % i)
               for i in range(owner.num_local_experts)]
        fc2 = [getattr(owner.experts.linear_fc2, 'weight%d' % i)
               for i in range(owner.num_local_experts)]
        self.up = FusedProjection(tuple(
            Slice(base_payload(w), lora.fc1_lora_a, b, float(lora.scale), MergeCache(implementation=prepare_implementation))
            for w, b in zip(fc1, lora.per_expert(lora.fc1_lora_b))))
        self.down = FusedProjection(tuple(
            Slice(base_payload(w), a, lora.fc2_lora_b, float(lora.scale), MergeCache(implementation=prepare_implementation))
            for w, a in zip(fc2, lora.per_expert(lora.fc2_lora_a))))
        shared = owner.shared_experts
        if shared is None:
            raise NotImplementedError('This frozen DS4.1 contract has one shared expert')
        width = shared.linear_fc1.weight.shape[0] // 2
        self.shared_up = FusedProjection((
            projection_slice(shared.linear_fc1.weight, shared.w1_lora, rows=(0, width),prepare_implementation=prepare_implementation),
            projection_slice(shared.linear_fc1.weight, shared.w3_lora, rows=(width, 2*width),prepare_implementation=prepare_implementation)))
        self.shared_down = FusedProjection((projection_slice(shared.linear_fc2.weight, shared.w2_lora,prepare_implementation=prepare_implementation),))
        self.projections = (self.up, self.down, self.shared_up, self.shared_down)
        self._factors, seen = [], set()
        for p in self.projections:
            for f in p.factors:
                if id(f) not in seen:
                    self._factors.append(f)
                    seen.add(id(f))

    @property
    def factors(self):
        return tuple(self._factors)

    def is_active(self):
        flags=[not self.owner.experts.lora.disabled]
        flags.extend(not getattr(self.owner.shared_experts,n+'_lora').disabled for n in ('w1','w3','w2'))
        if any(flags) and not all(flags):
            raise NotImplementedError('Partial runtime adapter disabling is not supported for merged MoE')
        return all(flags)

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare(self, version):
        from megatron.lite.model.deepseek_v41.vllm.fused_lora import _layout
        routed = []
        for projection, first in ((self.up, True), (self.down, False)):
            parts = [s.packed(version) for s in projection.slices]
            routed.append(_layout(torch.stack([p.codes for p in parts]),
                                  torch.stack([p.scales for p in parts]), first=first))
        shared = []
        for projection, first in ((self.shared_up, True), (self.shared_down, False)):
            p = projection.ensure(version)
            scale = p.scales.view(torch.uint8).repeat_interleave(32, 0).unsqueeze(0)
            c, sf = _layout(p.codes.unsqueeze(0), scale, first=first)
            shared.append((c.squeeze(0), sf.squeeze(0)))
        # Stable packed addresses are also useful for future graph capture.
        values = (*routed, *shared)
        if self.native is None:
            self.native = values
        else:
            for destinations, sources in zip(self.native, values):
                for dst, src in zip(destinations, sources):
                    dst.copy_(src)
        self.version = version

    def shared_replay(self, x):
        from megatron.lite.model.deepseek_v41.vllm import experts

        encoded=experts.quantize_activation(x)
        first=fused_projection(x,self.shared_up,
            lambda value,p:experts._Shared.apply(value,frozen(p),encoded),self.version)
        hidden,hidden_codes=experts.activation(first,x.new_ones(x.shape[0]),
            self.owner.config.activation_func_clamp_value,native_input=True)
        return fused_projection(hidden,self.shared_down,
            lambda value,p:experts._Shared.apply(value,frozen(p),hidden_codes),self.version)


class _Native(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scores, ids, state, *factors):
        from megatron.lite.model.deepseek_v41.vllm import experts
        from megatron.lite.primitive.parallel.source_state import replayed
        if state.version is None or state.native is None:
            raise RuntimeError('Prepare merged MoE before forward')
        ctx.state, ctx.version = state, state.version
        ctx.save_for_backward(x, scores, ids, *factors)
        owner, capacity = state.owner, 8192
        buffer = experts.symm_buffer(owner.ep_group,
            owner.num_local_experts * owner.ep_group.size(), capacity, ids.shape[1],
            x.shape[1], owner.experts.linear_fc1.weight0.shape[0] // 2)
        def launch():
            chunks = torch.tensor(max(1, (x.shape[0] + capacity - 1) // capacity), device=x.device)
            torch.distributed.all_reduce(chunks, torch.distributed.ReduceOp.MAX, group=owner.ep_group)
            result = []
            for i in range(int(chunks)):
                sl = slice(i * capacity, (i+1) * capacity)
                result.append(experts.launch(x[sl], scores[sl], ids[sl], state.native, buffer,
                              owner.config.activation_func_clamp_value, owner.ep_group.size()))
                _fence(state, x)
            return result[0] if len(result) == 1 else torch.cat(result)
        return replayed(launch)

    @staticmethod
    def backward(ctx, grad):
        if ctx.state.version != ctx.version:
            raise RuntimeError('Merged MoE policy changed before backward')
        from megatron.lite.model.deepseek_v41.vllm.moe_adjoint import routed_adjoint

        x,scores,ids,*factors=ctx.saved_tensors
        state,owner=ctx.state,ctx.state.owner
        need_x,need_s=ctx.needs_input_grad[:2]
        shared_factors=[]
        seen=set()
        for projection in (state.shared_up,state.shared_down):
            for value in projection.factors:
                if id(value) not in seen:
                    shared_factors.append(value);seen.add(id(value))

        def shared():
            local_x=x.detach().requires_grad_(need_x)
            active=([local_x] if need_x else [])+[p for p in shared_factors if p.requires_grad]
            if not active:
                return {}
            with torch.enable_grad(),torch.autocast(device_type=x.device.type,enabled=False):
                result=state.shared_replay(local_x)
            values=torch.autograd.grad(result,active,grad,allow_unused=False)
            return {('x' if p is local_x else id(p)):g for p,g in zip(active,values)}

        fc1=[getattr(owner.experts.linear_fc1,'weight%d'%i) for i in range(owner.num_local_experts)]
        fc2=[getattr(owner.experts.linear_fc2,'weight%d'%i) for i in range(owner.num_local_experts)]
        # One layer's raw Q payload, not a model-wide duplicate or a complete
        # MoE forward replay. Native packed-A2A and shared overlap are retained.
        parts=[s.packed(ctx.version) for s in state.up.slices]
        visible_fc1=(torch.stack([p.codes for p in parts]),torch.stack([p.scales for p in parts]))
        lora=owner.experts.lora
        _fence(state,x)
        with torch.autocast(device_type=x.device.type,enabled=False):
            dx,ds,low_rank,grads=routed_adjoint(x,scores,ids,grad,fc1,fc2,lora,
                owner.config.activation_func_clamp_value,owner.ep_group,shared,forward_fc1=visible_fc1)
        dx_shared=grads.pop('x',None)
        if dx_shared is not None:
            dx=dx+dx_shared.float()
        da1,db1,da2,db2=low_rank
        grads[id(lora.fc1_lora_a)]=da1
        grads[id(lora.fc2_lora_b)]=db2
        for p,g in zip(lora.per_expert(lora.fc1_lora_b),db1.unbind(0)):
            grads[id(p)]=g
        for p,g in zip(lora.per_expert(lora.fc2_lora_a),da2.unbind(0)):
            grads[id(p)]=g
        _fence(state,x)
        ordered=[grads.get(id(p)) if need else None for p,need in zip(factors,ctx.needs_input_grad[4:])]
        if any(need and g is None for need,g in zip(ctx.needs_input_grad[4:],ordered)):
            raise RuntimeError('Native merged MoE adjoint omitted a required adapter gradient')
        return (dx.to(x.dtype) if need_x else None,ds.to(scores.dtype) if need_s else None,None,None,
                *(None if g is None else g.to(p.dtype) for p,g in zip(factors,ordered)))


def forward(state, owner, hidden_states, input_ids):
    """No class replacement: the model's explicit branch calls this function."""
    from megatron.lite.model.deepseek_v41.vllm import moe
    group, rank = owner.ep_group, owner.ep_group.rank()
    expected = list(range(rank * owner.num_local_experts, (rank + 1) * owner.num_local_experts))
    if owner.local_expert_indices != expected:
        raise ValueError('Merged MegaMoE requires contiguous global expert ownership')
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    _fence(state, x)
    logits = moe.linear(x, owner.router.weight, fp8=False)
    _fence(state, x)
    scores, ids = moe.route(logits, owner.router, input_ids)
    _fence(state, x)
    result = _Native.apply(x, scores, ids, state, *state.factors)
    return result.reshape_as(hidden_states), None
