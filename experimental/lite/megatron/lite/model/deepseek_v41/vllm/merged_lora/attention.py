"""Explicit merged attention projections, called by the owning model only."""
import torch

from .core import MergeCache, PackedWeight, _slice_rows, linear_surrogate_vjp
from .projections import Slice, FusedProjection, fused_projection


def frozen(packed):
    from megatron.lite.primitive.quantization.frozen import FrozenWeight
    return FrozenWeight(packed.codes, packed.scales, packed.shape, packed.kind)


def base_payload(weight):
    from megatron.lite.primitive.quantization.frozen import FrozenWeight
    if not isinstance(weight, FrozenWeight):
        raise TypeError('Candidate requires the immutable release-native baseline')
    return PackedWeight(weight.codes, weight.scale, weight.kind, tuple(weight.shape))


def projection_slice(weight, adapter, rows=None, group=None, *, prepare_implementation='reference'):
    base = base_payload(weight)
    if rows is not None:
        base = _slice_rows(base, *rows)
    a, b = adapter.lora_a, adapter.lora_b
    if group is not None:
        a, b = a[group], b[group]
    return Slice(base, a, b, float(adapter.scale), MergeCache(implementation=prepare_implementation))


class AttentionState:
    def __init__(self, attention, *, prepare_implementation='reference'):
        self.attention = attention
        self.version = None
        qa, kv, qb, oa, ob = [getattr(attention, name + '_lora')
                              for name in ('wq_a', 'wkv', 'wq_b', 'wo_a', 'wo_b')]
        def projection(weight,adapter,**kwargs):
            return projection_slice(weight,adapter,prepare_implementation=prepare_implementation,**kwargs)
        self.qkv = FusedProjection((projection(attention.linear_q_down_proj.weight, qa),
                                    projection(attention.linear_kv_proj.weight, kv)))
        self.qb = FusedProjection((projection(attention.linear_q_up_proj.weight, qb),))
        self.ob = FusedProjection((projection(attention.linear_proj.weight, ob),))
        groups = oa.lora_a.shape[0]
        rows = attention.linear_o_group_proj.shape[0] // groups
        self.oa = FusedProjection(tuple(
            projection(attention.linear_o_group_proj, oa,
                             rows=(g * rows, (g + 1) * rows), group=g)
            for g in range(groups)))

    def is_active(self):
        flags=[not getattr(self.attention,n+'_lora').disabled for n in ('wq_a','wkv','wq_b','wo_a','wo_b')]
        if any(flags) and not all(flags):
            raise NotImplementedError('Partial runtime adapter disabling is not supported for merged attention')
        return all(flags)

    def prepare(self, version):
        # Core may rebind parameter storage on load/migration. Group views are
        # merge operands only; autograd receives the full original Parameters.
        owner = self.attention.wo_a_lora
        for g, s in enumerate(self.oa.slices):
            s.a, s.b = owner.lora_a[g], owner.lora_b[g]
        self.oa.refresh_factors()
        for projection in (self.qkv, self.qb, self.oa, self.ob):
            projection.ensure(version)
        self.version = version


def _native_linear(activation=None):
    from megatron.lite.model.deepseek_v41.vllm.linear import _MXFP8Linear
    return lambda x, packed: _MXFP8Linear.apply(x, frozen(packed), activation, None)


class _Output(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, positions, rope, groups, state, a, b):
        from megatron.lite.model.deepseek_v41.vllm.attention import _FP8OutputProjection
        if state.version is None:
            raise RuntimeError('Prepare Attention merged weights before forward')
        ctx.state, ctx.version, ctx.groups = state, state.version, groups
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != groups or b.shape[0] != groups:
            raise ValueError('wo_a VJP requires the full grouped LoRA Parameters')
        for g, s in enumerate(state.oa.slices):
            if (s.a.data_ptr() != a.data_ptr() + g*a.stride(0)*a.element_size() or
                s.b.data_ptr() != b.data_ptr() + g*b.stride(0)*b.element_size()):
                raise RuntimeError('Stale grouped merge views; prepare after parameter-ready/load')
        ctx.save_for_backward(x, positions, rope, a, b)
        return _FP8OutputProjection.apply(x, frozen(state.oa.ensure(state.version)),
                                           positions, rope, groups)

    @staticmethod
    def backward(ctx, grad):
        from megatron.lite.model.deepseek_v41.vllm.attention import inverse_rope_bf16, _rotate
        if ctx.state.version != ctx.version:
            raise RuntimeError('wo_a policy changed before backward')
        x, positions, rope, a, b = ctx.saved_tensors
        raw = inverse_rope_bf16(x, positions, rope, ctx.groups)
        dx, da_parts, db_parts = [], [], []
        for g, s in enumerate(ctx.state.oa.slices):
            needs = (ctx.needs_input_grad[0], ctx.needs_input_grad[5], ctx.needs_input_grad[6])
            local_dx, da, db = linear_surrogate_vjp(raw[:, g], a[g], b[g], s.base,
                                                  grad[:, g], s.scale, needs=needs)
            if local_dx is not None:
                dx.append(local_dx)
            if da is not None:
                da_parts.append(da)
            if db is not None:
                db_parts.append(db)
        result = _rotate(torch.stack(dx, 1).reshape_as(x), positions, rope) if dx else None
        return (result, None, None, None, None,
                torch.stack(da_parts) if da_parts else None,
                torch.stack(db_parts) if db_parts else None)


def inputs(state, attention, x, row_perm=None):
    from megatron.lite.model.deepseek_v41.vllm import attention as module
    if row_perm is not None:
        raise NotImplementedError('Merged attention currently requires the native flashmla layout')
    if state.version is None:
        raise RuntimeError('Merged attention weights must be prepared by the model lifecycle')
    raw = fused_projection(x, state.qkv, _native_linear(), state.version)
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    qr, kv, codes, scales = module._QueryInputs.apply(
        raw, attention.q_layernorm.weight, attention.kv_layernorm.weight,
        attention.config.layernorm_epsilon, True)
    qa = QuantizedActivation(codes, scales, qr.dtype, qr.shape, kMxfp8Dynamic)
    q = fused_projection(qr, state.qb, _native_linear(qa), state.version).bfloat16()
    q = q.reshape(-1, attention.num_attention_heads_per_partition, attention.q_head_dim)
    from megatron.lite.model.deepseek_v41.vllm.linear import _row_scales
    return raw, qr, kv, q, qa, _row_scales(qa.scale, *qr.shape)


def output(state, attention, out, positions, rope_cache, emit=None):
    emit = emit or (lambda name, value: None)
    z = _Output.apply(out, positions, rope_cache, attention.config.o_groups,
                      state, attention.wo_a_lora.lora_a, attention.wo_a_lora.lora_b)
    emit('wo_a', z)
    result = fused_projection(z.flatten(1), state.ob, _native_linear(), state.version).bfloat16()
    emit('wo_b', result)
    return result
