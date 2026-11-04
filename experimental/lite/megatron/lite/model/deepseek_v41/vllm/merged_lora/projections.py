"""Quantized visible values with BF16 factor adjoints, including fused outputs.

The visible callback is the pinned inference kernel, not a second surrogate
forward. In particular fused wqa/wkv and shared gate/up keep one native GEMM.
"""
from dataclasses import dataclass

import torch

from .core import MergeCache, PackedWeight, linear_surrogate_vjp


@dataclass
class Slice:
    base: PackedWeight
    a: torch.Tensor
    b: torch.Tensor
    scale: float
    cache: MergeCache

    def packed(self, version):
        return self.cache.ensure(self.base, self.a, self.b, self.scale, version)


class FusedProjection:
    """Output-row slices, each with its own LoRA; one contiguous kernel payload."""
    def __init__(self, slices):
        self.slices = tuple(slices)
        if not self.slices or len({(s.base.kind, s.base.shape[1]) for s in slices}) != 1:
            raise ValueError('Fused projection requires common codec and input width')
        self.version, self.weight = None, None
        self.refresh_factors()

    def refresh_factors(self):
        self._factors, self.factor_map = [], []
        identities = {}
        for s in self.slices:
            pair = []
            for value in (s.a, s.b):
                key = id(value)
                if key not in identities:
                    identities[key] = len(self._factors)
                    self._factors.append(value)
                pair.append(identities[key])
            self.factor_map.append(tuple(pair))

    @torch.inference_mode(False)
    @torch.no_grad()
    def ensure(self, version):
        parts = [s.packed(version) for s in self.slices]
        if self.version != version or self.weight is None:
            codes = torch.cat([p.codes for p in parts])
            scales = torch.cat([p.scales for p in parts])
            shape = (sum(p.shape[0] for p in parts), parts[0].shape[1])
            if self.weight is None:
                self.weight = PackedWeight(codes, scales, parts[0].kind, shape)
            else:
                self.weight.codes.copy_(codes)
                self.weight.scales.copy_(scales)
            self.version = version
        return self.weight

    @property
    def factors(self):
        return tuple(self._factors)


def _add_gradient(storage, index, value):
    if value is not None:
        storage[index] = value.float() if storage[index] is None else storage[index] + value.float()


def _factor_gradients(storage, factors):
    return tuple(None if value is None else value.to(f.dtype)
                 for value, f in zip(storage, factors))


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, visible, version, *factors):
        ctx.projection, ctx.version = projection, version
        ctx.save_for_backward(x, *factors)
        return visible(x, projection.ensure(version))

    @staticmethod
    def backward(ctx, grad):
        x, *factors = ctx.saved_tensors
        if ctx.projection.version != ctx.version:
            raise RuntimeError('Fused policy changed before backward')
        dx, grads = None, [None] * len(factors)
        pieces = grad.split([s.base.shape[0] for s in ctx.projection.slices], -1)
        for index, (s, g) in enumerate(zip(ctx.projection.slices, pieces)):
            ai, bi = ctx.projection.factor_map[index]
            a, b = factors[ai], factors[bi]
            needs = (ctx.needs_input_grad[0], ctx.needs_input_grad[4+ai], ctx.needs_input_grad[4+bi])
            local_dx, da, db = linear_surrogate_vjp(x, a, b, s.base, g, s.scale,
                                                  s.cache.codec, needs, raw_wgrad=True)
            if local_dx is not None:
                dx = local_dx.float() if dx is None else dx + local_dx.float()
            _add_gradient(grads, ai, da)
            _add_gradient(grads, bi, db)
        return ((None if dx is None else dx.to(x.dtype)), None, None, None,
                *_factor_gradients(grads, factors))


def fused_projection(x, projection, visible, version):
    return _Fused.apply(x, projection, visible, version, *projection.factors)


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, counts, visible, version, *factors):
        if len(counts) != len(projection.slices) or sum(counts) != x.shape[0]:
            raise ValueError('Invalid expert-major row counts')
        ctx.projection, ctx.counts, ctx.version = projection, tuple(counts), version
        ctx.save_for_backward(x, *factors)
        parts = [s.packed(version) for s in projection.slices]
        # Do not call FusedProjection.ensure(): these are different experts, not
        # an output concatenation. The backend owns its stacked native layout.
        return visible(x, parts, counts)

    @staticmethod
    def backward(ctx, grad):
        x, *factors = ctx.saved_tensors
        if x.is_cuda:
            return _grouped_cuda_vjp(ctx, x, factors, grad)
        dx, grads = [], [None] * len(factors)
        for i, (s, local_x, g) in enumerate(zip(ctx.projection.slices,
                                               x.split(ctx.counts), grad.split(ctx.counts))):
            if s.cache.version != ctx.version:
                raise RuntimeError('Expert policy changed before backward')
            ai, bi = ctx.projection.factor_map[i]
            a, b = factors[ai], factors[bi]
            needs = (ctx.needs_input_grad[0], ctx.needs_input_grad[5+ai], ctx.needs_input_grad[5+bi])
            local_dx, da, db = linear_surrogate_vjp(local_x, a, b, s.base, g,
                                                  s.scale, s.cache.codec, needs, raw_wgrad=True)
            if local_dx is not None:
                dx.append(local_dx)
            _add_gradient(grads, ai, da)
            _add_gradient(grads, bi, db)
        return ((torch.cat(dx) if dx else None), None, None, None, None,
                *_factor_gradients(grads, factors))


def _grouped_cuda_vjp(ctx, x, factors, grad):
    """One TE grouped call per VJP GEMM, as in the baseline grouped adjoint.

    Avoid launching five separate GEMMs per expert. Intermediate LoRA factors
    are small; only one layer's decoded immutable base is materialized for dX.
    """
    from megatron.lite.model.deepseek_v41.vllm.batching import grouped_mm
    from .core import base_bf16
    slices = ctx.projection.slices
    if any(s.cache.version != ctx.version for s in slices):
        raise RuntimeError('Expert policy changed before backward')
    if len({s.scale for s in slices}) != 1:
        raise ValueError('Native grouped surrogate requires one common LoRA scale')
    scale = slices[0].scale
    a = torch.stack([factors[ai] for ai, _ in ctx.projection.factor_map])
    b = torch.stack([factors[bi] for _, bi in ctx.projection.factor_map])
    g = grad.bfloat16()
    counts = ctx.counts
    grads = [None] * len(factors)
    need_a = any(ctx.needs_input_grad[5+ai] for ai, _ in ctx.projection.factor_map)
    need_b = any(ctx.needs_input_grad[5+bi] for _, bi in ctx.projection.factor_map)
    with torch.autocast(device_type='cuda', enabled=False):
        dh = (grouped_mm(g, b, counts) * scale).bfloat16() if need_a or ctx.needs_input_grad[0] else None
        if need_b:
            hidden = grouped_mm(x, a.transpose(-1, -2).contiguous(), counts).bfloat16()
            db = grouped_mm(g, hidden, counts, wgrad=True) * scale
            for i, (_, bi) in enumerate(ctx.projection.factor_map):
                if ctx.needs_input_grad[5+bi]:
                    _add_gradient(grads, bi, db[i])
        if need_a:
            da = grouped_mm(dh, x, counts, wgrad=True)
            for i, (ai, _) in enumerate(ctx.projection.factor_map):
                if ctx.needs_input_grad[5+ai]:
                    _add_gradient(grads, ai, da[i])
        dx = None
        if ctx.needs_input_grad[0]:
            bases = torch.empty((len(slices), *slices[0].base.shape),device=x.device,dtype=torch.bfloat16)
            for i, s in enumerate(slices):
                base_bf16(s.base, s.cache.codec, out=bases[i])
            original = grouped_mm(g, bases, counts).bfloat16()
            delta = grouped_mm(dh, a, counts).bfloat16()
            dx = (original.float() + delta.float()).to(x.dtype)
    return (dx, None, None, None, None, *_factor_gradients(grads, factors))


def grouped_projection(x, projection, counts, visible, version):
    return _Grouped.apply(x, projection, tuple(counts), visible, version, *projection.factors)
