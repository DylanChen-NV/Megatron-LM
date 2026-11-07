"""Backend-independent merge state and the selected BF16 linear surrogate.

Only adapter parameters are differentiable. Deployment codecs/kernels are
provided by the pinned runtime, so this file does not duplicate quantizer rules.
"""
import time
import math
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch


_MERGE_MATH_LOCK = threading.RLock()


@contextmanager
def canonical_fp32_merge():
    """Use the existing IEEE FP32 BA contract and restore the caller's mode.

    Trainer and publisher call this only at their serialized preparation /
    weight-publication boundaries. The lock serializes cooperating merge
    callers; Torch's process-wide setting is not a thread-local precision API.
    Preserve the full precision mode, including ``medium`` rather than only
    allow_tf32, so nested calls and exceptional exits do not change the runtime.
    """
    with _MERGE_MATH_LOCK:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


@dataclass(frozen=True)
class PackedWeight:
    codes: torch.Tensor
    scales: torch.Tensor
    kind: str
    shape: tuple


class NativeCodec:
    def __init__(self, kind):
        if kind not in ('mxfp4', 'fp8_block'):
            raise ValueError('Unsupported deployment codec: ' + kind)
        self.kind = kind

    def decode(self, packed):
        if self.kind == 'mxfp4':
            from megatron.lite.primitive.quantization.mxfp4 import dequantize_mxfp4
            return dequantize_mxfp4(packed.codes, packed.scales)
        from megatron.lite.primitive.quantization.block_fp8 import dequantize_block_fp8
        return dequantize_block_fp8(packed.codes, packed.scales, (32, 32))

    def encode(self, value):
        if self.kind == 'mxfp4':
            from megatron.lite.primitive.quantization.mxfp4 import quantize_mxfp4
            return quantize_mxfp4(value)
        from megatron.lite.primitive.quantization.block_fp8 import quantize_block_fp8
        return quantize_block_fp8(value, (32, 32), scale_format='e8m0')


def _slice_rows(base, begin, end):
    scale_begin, scale_end = (begin, end) if base.kind == 'mxfp4' else (begin // 32, end // 32)
    return PackedWeight(base.codes[begin:end], base.scales[scale_begin:scale_end],
                        base.kind, (end - begin, base.shape[-1]))


def _byte_range(value):
    """Conservative touched storage interval, including offset tensor views."""
    if not value.numel():
        return (value.device, 0, 0)
    if value.is_meta or any(s < 0 for s in value.stride()):
        raise ValueError('Merge requires materialized, nonnegative-stride tensors')
    begin = value.untyped_storage().data_ptr() + value.storage_offset() * value.element_size()
    extent = 1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride()))
    return value.device, begin, begin + extent * value.element_size()


def _overlap(a, b):
    ad, lo, hi = _byte_range(a)
    bd, other_lo, other_hi = _byte_range(b)
    return ad == bd and lo < other_hi and other_lo < hi


def validate_merge(base, a, b, scale, destination, block_rows=256):
    if len(base.shape) != 2 or a.ndim != 2 or b.ndim != 2 or not a.shape[0]:
        raise ValueError('Merge requires one weight matrix and a positive-rank adapter')
    if base.kind not in ('mxfp4', 'fp8_block'):
        raise ValueError('Unsupported native merge format')
    if a.shape[1] != base.shape[1] or tuple(b.shape) != (base.shape[0], a.shape[0]):
        raise ValueError('Adapter geometry does not match frozen base')
    if type(block_rows) is not int or block_rows != 256 or any(n <= 0 or n % 32 for n in base.shape):
        raise ValueError('Canonical FP32 BA uses 256-row chunks and 32-element weight blocks')
    if isinstance(scale, bool) or not math.isfinite(float(scale)):
        raise ValueError('Merge scale must be finite numeric data')
    if destination.kind != base.kind or tuple(destination.shape) != tuple(base.shape):
        raise ValueError('Merged payload logical geometry must match its immutable base')
    tensors = (a, b, base.codes, base.scales, destination.codes, destination.scales)
    if len({v.device for v in tensors}) != 1:
        raise ValueError('Merge operands must be on the same device')
    if not a.is_floating_point() or not b.is_floating_point():
        raise ValueError('LoRA operands must be floating point')
    for source, out in ((base.codes, destination.codes), (base.scales, destination.scales)):
        if source.shape != out.shape or source.dtype != out.dtype:
            raise ValueError('Merged storage geometry/dtype differs from its immutable base')
        if any(n > 1 and s == 0 for n, s in zip(out.shape, out.stride())):
            raise ValueError('Merged destination may not be an expanded overlapping view')
        if not out.is_contiguous():
            raise ValueError('Merged destination must own contiguous storage')
    for out in (destination.codes, destination.scales):
        if any(_overlap(out, source) for source in (a, b, base.codes, base.scales)):
            raise ValueError('Merged output overlaps an immutable base or adapter storage range')
    if _overlap(destination.codes, destination.scales):
        raise ValueError('Merged codes and scales overlap storage')
    if a.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('TF32 must be disabled for canonical FP32 BA')


def fast_merge_eligible(base, a, b, destination):
    """Conservative fast-path predicate; valid misaligned sources use reference PTQ."""
    values = (a, b, base.codes, base.scales, destination.codes, destination.scales)
    return all(v.is_cuda and v.is_contiguous() and v.data_ptr() % 16 == 0 for v in values)


@torch.no_grad()
@canonical_fp32_merge()
def merge_into(base, a, b, scale, destination, codec=None, block_rows=256):
    """Build one matrix from its immutable original, with bounded FP32 scratch.

    Fixed output-row chunking is shared by trainer and rollout. This scoped
    boundary disables TF32 for merge and restores the surrounding runtime mode.
    """
    validate_merge(base, a, b, scale, destination, block_rows)
    codec = codec or NativeCodec(base.kind)
    with torch.autocast(device_type=a.device.type, enabled=False):
        for begin in range(0, base.shape[0], block_rows):
            end = min(begin + block_rows, base.shape[0])
            original = codec.decode(_slice_rows(base, begin, end)).float()
            delta = torch.mm(b[begin:end].float(), a.float())
            merged = original + delta * float(scale)
            codes, scales = codec.encode(merged)
            destination.codes[begin:end].copy_(codes)
            sb, se = (begin, end) if base.kind == 'mxfp4' else (begin // 32, end // 32)
            destination.scales[sb:se].copy_(scales)


class MergeCache:
    """Explicit version cache; storage survives refresh for CUDA Graph consumers."""
    def __init__(self, codec=None, block_rows=256, implementation='reference'):
        if implementation not in ('reference', 'triton_exact'):
            raise ValueError('Unknown merged-cache implementation')
        self.codec, self.block_rows = codec, block_rows
        self.implementation = implementation
        self.weight = None
        self.version = None
        self.factor_stamp = None
        self.ready = None
        self.build_count = 0
        self.receipts = []

    @torch.inference_mode(False)
    @torch.no_grad()
    def ensure(self, base, a, b, scale, version):
        stamp = (a.data_ptr(), a._version, b.data_ptr(), b._version, float(scale),
                 base.codes.data_ptr(), base.scales.data_ptr(), tuple(base.shape),
                 base.kind, a.device, a.dtype, b.device, b.dtype)
        if self.version == version and self.weight is not None:
            if self.factor_stamp != stamp:
                raise RuntimeError('Adapter changed without a new explicit policy version')
            if self.ready is not None:
                torch.cuda.current_stream(a.device).wait_event(self.ready)
            return self.weight
        if a.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare merged version before CUDA Graph capture/replay')
        started = time.monotonic()
        if self.weight is None:
            self.weight = PackedWeight(torch.empty_like(base.codes), torch.empty_like(base.scales),
                                       base.kind, base.shape)
        elif (self.weight.shape != base.shape or self.weight.kind != base.kind
              or self.weight.codes.device != base.codes.device
              or self.weight.codes.dtype != base.codes.dtype
              or self.weight.scales.dtype != base.scales.dtype):
            raise RuntimeError('Merged weight geometry changed; rebuild model before graph capture')
        # A failed refresh may have written part of the persistent storage. Never
        # let a later call mistake that partial payload for the previous version.
        self.version, self.factor_stamp = None, None
        implementation = merge_into
        if self.implementation == 'triton_exact':
            from .fast_ptq import merge_into as implementation
        implementation(base, a, b, scale, self.weight, self.codec, self.block_rows)
        if a.is_cuda:
            self.ready = self.ready or torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(a.device))
        self.version, self.factor_stamp = version, stamp
        self.build_count += 1
        self.receipts.append({'version': version, 'build_count': self.build_count,
                              'implementation': self.implementation,
                              'enqueue_wall_s': time.monotonic() - started,
                              'codes_bytes': self.weight.codes.numel() * self.weight.codes.element_size(),
                              'scales_bytes': self.weight.scales.numel() * self.weight.scales.element_size()})
        return self.weight


def bf16_mm(left, right):
    """BF16 operands with FP32 result; explicit CPU reference for isolated tests."""
    with torch.autocast(device_type=left.device.type, enabled=False):
        left, right = left.bfloat16(), right.bfloat16()
        if left.is_cuda:
            return torch.mm(left, right, out_dtype=torch.float32)
        return torch.mm(left.float(), right.float())


def base_bf16(base, codec=None, out=None):
    """Same immutable BF16 operand, without a full CUDA FP32 temporary."""
    if base.codes.is_cuda and (codec is None or type(codec) is NativeCodec):
        from .decode import decode

        return decode(base, torch.bfloat16, out=out)
    value = (codec or NativeCodec(base.kind)).decode(base).bfloat16()
    if out is not None:
        out.copy_(value)
        return out
    return value


def linear_surrogate_vjp(x, a, b, base, grad, scale=1.0, codec=None,
                         needs=(True, True, True), raw_wgrad=False):
    """Selected local BF16 adjoint, also used by grouped/fused projections.

    This models the unquantized factorized linear *derivative*, evaluated at the
    actual merged forward inputs/gradients. It does not replay old nonlinear
    activations, and deliberately has no quantization clipping derivative.
    """
    shape = x.shape
    flat_x = x.reshape(-1, x.shape[-1])
    g = grad.reshape(-1, b.shape[0])
    need_x, need_a, need_b = needs
    da = db = dx = None
    if need_b:
        hidden = bf16_mm(flat_x, a.T).bfloat16()
        db = bf16_mm(g.T, hidden) * scale
        if not raw_wgrad:
            db = db.to(b.dtype)
    dh = (bf16_mm(g, b) * scale).bfloat16() if need_x or need_a else None
    if need_a:
        da = bf16_mm(dh.T, flat_x)
        if not raw_wgrad:
            da = da.to(a.dtype)
    if need_x:
        original = base_bf16(base, codec)
        base_dx = bf16_mm(g, original).bfloat16()
        lora_dx = bf16_mm(dh, a).bfloat16()
        dx = (base_dx.float() + lora_dx.float()).to(x.dtype).reshape(shape)
    return dx, da, db


class _MergedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, base, visible, cache, version, scale):
        packed = cache.ensure(base, a, b, scale, version)
        ctx.save_for_backward(x, a, b)
        ctx.base, ctx.codec, ctx.scale = base, cache.codec or NativeCodec(base.kind), float(scale)
        ctx.version, ctx.cache = version, cache
        ctx.versions = (a._version, b._version)
        return visible(x, packed)

    @staticmethod
    def backward(ctx, grad):
        x, a, b = ctx.saved_tensors
        if ctx.versions != (a._version, b._version) or ctx.cache.version != ctx.version:
            raise RuntimeError('Policy changed between forward and backward')
        dx, da, db = linear_surrogate_vjp(x, a, b, ctx.base, grad, ctx.scale,
                                        ctx.codec, ctx.needs_input_grad[:3])
        return dx, da, db, None, None, None, None, None


def merged_linear(x, a, b, base, visible, cache, version, scale=1.0):
    return _MergedLinear.apply(x, a, b, base, visible, cache, version, scale)
