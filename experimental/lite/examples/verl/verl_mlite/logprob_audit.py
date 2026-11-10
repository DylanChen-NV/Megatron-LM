# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Independent actual-forward FP32 LP check, without changing old-LP or loss."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_FORWARD_AUDIT = ContextVar('mlite_actual_forward_lp_audit', default=False)


@contextmanager
def forward_audit_scope(enabled):
    """Capture per-call policy without extending legacy loss-factory signatures."""
    if type(enabled) is not bool:
        raise TypeError('Forward audit scope requires an explicit boolean')
    token = _FORWARD_AUDIT.set(enabled)
    try:
        yield
    finally:
        _FORWARD_AUDIT.reset(token)


def forward_audit_enabled():
    return _FORWARD_AUDIT.get()


def accumulate_actor_old(acc: torch.Tensor, observed: torch.Tensor, old: torch.Tensor, mask: torch.Tensor) -> None:
    """Record actual actor vs independent old LP; do not alter loss or gradients."""
    if observed.shape != old.shape or observed.shape != mask.shape:
        raise ValueError('Actor/old LP or response mask shape mismatch')
    if observed.dtype != torch.float32 or old.dtype != torch.float32:
        raise ValueError('Actor/old LP audit requires native FP32 values')
    with torch.no_grad():
        m = mask.bool()
        a, b = observed.detach().contiguous(), old.detach().contiguous()
        acc[0] += ((a.view(torch.int32) != b.view(torch.int32)) & m).sum()
        acc[1] += ((~torch.isfinite(a) | ~torch.isfinite(b)) & m).sum()
        acc[2] += ((mask != 0) & (mask != 1)).sum()
        acc[3] += m.sum()


def _rows(value, name):
    if isinstance(value, (list, tuple)):
        rows = tuple(value)
    elif getattr(value, 'is_nested', False):
        rows = value.unbind(0)
    else:
        raise ValueError(name+' must use explicit unpadded per-sequence rows')
    if any(row.ndim != 1 for row in rows):
        raise ValueError(name+' rows must be one-dimensional')
    return rows


def verify_rollout_forward(actor_logprobs, rollout_logprobs, response_mask, input_ids):
    """Compare next-token actor LPs with rollout response LPs on sampled tokens.

    Actor output is full input length in the model protocol's restored order.
    Rollout LP and mask are response-only, including zero-masked tool tokens.
    Strict shape/dtype checks prevent a convenient cast or truncation from
    hiding packing errors. Dense padded layouts need an explicit adapter.
    """
    actual = _rows(actor_logprobs, 'actor logprobs')
    sampled = _rows(rollout_logprobs, 'rollout logprobs')
    masks = _rows(response_mask, 'response mask')
    inputs = _rows(input_ids, 'input ids')
    if len({len(actual),len(sampled),len(masks),len(inputs)}) != 1:
        raise ValueError('LP audit batch sizes differ')
    tokens, mismatches, max_absdiff = 0, 0, 0.
    with torch.no_grad():
        for a, r, mask, ids in zip(actual, sampled, masks, inputs):
            if a.dtype != torch.float32 or r.dtype != torch.float32:
                raise ValueError('LP audit requires native FP32 values, without casts')
            if a.numel() != ids.numel() or r.numel() != mask.numel():
                raise ValueError('LP audit sequence lengths differ')
            prompt = ids.numel()-r.numel()
            if prompt < 1:
                raise ValueError('LP audit requires a nonempty prompt')
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError('LP audit mask must contain only zero or one')
            selected = mask.bool()
            count = int(selected.sum().item())
            if not count:
                continue
            left = a[prompt-1:ids.numel()-1][selected].contiguous()
            right = r[selected].contiguous()
            if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                raise ValueError('LP audit found nonfinite sampled-token values')
            tokens += count
            mismatches += int((left.view(torch.int32) != right.view(torch.int32)).sum().item())
            max_absdiff = max(max_absdiff,float((left-right).abs().max().item()))
    if mismatches:
        raise RuntimeError('Actual actor-forward vs rollout LP mismatch: {}/{} tokens, max_absdiff={}'.format(
            mismatches,tokens,max_absdiff))
    return dict(tokens=tokens,mismatches=mismatches,max_absdiff=max_absdiff)
