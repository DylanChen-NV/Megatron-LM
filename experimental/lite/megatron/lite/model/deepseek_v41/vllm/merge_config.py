# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-model merged LoRA contract, independent of trainer and agent algorithms.

This module deliberately has no torch/vLLM import. Launchers can validate a
configuration before allocating GPU resources. Bitwise parity is a measured
property of execution, never implied by selecting this contract.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import PurePath


@dataclass(frozen=True)
class MergeConfig:
    enabled: bool = False
    quantization: str = 'native_ptq'
    backward: str = 'bf16_identity_ste'
    block_rows: int = 256
    publish_implementation: str = 'reference'
    prepare_implementation: str = 'reference'
    validate_native_publish_once: bool = False
    publish_report_dir: str | None = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError('merged_lora.enabled must be a boolean')
        if self.quantization != 'native_ptq':
            raise ValueError('Only the shared native PTQ numerical contract is supported')
        if self.backward != 'bf16_identity_ste':
            raise ValueError('Merged LoRA requires the explicit BF16 identity-STE adjoint')
        if type(self.block_rows) is not int or self.block_rows != 256:
            raise ValueError('Canonical FP32 BA uses fixed 256-row chunks')
        if self.publish_implementation not in ('reference', 'triton_exact'):
            raise ValueError('Unknown merged publisher implementation')
        if self.prepare_implementation not in ('reference', 'triton_exact'):
            raise ValueError('Unknown merged training-prepare implementation')
        if type(self.validate_native_publish_once) is not bool:
            raise TypeError('validate_native_publish_once must be a boolean')
        if self.validate_native_publish_once and self.publish_implementation != 'triton_exact':
            raise ValueError('Native A/B validation requires the triton_exact candidate')
        if self.publish_report_dir is not None and (not isinstance(self.publish_report_dir, str)
                                                   or not PurePath(self.publish_report_dir).is_absolute()):
            raise ValueError('publish_report_dir must be an explicit absolute path')
        if self.validate_native_publish_once and self.publish_report_dir is None:
            raise ValueError('Native A/B validation requires a persistent report directory')

    def fingerprint(self):
        payload = dict(schema=1, quantization=self.quantization, backward=self.backward,
                       block_rows=self.block_rows,
                       forward='Q(DQ(immutable_base)+FP32(scale*BA))')
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def normalize_merge_config(value):
    if value is None:
        return MergeConfig()
    if isinstance(value, MergeConfig):
        return value
    if not isinstance(value, Mapping):
        raise TypeError('merged_lora must be a mapping or MergeConfig')
    return MergeConfig(**dict(value))


def canonical_scale(rank, alpha, observed=None):
    """One alpha/r rule on both sides; reject conflicting module.scale values."""
    if type(rank) is not int or rank <= 0:
        raise ValueError('An active adapter requires a positive integer rank')
    if alpha is not None and (isinstance(alpha, bool) or not isinstance(alpha, (int, float))):
        raise TypeError('LoRA alpha must be finite numeric data')
    value = float(rank if alpha is None else alpha) / rank
    if not math.isfinite(value):
        raise ValueError('Nonfinite LoRA scale')
    if observed is not None:
        if isinstance(observed, bool) or not math.isfinite(float(observed)) or float(observed) != value:
            raise ValueError('Adapter scale disagrees with the shared alpha/r contract')
    return value


def publication_version(versions, requested=None):
    """Publish the restored optimizer epoch, not a fresh process's RPC count."""
    values = list(versions)
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('Publication requires explicit nonnegative model policy epochs')
    if len(set(values)) != 1:
        raise ValueError('Model chunks disagree on the merged policy epoch')
    version = values[0]
    if requested is not None and (type(requested) is not int or requested != version):
        raise ValueError('Requested publication version differs from the actual merged policy epoch')
    return version


class PolicyEpoch:
    """Model-owned cache epoch; only a successful update advances policy weights.

    Explicit restore may move backwards. Invalidation preserves the logical
    version but makes every device-derived cache stale after migration/reload.
    """
    def __init__(self):
        self.version = 0
        self.generation = 0
        self.prepared = None

    @property
    def key(self):
        return self.version, self.generation

    @property
    def needs_prepare(self):
        return self.prepared != self.key

    def complete_prepare(self, key):
        if key != self.key:
            raise RuntimeError('Policy changed while merged weights were being prepared')
        self.prepared = key

    def after_optimizer_step(self, success):
        if type(success) is not bool:
            raise TypeError('Optimizer success must be explicit')
        if success:
            self.version += 1
            self.invalidate()

    def invalidate(self):
        self.generation += 1
        self.prepared = None

    def restore(self, version):
        if type(version) is not int or version < 0:
            raise ValueError('Restored policy version must be a nonnegative integer')
        self.version = version
        self.invalidate()
