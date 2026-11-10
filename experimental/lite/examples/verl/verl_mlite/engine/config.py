# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Config objects for the Verl MLite Megatron Lite engine."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from verl.workers.config.engine import EngineConfig


@dataclass
class MegatronLiteEngineConfig(EngineConfig):
    """Minimal VERL-facing config for the external Megatron Lite engine."""

    strategy: str = "mlite"
    custom_backend_module: str | None = "verl_mlite.engine.mlite_engine"
    model_name: str = "auto"
    impl: str = "lite"

    tp: int = 1
    etp: int | None = None
    ep: int = 1
    pp: int = 1
    vpp: int = 1
    cp: int = 1

    attention_backend_override: str | None = "flash"
    router_aux_loss_coef: float | None = None
    cross_entropy_fusion: bool | None = None
    export_dtype: str | None = "bfloat16"
    qat: dict[str, Any] = field(default_factory=dict)
    resync_format: str | None = None
    resync_config: dict[str, Any] = field(default_factory=dict)
    router_replay_mode: str = "disabled"
    grad_offload: bool = False
    exclusive_rollout: bool = False
    # Model-declared immutable non-parameter Tensor caches only. No default
    # retention; numerical/parameter offload behavior is otherwise unchanged.
    exclusive_resident_tensor_attributes: list[str] = field(default_factory=list)
    load_hf_weights: bool = True
    verify_rollout_logprob: bool = False
    record_actor_old_logprob: bool = False
    checkpoint_adapter_only: bool = False
    impl_cfg: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        attributes = self.exclusive_resident_tensor_attributes
        if isinstance(attributes, str) or not isinstance(attributes, Sequence):
            raise TypeError('exclusive_resident_tensor_attributes must be a sequence of attribute names')
        if any(not isinstance(name, str) or not name.isidentifier() for name in attributes):
            raise ValueError('Resident Tensor attributes must be valid single attribute names')
        if len(set(attributes)) != len(attributes):
            raise ValueError('Resident Tensor attributes must not be duplicated')
        if attributes and not self.exclusive_rollout:
            raise ValueError('Static Tensor retention requires exclusive_rollout')
        object.__setattr__(self, 'exclusive_resident_tensor_attributes', list(attributes))
        if self.strategy != "mlite":
            raise ValueError(
                f"MegatronLiteEngineConfig expects strategy='mlite', got {self.strategy!r}"
            )
        if self.custom_backend_module:
            importlib.import_module(self.custom_backend_module)
        if self.resync_format is not None:
            from megatron.lite.runtime.contracts.weights import ResyncFormat

            object.__setattr__(self, "resync_format", ResyncFormat.parse(self.resync_format).value)
        if not isinstance(self.resync_config, Mapping):
            raise TypeError("resync_config must be a mapping")
        object.__setattr__(self, "resync_config", dict(self.resync_config))
        if not isinstance(self.qat, Mapping):
            raise TypeError("qat must be a mapping")
        object.__setattr__(self, "qat", dict(self.qat))
        if self.resync_config and self.resync_format is None:
            raise ValueError("resync_config requires resync_format")
        if self.qat.get("enable", False) and self.resync_format is not None:
            raise ValueError("qat online export and native resync_format are mutually exclusive")
        if self.router_replay_mode not in ("disabled", "R3"):
            raise ValueError(
                "MegatronLiteEngine supports router_replay_mode='disabled' or 'R3', "
                f"got {self.router_replay_mode!r}"
            )
