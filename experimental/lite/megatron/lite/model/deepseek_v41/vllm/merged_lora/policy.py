# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Model-owned lifecycle; no global controller registry or method replacements."""
import weakref

import torch

from ..merge_config import PolicyEpoch, canonical_scale
from .attention import AttentionState
from .moe import MoEState


class MergedPolicy:
    def __init__(self, model, lora_config, merge_config):
        self.model = weakref.ref(model)
        self.lora_config = lora_config
        self.config = merge_config
        self.epoch = PolicyEpoch()
        self.states = []

    def _create_states(self):
        model = self.model()
        if model is None:
            raise RuntimeError('Merged policy outlived its model')
        cfg = self.lora_config
        for module in model.modules():
            if hasattr(module, 'scale') and (hasattr(module, 'lora_a') or hasattr(module, 'fc1_lora_a')):
                canonical_scale(cfg.rank, cfg.alpha, module.scale)
        attached = []
        # Targets come from actual configured adapter owners, never a fixed
        # layer count or an assumed EP placement.
        try:
            for block in model.layers.values():
                attention = block.attention
                names = ('wq_a', 'wkv', 'wq_b', 'wo_a', 'wo_b')
                active = [getattr(attention, n + '_lora', None) is not None for n in names]
                if any(active):
                    if not all(active):
                        raise NotImplementedError('Initial merged attention requires all five projection targets')
                    state = AttentionState(attention, prepare_implementation=self.config.prepare_implementation)
                    attached.append((attention, state))
                owner = block.ffn
                shared = owner.shared_experts
                routed = getattr(owner.experts, 'lora', None)
                shared_active = [getattr(shared, n + '_lora', None) is not None for n in ('w1','w3','w2')]
                if routed is not None or any(shared_active):
                    if routed is None or not all(shared_active):
                        raise NotImplementedError('Initial merged MoE requires routed and all shared expert targets')
                    attached.append((owner, MoEState(owner, prepare_implementation=self.config.prepare_implementation)))
            if not attached:
                raise ValueError('Merged policy selected but no supported adapters were found')
        except Exception:
            # Do not publish a partially constructed model policy.
            attached.clear()
            raise
        for owner, state in attached:
            owner._merged_lora_state = state
        self.states = [state for _, state in attached]

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare(self):
        if not self.epoch.needs_prepare:
            return
        key = self.epoch.key
        if not self.states:
            self._create_states()
        active=[state.is_active() for state in self.states]
        if not any(active):
            return  # standard disable_lora_adapters() reference-model scope
        if not all(active):
            raise NotImplementedError('Mixed runtime adapter scopes require a separately versioned policy')
        for state in self.states:
            state.prepare(key)
        self.epoch.complete_prepare(key)

    def after_optimizer_step(self, success):
        self.epoch.after_optimizer_step(success)

    def adapter_contract(self):
        cfg=self.lora_config
        return dict(rank=cfg.rank,scale=canonical_scale(cfg.rank,cfg.alpha),
                    dropout=cfg.dropout,layers=None if cfg.layers is None else list(cfg.layers),
                    targets=sorted(cfg.target_modules))

    def release_derived(self):
        """Release GPU-only encodings instead of parking them in host memory."""
        for state in self.states:
            owner = state.attention if isinstance(state, AttentionState) else state.owner
            if getattr(owner, '_merged_lora_state', None) is state:
                del owner._merged_lora_state
        self.states.clear()
        self.epoch.invalidate()

    def restore(self, version):
        self.release_derived()
        self.epoch.restore(version)
