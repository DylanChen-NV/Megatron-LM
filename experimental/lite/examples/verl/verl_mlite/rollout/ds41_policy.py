# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Configuration-only DS4.1 LoRA residency policy, shared by both forward modes.

Merged serving disables vLLM's adapter execution, but still transfers adapters.
It therefore needs the same explicit weights-image lifecycle as unmerged LoRA;
the generic full-weight sleep path cannot restore an adapter-only publication.
"""


def lora_sleep_mode(model_config, custom, *, lora_as_adapter):
    if getattr(model_config.hf_config, 'model_type', None) != 'deepseek_v41':
        return None
    lora = model_config.lora
    rank = lora.get('rank', 0) or getattr(model_config, 'lora_rank', 0)
    merged = bool(rank > 0 and lora.get('merge', False))
    if not (lora_as_adapter or merged):
        return None
    mode = (custom or {}).get('ds41_lora_sleep_mode', 'kv_only')
    if mode not in ('kv_only', 'weights_cpu', 'weights_reload', 'weights_image'):
        raise ValueError('Unknown DS4.1 LoRA sleep mode: '+str(mode))
    if merged and mode != 'weights_image':
        raise ValueError('Merged DS4.1 currently requires explicit weights_image residency')
    return mode
