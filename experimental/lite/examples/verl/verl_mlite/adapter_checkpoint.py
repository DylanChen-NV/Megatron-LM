# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Select adapter shards through native checkpoint APIs, without method replacement."""

import json
from pathlib import Path


def adapter_state(state: dict) -> dict:
    """Keep native trainable LoRA shards; reject unrelated trainable parameters."""
    kept = {}
    for name, shard in state.items():
        if getattr(getattr(shard, 'data', None), 'requires_grad', False):
            if not any(part == 'lora' or 'lora_' in part for part in name.split('.')):
                raise ValueError(f'Unexpected non-adapter trainable checkpoint state: {name}')
            kept[name] = shard
    if not kept:
        raise ValueError('No native adapter shards found; refusing empty checkpoint')
    return kept


def frozen_identity(directory: str, base_manifest: str, *, saving: bool) -> None:
    """Write or validate the same identity sidecar as existing adapter checkpoints."""
    if not isinstance(base_manifest, str) or len(base_manifest) != 64:
        raise ValueError('Adapter checkpoint requires a frozen base manifest')
    int(base_manifest, 16)
    identity = dict(base_manifest_sha256=base_manifest, kind='native_core_adapter_optimizer_rng')
    path = Path(directory) / 'frozen-base-identity.json'
    if saving:
        pending = path.with_suffix('.json.pending')
        pending.write_text(json.dumps(identity, indent=2))
        pending.replace(path)
    elif json.loads(path.read_bytes()) != identity:
        raise ValueError('Resume frozen-base manifest mismatch')
