# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Actual merged-policy attestation, independent of agent and training algorithms.

No fabricated adapter registration: merged serving has no active vLLM LoRA ID.
Callers bind the verified version/manifest/base to their own policy identity.
"""
import copy
import os


def merged_worker_state(worker):
    runner = worker.model_runner
    writer = getattr(runner, '_mlite_merged_writer', None)
    manager = getattr(runner, 'lora_manager', None)
    return dict(ack=copy.deepcopy(getattr(runner, '_mlite_ds41_adapter_ack', None)),
        loaded_adapter_ids=[] if manager is None else sorted(manager.list_adapters()),
        merged_policy=None if writer is None else writer.active_policy(),
        lora_execution_enabled=runner.vllm_config.lora_config is not None,
        pid=os.getpid(), device=str(worker.device))


def validate_merged_worker(worker, base_manifest_sha256):
    ack = worker.get('ack') or {}
    loaded = worker.get('merged_policy') or {}
    if (ack.get('mode') != 'merged_native_weights' or ack.get('finished') is not True
            or type(ack.get('staging_current')) is not int or ack['staging_current'] != 0
            or worker.get('lora_execution_enabled') is not False
            or worker.get('loaded_adapter_ids') != []
            or loaded.get('mode') != 'merged_native_weights'
            or loaded.get('native_address_check') != 'passed'):
        raise ValueError('Merged policy not active; unmerged/base fallback forbidden')
    for key in ('policy_version', 'manifest_sha256', 'base_manifest_sha256', 'contract_sha256'):
        if loaded.get(key) != ack.get(key):
            raise ValueError('Loaded merged policy and receiver ACK disagree: '+key)
    version = ack.get('policy_version')
    if type(version) is not int or version < 0:
        raise ValueError('Merged policy has no native version')
    for key in ('manifest_sha256', 'base_manifest_sha256', 'contract_sha256'):
        value = ack.get(key)
        if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Merged policy has no valid '+key)
    if ack['base_manifest_sha256'] != base_manifest_sha256:
        raise ValueError('Merged policy loaded a different frozen base')
    return copy.deepcopy(loaded)


def validate_bound_merged(loaded, identity):
    if (loaded.get('mode') != 'merged_native_weights'
            or loaded.get('native_address_check') != 'passed'):
        raise ValueError('No active merged policy attestation')
    for actual, expected in (('policy_version', 'adapter_version'),
                             ('manifest_sha256', 'adapter_sha256'),
                             ('base_manifest_sha256', 'base_manifest_sha256')):
        if loaded.get(actual) != identity.get(expected):
            raise ValueError('Merged policy and bound identity disagree: '+actual)


def invalidate_merged_policy(runner):
    """Invalidate before restoring bytes, so stale receipts can never authorize base weights."""
    writer = getattr(runner, '_mlite_merged_writer', None)
    if writer is not None:
        writer.restore()
        runner._mlite_ds41_adapter_ack = None
