# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Park the actor before native hybrid rollout wake; reuse engine storage moves."""
import gc
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

import torch


def guard(ok, name, report):
    """Memory guards warn by default; ``MLITE_EXCLUSIVE_GUARD=raise`` makes them fatal."""
    if ok:
        return
    mode = os.environ.get('MLITE_EXCLUSIVE_GUARD', 'warn')
    if mode == 'raise':
        raise AssertionError(name, report)
    if mode != 'warn':
        raise ValueError(f'MLITE_EXCLUSIVE_GUARD must be warn or raise, got {mode!r}')
    print('MLITE_EXCLUSIVE_GUARD_WARN ' + json.dumps(dict(guard=name, **report)), flush=True)


def _tensor_version(value):
    try:
        return value._version
    except RuntimeError:
        # Inference tensors have no version counter. Report this limitation;
        # model-declared immutability and real actor/rollout LP audits still apply.
        return None


def retained_static_storage(engine):
    """Validate retained references and report unique actual CUDA storage bytes.

    A version check catches ordinary Torch in-place mutations, not arbitrary
    external CUDA writes. This is bookkeeping, not a substitute for LP parity.
    """
    storages = {}
    entries = getattr(engine, '_exclusive_retained_static', ())
    unversioned = 0
    for module, name, original, version in entries:
        value = getattr(module, name)
        if value is not original or not value.is_cuda or value.requires_grad:
            raise RuntimeError('Retained static Tensor reference/device/grad changed: ' + name)
        current = _tensor_version(value)
        if current != version:
            raise RuntimeError('Retained static Tensor version changed: ' + name)
        unversioned += current is None
        storage = value.untyped_storage()
        storages[(str(value.device), storage.data_ptr())] = storage.nbytes()
    return dict(retained_static_cuda_bytes=sum(storages.values()),
        retained_static_tensor_references=len(entries), retained_static_storages=len(storages),
        retained_static_unversioned_references=unversioned)


def record(engine, phase):
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    report = dict(
        phase=phase,
        pid=os.getpid(),
        allocated_bytes=allocated,
        max_allocated_bytes=torch.cuda.max_memory_allocated(),
        max_reserved_bytes=torch.cuda.max_memory_reserved(),
        reserved_bytes=torch.cuda.memory_reserved(),
        free_bytes=torch.cuda.mem_get_info()[0],
        total_bytes=torch.cuda.mem_get_info()[1],
    )
    import pynvml

    pynvml.nvmlInit()
    process_bytes = 0
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if process.pid == os.getpid():
                process_bytes += process.usedGpuMemory
    report['process_GPU_bytes'] = process_bytes
    # NVML includes native communication/runtime allocations outside Torch's
    # allocator. Do not claim an unsupported split between individual libraries.
    report['non_torch_unclassified_bytes'] = max(0, process_bytes - report['reserved_bytes'])
    report['torch_inactive_reserved_bytes'] = report['reserved_bytes'] - allocated
    static = retained_static_storage(engine)
    report.update(static)
    retained = static['retained_static_cuda_bytes']
    # Full-model rollout measured ~117 GiB; conservatively reserve 128 GiB.
    # Keep 16 GiB genuinely free even with actor's native process buffers.
    rollout_budget = 128 * 2**30
    margin = 16 * 2**30
    report['rollout_peak_budget_bytes'] = rollout_budget
    report['required_free_margin_bytes'] = margin
    print('MLITE_EXCLUSIVE_ACTOR ' + json.dumps(report), flush=True)
    if phase == 'before_rollout_wake':
        process_guard = 'ACTOR_NONSTATIC_PROCESS_RESIDENCY_ABOVE_16GIB' if retained else 'ACTOR_PROCESS_RESIDENCY_ABOVE_16GIB'
        allocation_guard = 'ACTOR_NONSTATIC_GPU_RESIDENCY_ABOVE_4GIB' if retained else 'ACTOR_GPU_RESIDENCY_ABOVE_4GIB'
        guard(process_bytes - retained <= 16 * 2**30, process_guard, report)
        guard(allocated - retained <= 4 * 2**30, allocation_guard, report)
        guard(retained <= allocated, 'STATIC_RESIDENCY_ACCOUNTING', report)
        guard(
            process_bytes + rollout_budget + margin <= report['total_bytes'],
            'ACTOR_ROLLOUT_CAPACITY_BUDGET',
            report,
        )
        guard(report['free_bytes'] >= rollout_budget + margin, 'ROLLOUT_WAKE_FREE_MARGIN', report)

        # Core DDP keeps CUDA parameter views with zero-sized storage while
        # their actual bytes live in pinned CPU buffer copies.
        def resident(value):
            if value.device.type != 'cuda':
                return 0
            if hasattr(value, 'codes') and hasattr(value, 'scale'):
                return resident(value.codes) + resident(value.scale)
            return value.untyped_storage().nbytes()

        guard(
            not any(resident(p) for p in engine.module.parameters()),
            'ACTOR_PARAMETER_RESIDENT',
            report,
        )
        guard(
            not any(resident(b) for _, b in engine.module.named_buffers()),
            'ACTOR_BUFFER_RESIDENT',
            report,
        )


def extra_storage(engine, device):
    """Move non-DDP buffers/attributes too; frozen native codes stay native."""
    attributes = tuple(getattr(getattr(engine, 'engine_config', None),
                               'exclusive_resident_tensor_attributes', ()))
    previous = getattr(engine, '_exclusive_static_policy', attributes)
    if previous != attributes:
        raise RuntimeError('Static Tensor retention policy changed during an engine lifetime')
    engine._exclusive_static_policy = attributes
    retained_static_storage(engine)
    if device == 'cpu':
        paths = list(getattr(engine, '_exclusive_extra_storage', ()))
        retained = []
        for module in engine.module.modules():
            if any(name in module._parameters or name in module._buffers for name in attributes):
                raise ValueError('Static retention only supports non-parameter, non-buffer Tensor attributes')
            for name, value in list(module._buffers.items()):
                if value is not None and value.is_cuda:
                    paths.append((module, name, True))
                    module._buffers[name] = value.to('cpu')
            for name, value in list(vars(module).items()):
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    if name in attributes:
                        if value.requires_grad:
                            raise ValueError('A retained immutable Tensor must not require gradients: ' + name)
                        retained.append((module, name, value, _tensor_version(value)))
                        continue
                    paths.append((module, name, False))
                    setattr(module, name, value.to('cpu'))
        engine._exclusive_extra_storage = paths
        engine._exclusive_retained_static = retained
    else:
        for module, name, buffer in getattr(engine, '_exclusive_extra_storage', ()):
            if buffer:
                module._buffers[name] = module._buffers[name].to(device)
            else:
                setattr(module, name, getattr(module, name).to(device))
        engine._exclusive_extra_storage = []
    retained_static_storage(engine)


def clear_deployment_scratch(engine):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefix = 'megatron.lite.model.deepseek_v41.vllm.'
    lora = sys.modules.get(prefix + 'lora')
    if lora is not None:
        lora.invalidate_scaled_b(engine.module, release=True)
    weights = sys.modules.get(prefix + 'weights')
    if weights is not None:
        weights.clear(enabled=False)
    for name, attr in [('batching', '_PACKED'), ('experts', '_BUFFERS')]:
        module = sys.modules.get(prefix + name)
        if module is not None:
            getattr(module, attr).clear()


def consume_host_snapshot(engine):
    for name in ('_exclusive_adapter_snapshot', '_exclusive_initial_adapter'):
        cached = getattr(engine, name, None)
        if cached is not None:
            setattr(engine, name, None)
            return iter(cached[0]), cached[1]
    return None


@contextmanager
def publication(engine: Any, *, mode: str, base_sync_done: bool, layered_summon: bool) -> Iterator[dict[str, float | int]]:
    """Explicit engine lifecycle; native worker sync and ACK remain authoritative."""
    measurements = {}
    started = perf_counter()
    if not getattr(engine.engine_config, 'exclusive_rollout', False):
        yield measurements
        return
    try:
        if mode != 'naive' or not base_sync_done:
            raise ValueError('Exclusive actor requires native colocated adapter-only sync')
        if engine.is_param_offload_enabled:
            raise ValueError('Exclusive actor uses explicit boundaries, not auto param_offload')
        if getattr(engine, '_exclusive_adapter_snapshot', None) is not None:
            raise RuntimeError('Unconsumed exclusive adapter snapshot')
        weights, peft = engine.get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=True
        )
        if peft is None:
            raise ValueError('Exclusive actor supports adapter-only publication')
        owned = list(weights)
        if not owned or any(value.device.type != 'cpu' for _, value in owned):
            raise ValueError('Adapter snapshot must own host storage before actor offload')
        engine._exclusive_adapter_snapshot = (owned, peft)
        measurements['adapter_export_snapshot_seconds'] = perf_counter() - started
        measurements['adapter_payload_bytes'] = sum(value.numel() * value.element_size() for _, value in owned)
        try:
            offload_started = perf_counter()
            record(engine, 'actor_before_offload')
            engine.to('cpu', model=True, optimizer=True, grad=True)
            engine._exclusive_actor_offloaded = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            record(engine, 'before_rollout_wake')
            measurements['actor_offload_seconds'] = perf_counter() - offload_started
            # One server wake restores all DEP workers. Every actor rank
            # must be parked before the first caller wakes that shared server.
            barrier_started = perf_counter()
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            measurements['actor_park_barrier_seconds'] = perf_counter() - barrier_started
            # VERL invokes its native sync inside this context; the export
            # consumes the host snapshot without onloading actor parameters.
            yield measurements
        finally:
            engine._exclusive_adapter_snapshot = None
    finally:
        measurements['scope_seconds'] = perf_counter() - started
