# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Selected integration APIs retain numerical, lifecycle and recovery contracts."""

import asyncio
import inspect
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from verl_mlite.adapter_checkpoint import adapter_state, frozen_identity
from verl_mlite.logprob_audit import accumulate_actor_old


@pytest.mark.parametrize('selected,legacy,expected', [
    ('verl_mlite.rollout.server.MLiteColocateWorkerExtension', 'legacy.Worker',
     'verl_mlite.rollout.server.MLiteColocateWorkerExtension'),
    (None, 'legacy.Worker', 'legacy.Worker'),
    (None, None, 'verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension'),
])
def test_worker_extension_selector_wins_over_legacy_engine_kwargs(selected, legacy, expected):
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    server = vLLMHttpServer.__new__(vLLMHttpServer)
    server.config = OmegaConf.create(dict(worker_extension_class=selected,
        engine_kwargs=dict(vllm=dict(worker_extension_cls=legacy))))
    assert server._get_worker_extension_cls() == expected


def test_explicit_g2_worker_factory_preserves_the_default_class():
    from ka_g2.worker_coverage import G2ActorWorker
    from verl.trainer.ppo.v1.trainer_base import resolve_actor_rollout_worker
    from verl.workers.engine_workers import ActorRolloutRefWorker

    assert resolve_actor_rollout_worker(SimpleNamespace(actor_rollout_ref={})) is ActorRolloutRefWorker
    config = SimpleNamespace(actor_rollout_ref=dict(worker_class='ka_g2.worker_coverage.G2ActorWorker'))
    assert resolve_actor_rollout_worker(config) is G2ActorWorker
    assert issubclass(G2ActorWorker, ActorRolloutRefWorker)


@pytest.mark.parametrize('path', ['builtins.object', 'builtins.print'])
def test_explicit_worker_factory_rejects_unrelated_types(path):
    from verl.trainer.ppo.v1.trainer_base import resolve_actor_rollout_worker

    with pytest.raises(TypeError, match='derive'):
        resolve_actor_rollout_worker(SimpleNamespace(actor_rollout_ref=dict(worker_class=path)))


@pytest.mark.parametrize('configured', [False, True])
def test_initial_publication_callback_precedes_native_publish(monkeypatch, configured):
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.utils import import_utils

    trace = []
    def callback(trainer):
        trace.append(('source_census', trainer.global_steps))

    monkeypatch.setattr(import_utils, 'load_class_from_fqn', lambda path: callback)
    trainer = SimpleNamespace(config=SimpleNamespace(trainer=dict(
        before_initial_weight_publication='test.census' if configured else None)),
        checkpoint_manager=SimpleNamespace(update_weights=lambda step: trace.append(('publish', step))),
        global_steps=2)
    PPOTrainerSync.on_init_end(trainer)
    assert trace == ([('source_census', 2)] if configured else []) + [('publish', 2)]


def test_initial_publication_rejects_an_async_callback(monkeypatch):
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.utils import import_utils

    async def callback(trainer):
        raise AssertionError('Not executed')

    monkeypatch.setattr(import_utils, 'load_class_from_fqn', lambda path: callback)
    trainer = SimpleNamespace(config=SimpleNamespace(trainer=dict(before_initial_weight_publication='test.async')))
    with pytest.raises(TypeError, match='synchronous'):
        PPOTrainerSync.on_init_end(trainer)


@pytest.mark.parametrize('mode', ['delta_sharded', 'other'])
def test_worker_rejects_exclusive_async_before_export(mode):
    from verl.workers.engine_workers import ActorRolloutRefWorker
    from verl_mlite.rollout.exclusive import publication

    engine = SimpleNamespace(engine_config=SimpleNamespace(exclusive_rollout=True))
    engine.weight_publication = lambda **kwargs: publication(engine, **kwargs)
    worker = SimpleNamespace(actor=SimpleNamespace(engine=engine))
    with pytest.raises(ValueError, match='colocated'):
        asyncio.run(inspect.unwrap(ActorRolloutRefWorker.update_weights)(worker, mode=mode))


@pytest.mark.parametrize('mode', ['delta_sharded', 'other'])
def test_default_engine_preserves_async_dispatch_without_rollout_state(mode):
    from verl.workers.engine.base import BaseEngine
    from verl.workers.engine_workers import ActorRolloutRefWorker

    payload = [('weight', torch.ones(1))]
    engine = SimpleNamespace(get_per_tensor_param=lambda: (iter(payload), None))
    engine.weight_publication = lambda **kwargs: BaseEngine.weight_publication(engine, **kwargs)
    calls = []

    async def send(weights, global_steps):
        calls.append((weights if mode == 'delta_sharded' else list(weights), global_steps))
        return {'sent': 1}

    worker = SimpleNamespace(actor=SimpleNamespace(engine=engine), checkpoint_engine=SimpleNamespace(send_weights=send))
    result = asyncio.run(inspect.unwrap(ActorRolloutRefWorker.update_weights)(worker, global_steps=7, mode=mode))
    assert result == {'sent': 1}
    assert calls == [(engine if mode == 'delta_sharded' else payload, 7)]


def test_actor_old_compares_bits_without_changing_gradients():
    actual = torch.tensor([[-0.0, -1.0, -2.0]], requires_grad=True)
    old = torch.tensor([[0.0, -1.0, 9.0]])
    mask = torch.tensor([[1, 1, 0]])
    acc = torch.zeros(4, dtype=torch.int64)
    accumulate_actor_old(acc, actual, old, mask)
    assert acc.tolist() == [1, 0, 0, 2]
    actual.sum().backward()
    assert torch.equal(actual.grad, torch.ones_like(actual))
    with pytest.raises(ValueError, match='shape'):
        accumulate_actor_old(acc, actual, old[:, :1], mask)
    with pytest.raises(ValueError, match='FP32'):
        accumulate_actor_old(acc, actual.to(torch.bfloat16), old, mask)


def test_publish_diagnostic_flag_does_not_change_the_numerical_contract(tmp_path):
    from dataclasses import replace

    from megatron.lite.model.deepseek_v41.vllm.merge_config import MergeConfig

    config = MergeConfig(enabled=True, publish_implementation='triton_exact', publish_report_dir=str(tmp_path))
    assert config.validate_native_publish_once is False
    assert config.fingerprint() == replace(config, validate_native_publish_once=True).fingerprint()


def test_adapter_selection_and_frozen_identity(tmp_path):
    frozen = SimpleNamespace(data=torch.ones(3))
    lora = SimpleNamespace(data=torch.ones(2, requires_grad=True))
    state = {'layers.20.lora_a': lora, 'layers.20.base': frozen, 'extra': object()}
    assert adapter_state(state) == {'layers.20.lora_a': lora}
    assert state['layers.20.base'] is frozen
    with pytest.raises(ValueError, match='non-adapter'):
        adapter_state({'base': lora})
    with pytest.raises(ValueError, match='empty'):
        adapter_state({'base': frozen})
    frozen_identity(str(tmp_path), 'a' * 64, saving=True)
    frozen_identity(str(tmp_path), 'a' * 64, saving=False)
    with pytest.raises(ValueError, match='mismatch'):
        frozen_identity(str(tmp_path), 'b' * 64, saving=False)


def test_explicit_server_weights_image_order_and_default_isolation():
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    original = (vLLMHttpServer.wake_up, vLLMHttpServer._sleep_hybrid, vLLMHttpServer._get_worker_extension_cls)
    from verl_mlite.rollout.server import MLiteVLLMHttpServer

    trace = []
    server = MLiteVLLMHttpServer.__new__(MLiteVLLMHttpServer)
    server.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='deepseek_v41'), lora_rank=32, lora=dict(rank=32, merge=True)
    )
    server.config = SimpleNamespace(
        custom=dict(
            ds41_lora_sleep_mode='weights_image',
            ds41_weights_image_dir='/node-local/image',
            ds41_weights_image_chunk_mib=64,
            ds41_weights_image_readers=8,
            ds41_weights_image_verify=True,
            ds41_weights_image_host_mib=0,
        )
    )

    async def sleep(level):
        trace.append(('sleep', level))

    async def reset():
        trace.append(('reset_encoder',))

    async def all_workers(method, *args):
        trace.append((method,))
        return [{'bytes': 128}]

    server.engine = SimpleNamespace(sleep=sleep, reset_encoder_cache=reset)
    server._all_workers = all_workers
    asyncio.run(server._sleep_hybrid())
    asyncio.run(server._sleep_hybrid())
    assert trace == [('mlite_weights_image_dump',), ('sleep', 2), ('reset_encoder',), ('sleep', 2), ('reset_encoder',)]
    assert server._mlite_image_pending is True
    assert server._get_wake_up_tags() == ['weights', 'kv_cache']
    assert original == (vLLMHttpServer.wake_up, vLLMHttpServer._sleep_hybrid, vLLMHttpServer._get_worker_extension_cls)


@pytest.mark.parametrize('mode', ['weights_image', 'weights_reload'])
def test_keep_initial_base_is_explicit_and_once(mode):
    from verl_mlite.rollout.server import MLiteVLLMHttpServer

    trace = []
    server = MLiteVLLMHttpServer.__new__(MLiteVLLMHttpServer)
    server.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='deepseek_v41'), lora_rank=32,
        lora=dict(rank=32, merge=(mode == 'weights_image'))
    )
    server.config = SimpleNamespace(custom=dict(ds41_lora_sleep_mode=mode, ds41_keep_initial_base=True))
    server._image_args = lambda: ('/node-local/image', 64 << 20, 8, True, 0)

    async def sleep(level):
        trace.append(('sleep', level))

    async def release():
        trace.append(('release_kv',))

    async def reset():
        trace.append(('reset_encoder',))

    async def workers(method, *args):
        trace.append((method,))
        return [dict(bytes=128)]

    server.engine = SimpleNamespace(sleep=sleep, release_kv_cache_memory=release, reset_encoder_cache=reset)
    server._all_workers = workers
    asyncio.run(server._sleep_hybrid())
    assert trace == [('sleep', 0), ('release_kv',), ('reset_encoder',)]
    assert not getattr(server, '_mlite_image_written', False)
    asyncio.run(server._sleep_hybrid())
    expected = [('mlite_weights_image_dump',)] if mode == 'weights_image' else []
    assert trace[3:] == expected + [('sleep', 2), ('reset_encoder',)]


@pytest.mark.parametrize('value', ['1', 1, None])
def test_keep_initial_base_rejects_untyped_flags(value):
    from verl_mlite.rollout.server import MLiteVLLMHttpServer

    server = MLiteVLLMHttpServer.__new__(MLiteVLLMHttpServer)
    server._adapter_sleep_mode = lambda: 'weights_image'
    server.config = SimpleNamespace(custom=dict(ds41_keep_initial_base=value))
    with pytest.raises(TypeError, match='boolean'):
        asyncio.run(server._sleep_hybrid())


def test_explicit_worker_rejects_foreign_contract_without_global_install():
    from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

    original = vLLMColocateWorkerExtension.update_weights_from_ipc
    from verl_mlite.rollout.server import MLiteColocateWorkerExtension

    worker = object.__new__(MLiteColocateWorkerExtension)
    worker.model_runner = SimpleNamespace(model=SimpleNamespace())
    with pytest.raises(ValueError, match='unrelated'):
        worker.update_weights_from_ipc({'_mlite_ds41': {}}, base_sync_done=True)
    assert vLLMColocateWorkerExtension.update_weights_from_ipc is original


def test_native_checkpoint_filter_keeps_original_sharded_state_method():
    from megatron.lite.primitive.ckpt.distckpt import _model_sharded_state_dict

    chunk = torch.nn.Linear(2, 2)
    frozen = SimpleNamespace(data=torch.ones(2))
    lora = SimpleNamespace(data=torch.ones(2, requires_grad=True))

    def state():
        return {'x.lora_b': lora, 'x.base': frozen}

    chunk.sharded_state_dict = state
    filtered = _model_sharded_state_dict(chunk, adapter_state)
    assert filtered == {'model': {'x.lora_b': lora}}
    assert chunk.sharded_state_dict is state
    assert _model_sharded_state_dict(chunk)['model']['x.base'] is frozen
