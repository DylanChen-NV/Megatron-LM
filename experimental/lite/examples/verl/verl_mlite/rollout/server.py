# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Config-selected MLite server and worker extension; no runtime method replacement.

The supported vLLM dependency is pinned by the recipe. These adapters own the
native IPC and storage-layout boundary, not the algorithm or agent loop.
"""

import json
import os
import socket
from time import perf_counter
from typing import Any

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
from verl_mlite.rollout.ds41_policy import lora_sleep_mode


class MLiteColocateWorkerExtension(vLLMColocateWorkerExtension):
    """Dispatch the explicit DS4.1 adapter contract through native IPC."""

    def update_weights_from_ipc(
        self, peft_config: dict | None = None, base_sync_done: bool = False, use_shm: bool = False
    ) -> Any:
        if not peft_config or '_mlite_ds41' not in peft_config:
            return super().update_weights_from_ipc(peft_config, base_sync_done, use_shm)
        if not type(self.model_runner.model).__name__.startswith('DeepseekV41'):
            raise ValueError('DS4.1 adapter metadata targets an unrelated model')
        if not base_sync_done:
            raise ValueError('DS4.1 adapters require the frozen release base already loaded')
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
            BucketedWeightReceiver,
        )
        from verl_mlite.rollout.ds41_lora import receive_adapter

        device = self.device if self.device is not None else self.model_runner.device
        receiver = BucketedWeightReceiver(zmq_handle=self._get_zmq_handle(), device=device, use_shm=use_shm)
        acknowledgement = receive_adapter(receiver, self.model_runner, peft_config)
        print(
            'MLITE_ADAPTER_RECEIVER '
            + json.dumps(dict(host=socket.gethostname(), pid=os.getpid(), **acknowledgement)),
            flush=True,
        )
        return acknowledgement

    def mlite_weights_image_dump(self, directory: str, chunk_bytes: int, host_bytes: int) -> dict:
        from verl_mlite.rollout.weights_image import dump

        return dump(self, directory, chunk_bytes, host_bytes)

    def mlite_weights_image_restore(self, directory: str, chunk_bytes: int, readers: int, verify: bool) -> dict:
        from verl_mlite.rollout.weights_image import restore

        return restore(self, directory, chunk_bytes, readers, verify)


class MLiteVLLMHttpServer(vLLMHttpServer):
    """Keep the configured native DS4.1 sleep/wake lifecycle local to this server."""

    def _adapter_sleep_mode(self):
        return lora_sleep_mode(self.model_config, self.config.custom, lora_as_adapter=self.lora_as_adapter)

    def _image_args(self):
        custom = self.config.custom
        verify = custom['ds41_weights_image_verify']
        if type(verify) is not bool:
            raise TypeError('ds41_weights_image_verify must be a boolean')
        return (
            custom['ds41_weights_image_dir'],
            int(custom['ds41_weights_image_chunk_mib']) << 20,
            int(custom['ds41_weights_image_readers']),
            verify,
            int(custom['ds41_weights_image_host_mib']) << 20,
        )

    async def _all_workers(self, method, *args):
        replies = await self.engine.engine_core.call_utility_all_async('collective_rpc', method, None, args, {})
        if len(replies) != self.config.data_parallel_size or any(
            not isinstance(reply, list) or len(reply) != self.config.tensor_model_parallel_size for reply in replies
        ):
            raise RuntimeError(f'DS4.1 {method} engine census differs: {replies!r}')
        return [receipt for reply in replies for receipt in reply]

    async def _sleep_hybrid(self):
        mode = self._adapter_sleep_mode()
        keep_initial = self.config.custom.get('ds41_keep_initial_base', False)
        if type(keep_initial) is not bool:
            raise TypeError('ds41_keep_initial_base must be a boolean')
        if (
            keep_initial
            and mode in ('weights_reload', 'weights_image')
            and not getattr(self, '_mlite_initial_sleep_done', False)
        ):
            self._mlite_initial_sleep_done = True
            await self.engine.sleep(level=0)
            await self.engine.release_kv_cache_memory()
            await self.engine.reset_encoder_cache()
            return
        if mode == 'kv_only':
            await self.engine.sleep(level=0)
            await self.engine.release_kv_cache_memory()
            await self.engine.reset_encoder_cache()
        elif mode == 'weights_cpu':
            await self.engine.sleep(level=1)
            await self.engine.reset_encoder_cache()
        elif mode == 'weights_image':
            if not getattr(self, '_mlite_image_written', False):
                directory, chunk, _, _, host = self._image_args()
                self._mlite_image_dump = await self._all_workers('mlite_weights_image_dump', directory, chunk, host)
                self._mlite_image_written = True
            await self.engine.sleep(level=2)
            self._mlite_image_pending = True
            await self.engine.reset_encoder_cache()
        elif mode == 'weights_reload':
            await self.engine.sleep(level=2)
            self._mlite_reload_pending = True
            await self.engine.reset_encoder_cache()
        else:
            await super()._sleep_hybrid()

    def _get_wake_up_tags(self):
        mode = self._adapter_sleep_mode()
        if mode in ('weights_cpu', 'weights_reload', 'weights_image'):
            return ['weights', 'kv_cache']
        return ['kv_cache'] if mode == 'kv_only' else super()._get_wake_up_tags()

    async def wake_up(self, tags: list[str] | None = None) -> Any:
        started = perf_counter()
        if getattr(self, '_mlite_image_pending', False):
            rest = [tag for tag in (tags or self._get_wake_up_tags()) if tag != 'weights']
            await super().wake_up(tags=['weights'])
            restored = await self._all_workers('mlite_weights_image_restore', *self._image_args()[:4])
            result = await super().wake_up(tags=rest) if rest else None
            self._verl_mlite_image_receipt = dict(
                engines=len(restored),
                seconds=perf_counter() - started,
                restore=restored,
                dump=self._mlite_image_dump,
                adapter_reinstall_required=True,
            )
            import json

            print('MLITE_WEIGHTS_IMAGE ' + json.dumps(self._verl_mlite_image_receipt), flush=True)
            self._mlite_image_pending = False
            return result
        pending = getattr(self, '_mlite_reload_pending', False)
        if pending:
            tags = list(dict.fromkeys(['weights', *(tags or self._get_wake_up_tags())]))
        result = await super().wake_up(tags=tags)
        if pending:
            await self._all_workers('reload_weights')
            self._mlite_reload_pending = False
        return result
