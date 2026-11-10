# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Explicit MLite sender with the accepted two-slot prefetch and byte alignment."""

import queue
import threading
from collections.abc import AsyncIterable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import perf_counter

import torch
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender


class _SyncBucketProducer:
    """Pack one sender bucket at a time into a caller-owned staging slot."""

    def __init__(self, weights, bucket_size: int):
        from verl_mlite.rollout.layer_cluster import resync_layer_cluster_key

        self._weights = iter(weights)
        self._bucket_size = bucket_size
        self._pending = None
        self._exhausted = False
        self._layer_cluster_key = resync_layer_cluster_key

    def next_bucket(self, staging):
        import torch

        if staging.device.type == "cuda":
            torch.cuda.set_device(staging.device)
        if self._exhausted:
            return "eof", None, None, 0, None, True

        offset = 0
        bucket_meta = {}
        bucket_layer_key = None
        while True:
            try:
                if self._pending is None:
                    name, weight = next(self._weights)
                else:
                    name, weight = self._pending
                    self._pending = None
            except StopIteration:
                self._exhausted = True
                if not bucket_meta:
                    return "eof", None, None, 0, None, True
                break

            layer_key = self._layer_cluster_key(name)
            if bucket_meta and bucket_layer_key is not None and layer_key != bucket_layer_key:
                self._pending = (name, weight)
                break

            # Fix-A (resync IPC byte-alignment): pad every tensor's start
            # offset up to an 8-byte boundary. The receiver reconstructs each
            # tensor as ``buffer[offset:offset+size].view(dtype)``, and
            # ``Tensor.view(dtype)`` requires the byte ``storage_offset`` to be
            # divisible by ``dtype.itemsize``. A pure BF16/FP32 stream keeps
            # every offset even, so it never trips (why the proxy stays green).
            # But DS4 real-weight resync ships block-FP8 tensors (itemsize 1);
            # an odd-numel FP8 tensor leaves ``offset`` odd and the *next*
            # BF16/FP32 tensor in the same bucket crashes on the view. Aligning
            # to 8 bytes covers every dtype we transport (fp8/bf16/fp16/fp32)
            # and is byte-lossless — the receiver reads the padded offset we
            # record in ``bucket_meta`` unchanged. See
            # tests/unit/verl/test_resync_bucket_byte_alignment.py.
            offset = (offset + 7) & ~7
            if offset + weight.nbytes > self._bucket_size and bucket_meta:
                self._pending = (name, weight)
                break
            if weight.nbytes > self._bucket_size:
                return "direct", name, weight, 0, None, False

            if not bucket_meta:
                bucket_layer_key = layer_key
            bucket_meta[name] = {
                "name": name,
                "shape": weight.shape,
                "dtype": weight.dtype,
                "offset": offset,
                "handle": None,
            }
            staging[offset : offset + weight.nbytes].copy_(weight.view(-1).view(torch.uint8), non_blocking=True)
            offset += weight.nbytes
            # Padding can push a full bucket a few bytes past exact equality, so
            # break on ``>=`` rather than ``==``.
            if offset >= self._bucket_size:
                break

        ready = None
        if staging.device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(staging.device))
        return "bucket", bucket_meta, None, offset, ready, self._exhausted


class MLiteWeightSender(BucketedWeightSender):
    """Preserve native wire protocol and overlap production with receiver ACK."""

    async def async_send_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]] | AsyncIterable[tuple[str, torch.Tensor]]
    ) -> None:
        started = perf_counter()
        self.measurements = dict(payload_bytes=0, tensors=0)
        if isinstance(weights, Iterable) and not hasattr(weights, '__aiter__'):

            def measured():
                for name, value in weights:
                    self.measurements['payload_bytes'] += value.numel() * value.element_size()
                    self.measurements['tensors'] += 1
                    yield name, value

            stream = measured()
        else:

            async def measured_async():
                async for name, value in weights:
                    self.measurements['payload_bytes'] += value.numel() * value.element_size()
                    self.measurements['tensors'] += 1
                    yield name, value

            stream = measured_async()
        try:
            return await self._send_prefetched(stream)
        finally:
            self.measurements['sender_seconds'] = perf_counter() - started

    async def _send_prefetched(self, weights):
        import torch

        if not isinstance(weights, Iterable) or hasattr(weights, "__aiter__") or self.use_shm:
            return await super().async_send_weights(weights)

        executor = None
        stop = threading.Event()
        free_slots = None
        ready_results = None
        held_slot = None
        try:
            self._init_socket()
            self._init_buffer()
            if self.buffer.device.type != "cuda" and not getattr(self, "_mlite_prefetch_allow_cpu", False):
                raise RuntimeError("MLite sender prefetch requires a CUDA IPC buffer")

            staging_slots = [torch.empty_like(self.buffer) for _ in range(2)]
            producer = _SyncBucketProducer(weights, self.bucket_size)
            free_slots = queue.Queue(maxsize=2)
            ready_results = queue.Queue(maxsize=2)
            for slot_index in range(2):
                free_slots.put_nowait(slot_index)
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlite-weight-prefetch")

            def put_ready(result):
                while not stop.is_set():
                    try:
                        ready_results.put(result, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def produce():
                slot_index = None
                try:
                    while not stop.is_set():
                        try:
                            slot_index = free_slots.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        result = producer.next_bucket(staging_slots[slot_index])
                        if not put_ready((*result, slot_index)):
                            return
                        slot_index = None
                        kind, *_, is_last = result
                        if kind == "eof" or is_last:
                            return
                except BaseException as exc:
                    put_ready(("error", exc, None, 0, None, True, slot_index))

            context = copy_context()
            worker_future = executor.submit(context.run, produce)
            while True:
                try:
                    result = ready_results.get(timeout=0.1)
                except queue.Empty:
                    if worker_future.done():
                        worker_future.result()
                        raise RuntimeError("MLite weight prefetch stopped without a terminal result")
                    continue

                kind, metadata_or_name, direct_weight, used_bytes, ready, is_last, held_slot = result
                if kind == "error":
                    raise metadata_or_name
                if kind == "eof":
                    free_slots.put_nowait(held_slot)
                    held_slot = None
                    self.socket.send_pyobj({"bucket_meta": {}, "is_last": True})
                    self.socket.recv()
                    break
                if kind == "direct":
                    free_slots.put_nowait(held_slot)
                    held_slot = None
                    self._direct_send_large_weight(metadata_or_name, direct_weight)
                    continue

                if ready is not None:
                    ready.synchronize()
                staging = staging_slots[held_slot]
                self.buffer[:used_bytes].copy_(staging[:used_bytes], non_blocking=True)
                if self.buffer.device.type == "cuda":
                    torch.cuda.synchronize(self.buffer.device)
                free_slots.put_nowait(held_slot)
                held_slot = None

                self.socket.send_pyobj({"bucket_meta": metadata_or_name, "is_last": is_last})
                self.socket.recv()
                if is_last:
                    break
        finally:
            stop.set()
            if held_slot is not None and free_slots is not None:
                try:
                    free_slots.put_nowait(held_slot)
                except queue.Full:
                    pass
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            self._cleanup()
