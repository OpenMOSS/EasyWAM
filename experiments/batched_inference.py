from __future__ import annotations

import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


class PromptContextCache:
    """LRU cache for evaluation prompt embeddings on the model device."""

    def __init__(self, model, max_entries: int = 1) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        self.model = model
        self.max_entries = int(max_entries)
        self._values: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.encode_seconds = 0.0
        self.encode_calls = 0

    def get_many(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        cached = {}
        for prompt in dict.fromkeys(prompts):
            if prompt in self._values:
                self._values.move_to_end(prompt)
                cached[prompt] = self._values[prompt]
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self._values))
        fresh = {}
        if missing:
            started = time.perf_counter()
            contexts, masks = self.model.encode_prompt(missing)
            self.encode_calls += 1
            if contexts.shape[0] != len(missing) or masks.shape[0] != len(missing):
                raise ValueError("Text encoder batch size does not match prompt batch size.")
            for index, prompt in enumerate(missing):
                valid_positions = masks[index].to(dtype=torch.bool).nonzero(as_tuple=False)
                length = int(valid_positions[-1].item()) + 1 if len(valid_positions) else 1
                value = (
                    contexts[index, :length].detach().to(
                        device=self.model.device, dtype=self.model.torch_dtype
                    ),
                    masks[index, :length].detach().to(device=self.model.device, dtype=torch.bool),
                )
                fresh[prompt] = value
                self._values[prompt] = value
                self._values.move_to_end(prompt)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
            self.encode_seconds += time.perf_counter() - started
        values = []
        for prompt in prompts:
            if prompt in self._values:
                self._values.move_to_end(prompt)
                values.append(self._values[prompt])
            elif prompt in cached:
                values.append(cached[prompt])
            else:
                values.append(fresh[prompt])
        max_length = max(value[0].shape[0] for value in values)
        hidden_dim = values[0][0].shape[1]
        contexts = values[0][0].new_zeros((len(values), max_length, hidden_dim))
        masks = values[0][1].new_zeros((len(values), max_length))
        for index, (context, mask) in enumerate(values):
            length = context.shape[0]
            if context.shape[1] != hidden_dim or mask.shape != (length,):
                raise ValueError("Cached prompt context shapes are inconsistent.")
            contexts[index, :length] = context
            masks[index, :length] = mask
        return contexts, masks


@dataclass
class _Request:
    operation: str
    prompt: str
    image: torch.Tensor
    image_is_uint8: bool
    proprio: torch.Tensor | None
    seed: int | None
    kwargs: dict[str, Any]
    key: tuple[Any, ...]
    submitted_at: float
    future: Future


class DynamicInferenceBatcher:
    def __init__(
        self,
        model,
        *,
        max_batch_size: int,
        wait_ms: float,
        prompt_cache_size: int,
        stats_interval_seconds: float = 30.0,
    ) -> None:
        if max_batch_size <= 0 or wait_ms < 0:
            raise ValueError("max_batch_size must be positive and wait_ms must be non-negative.")
        self.model = model
        self.max_batch_size = int(max_batch_size)
        self.wait_seconds = float(wait_ms) / 1000.0
        self._stats_interval_seconds = max(0.0, float(stats_interval_seconds))
        self.prompt_cache = PromptContextCache(model, max_entries=prompt_cache_size)
        self._queue: queue.Queue[_Request | None] = queue.Queue()
        self._deferred: deque[_Request] = deque()
        self._stopping = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="dynamic-inference", daemon=True)
        self._lock = threading.Lock()
        self._batches = 0
        self._requests = 0
        self._max_batch_seen = 0
        self._queue_seconds = 0.0
        self._inference_seconds = 0.0
        self._last_heartbeat = time.monotonic()
        self._thread.start()

    @staticmethod
    def _key(
        operation: str,
        image: torch.Tensor,
        image_is_uint8: bool,
        proprio: torch.Tensor | None,
        kwargs: dict[str, Any],
    ):
        static_values = tuple(sorted((key, repr(value)) for key, value in kwargs.items()))
        return (
            operation,
            tuple(image.shape[-3:]),
            image_is_uint8,
            None if proprio is None else tuple(proprio.shape[-1:]),
            static_values,
        )

    @staticmethod
    def _prepare_image(input_image: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, bool]:
        if isinstance(input_image, np.ndarray):
            if input_image.dtype != np.uint8 or input_image.ndim != 3 or input_image.shape[2] != 3:
                raise ValueError(
                    f"NumPy input_image must be uint8 [H,W,3], got {input_image.dtype} {input_image.shape}"
                )
            if not input_image.flags.c_contiguous or not input_image.flags.writeable:
                input_image = np.ascontiguousarray(input_image).copy()
            return torch.from_numpy(input_image), True
        if input_image.ndim == 4 and input_image.shape[0] == 1:
            input_image = input_image[0]
        if input_image.ndim != 3 or input_image.shape[0] != 3:
            raise ValueError(f"Request image must be [3,H,W], got {tuple(input_image.shape)}")
        return input_image.detach().to(device="cpu", dtype=torch.float32), False

    def submit(
        self,
        operation: str,
        *,
        prompt: str,
        input_image: torch.Tensor | np.ndarray,
        proprio: torch.Tensor | None,
        seed: int | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if operation not in {"action", "joint"}:
            raise ValueError(f"Unsupported inference operation: {operation}")
        image, image_is_uint8 = self._prepare_image(input_image)
        if proprio is not None and proprio.ndim == 2 and proprio.shape[0] == 1:
            proprio = proprio[0]
        if proprio is not None and proprio.ndim != 1:
            raise ValueError(f"Request proprio must be [D], got {tuple(proprio.shape)}")
        future: Future = Future()
        request = _Request(
            operation=operation,
            prompt=str(prompt),
            image=image,
            image_is_uint8=image_is_uint8,
            proprio=None if proprio is None else proprio.detach().to(device="cpu", dtype=torch.float32),
            seed=seed,
            kwargs=dict(kwargs),
            key=self._key(operation, image, image_is_uint8, proprio, kwargs),
            submitted_at=time.perf_counter(),
            future=future,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("DynamicInferenceBatcher is closed.")
            self._queue.put(request)
        return future.result()

    def _collect(self, first: _Request) -> list[_Request]:
        batch = [first]
        remaining_requests = deque()
        deadline = first.submitted_at + self.wait_seconds
        while len(batch) < self.max_batch_size:
            if self._deferred:
                item = self._deferred.popleft()
            elif self._stopping:
                break
            else:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = self._queue.get(timeout=remaining)
                    except queue.Empty:
                        break
            if item is None:
                self._stopping = True
                break
            if item.key == first.key:
                batch.append(item)
            else:
                remaining_requests.append(item)
        remaining_requests.extend(self._deferred)
        self._deferred = remaining_requests
        return batch

    def _to_device_images(self, requests: list[_Request]) -> torch.Tensor:
        target_device = torch.device(self.model.device)
        use_cuda = target_device.type == "cuda"
        stacked = torch.stack([request.image for request in requests])
        if use_cuda:
            stacked = stacked.pin_memory()
        if requests[0].image_is_uint8:
            images = stacked.to(device=target_device, non_blocking=use_cuda).permute(0, 3, 1, 2)
            images = images.to(dtype=torch.float32).mul_(2.0 / 255.0).sub_(1.0)
            return images.to(dtype=self.model.torch_dtype)
        return stacked.to(device=target_device, dtype=self.model.torch_dtype, non_blocking=use_cuda)

    def _execute(self, requests: list[_Request]) -> None:
        execution_started = time.perf_counter()
        queue_seconds = sum(execution_started - request.submitted_at for request in requests)
        target_device = torch.device(self.model.device)
        use_cuda = target_device.type == "cuda"
        images = self._to_device_images(requests)
        proprio = None
        if requests[0].proprio is not None:
            if any(request.proprio is None for request in requests):
                raise ValueError("Cannot batch requests with mixed proprio presence.")
            stacked_proprio = torch.stack([request.proprio for request in requests])
            if use_cuda:
                stacked_proprio = stacked_proprio.pin_memory()
            proprio = stacked_proprio.to(
                device=target_device, dtype=self.model.torch_dtype, non_blocking=use_cuda
            )
        prompt_encode_before = self.prompt_cache.encode_seconds
        context, context_mask = self.prompt_cache.get_many(
            [request.prompt for request in requests]
        )
        prompt_encode_per_request = (
            self.prompt_cache.encode_seconds - prompt_encode_before
        ) / len(requests)
        common = dict(requests[0].kwargs)
        common.update(
            prompt=None,
            context=context,
            context_mask=context_mask,
            input_image=images,
            proprio=proprio,
            seed=[request.seed for request in requests],
        )
        method = (
            self.model.infer_action_batch
            if requests[0].operation == "action"
            else self.model.infer_joint_batch
        )
        started = time.perf_counter()
        result = method(**common)
        elapsed = time.perf_counter() - started
        actions = result["action"]
        videos = result.get("video")
        if actions.ndim != 3 or actions.shape[0] != len(requests):
            raise ValueError("Model action output batch size does not match the request batch.")
        if videos is not None and len(videos) != len(requests):
            raise ValueError("Model video output batch size does not match the request batch.")
        for index, request in enumerate(requests):
            value = {
                "action": actions[index],
                "prompt_encode_seconds": prompt_encode_per_request,
            }
            if videos is not None:
                value["video"] = videos[index]
            request.future.set_result(value)
        with self._lock:
            self._batches += 1
            self._requests += len(requests)
            self._max_batch_seen = max(self._max_batch_seen, len(requests))
            self._queue_seconds += queue_seconds
            self._inference_seconds += elapsed
        self._maybe_log_heartbeat()

    def _maybe_log_heartbeat(self) -> None:
        if self._stats_interval_seconds <= 0:
            return
        now = time.monotonic()
        if now - self._last_heartbeat < self._stats_interval_seconds:
            return
        self._last_heartbeat = now
        summary = self.stats()
        logging.info(
            "Dynamic inference heartbeat: requests=%d batches=%d mean_batch=%.2f max_batch=%d "
            "queue_ms=%.1f infer_s=%.2f pending=%d",
            int(summary["requests"]),
            int(summary["batches"]),
            summary["mean_batch_size"],
            int(summary["max_batch_size"]),
            summary["mean_queue_seconds"] * 1000.0,
            summary["inference_seconds"],
            self._queue.qsize() + len(self._deferred),
        )

    def _run(self) -> None:
        while True:
            if self._deferred:
                first = self._deferred.popleft()
            elif self._stopping:
                return
            else:
                first = self._queue.get()
            if first is None:
                return
            requests = self._collect(first)
            try:
                self._execute(requests)
            except BaseException as error:
                for request in requests:
                    request.future.set_exception(error)

    def stats(self) -> dict[str, float]:
        with self._lock:
            requests = self._requests
            batches = self._batches
            return {
                "requests": float(requests),
                "batches": float(batches),
                "mean_batch_size": requests / batches if batches else 0.0,
                "max_batch_size": float(self._max_batch_seen),
                "mean_queue_seconds": self._queue_seconds / requests if requests else 0.0,
                "inference_seconds": self._inference_seconds,
                "prompt_encode_seconds": self.prompt_cache.encode_seconds,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)
        self._thread.join()
        logging.info("Dynamic inference stats: %s", self.stats())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
