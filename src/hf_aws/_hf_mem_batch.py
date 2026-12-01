"""Reuse metadata across layouts with the pinned hf-mem Python API.

The pinned v1 API has no reusable estimation session. These narrowly scoped
hooks reuse source metadata and Safetensors summaries, while every layout still
runs upstream's unmodified estimation and fit calculations.
"""

import asyncio
import copy
import json
from collections import OrderedDict
from threading import Lock
from typing import Any

from hf_mem import Estimate, Listing, _safetensors, arun, estimate

_BATCH_LOCK = Lock()


class _CachedSource:
    """One command's source cache; no disk cache or cross-command stale metadata."""

    MAX_READ_BYTES = 64 * 1024**2

    def __init__(self, source: Any):
        self.source = source
        self._json: dict[str, Any] = {}
        self._reads: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        self._read_bytes = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.source, name)

    async def json(self, path: str) -> Any:
        if path not in self._json:
            self._json[path] = asyncio.create_task(self.source.json(path))
        # Upstream normally returns a fresh JSON object for every read.
        return copy.deepcopy(await self._json[path])

    async def read(self, path: str, start: int, end: int) -> bytes:
        key = (path, start, end)
        if key in self._reads:
            self._reads.move_to_end(key)
            return self._reads[key]
        data = await self.source.read(path, start, end)
        if key not in self._reads and len(data) <= self.MAX_READ_BYTES:
            while self._reads and self._read_bytes + len(data) > self.MAX_READ_BYTES:
                _, evicted = self._reads.popitem(last=False)
                self._read_bytes -= len(evicted)
            self._reads[key] = data
            self._read_bytes += len(data)
        return data

    async def close(self) -> None:
        # arun closes after every assessment; the batch owns the real sources.
        pass


def estimate_layouts(
    model_id: str,
    layouts: list[tuple[int, float]],
    options: dict[str, Any],
    gpu_memory_utilization: float,
    timeout: int,
    token: str | None,
) -> list[Estimate | Listing]:
    # Serialize hf-aws batches while the temporary hooks are installed.
    with _BATCH_LOCK:
        return asyncio.run(
            asyncio.wait_for(_estimate_layouts(model_id, layouts, options, gpu_memory_utilization, token), timeout)
        )


async def _estimate_layouts(
    model_id: str,
    layouts: list[tuple[int, float]],
    options: dict[str, Any],
    gpu_memory_utilization: float,
    token: str | None,
) -> list[Estimate | Listing]:
    loop = asyncio.get_running_loop()
    open_source = estimate.open_source
    read_components = _safetensors.read_components
    sources: dict[tuple, tuple[_CachedSource, Any]] = {}
    summaries: dict[tuple, Any] = {}

    async def open_cached(model, revision=None, token=None, progress=None):
        # Other hf-mem callers can still use their own event loops.
        if asyncio.get_running_loop() is not loop:
            return await open_source(model, revision, token, progress)
        key = (model, revision, token)
        if key not in sources:
            source, file = await open_source(model, revision, token, progress)
            sources[key] = (_CachedSource(source), file)
        return sources[key]

    async def read_cached(
        source,
        components,
        warnings=None,
        quantization=None,
        tie_word_embeddings=False,
        skip_mtp=False,
        skip_prefixes=(),
        tensor_metadata=None,
        skipped_weights=None,
        num_experts=None,
    ):
        args = (quantization, tie_word_embeddings, skip_mtp, skip_prefixes)
        # Full tensor metadata can be large. Reuse its source reads through the bounded range cache.
        if not isinstance(source, _CachedSource) or tensor_metadata is not None:
            return await read_components(
                source, components, warnings, *args, tensor_metadata, skipped_weights, num_experts
            )
        key = (
            source,
            tuple((name, tuple(paths)) for name, paths in components.items()),
            json.dumps(quantization, sort_keys=True),
            tie_word_embeddings,
            skip_mtp,
            skip_prefixes,
            num_experts,
        )
        if key not in summaries:
            emitted: list[str] = []
            skipped: dict[str, int] = {}
            value = await read_components(
                source, components, emitted, *args, skipped_weights=skipped, num_experts=num_experts
            )
            summaries[key] = (value, emitted, skipped)
        value, emitted, skipped = summaries[key]
        if warnings is not None:
            warnings.extend(emitted)
        if skipped_weights is not None:
            skipped_weights.update(skipped)
        return copy.deepcopy(value)

    estimate.open_source = open_cached
    _safetensors.read_components = read_cached
    results = []
    try:
        for count, memory in layouts:
            result = await arun(
                model_id,
                **options,
                hf_token=token,
                gpu_memory=f"{count}x{memory:g}",
                gpu_memory_utilization=gpu_memory_utilization,
            )
            results.append(result)
            if isinstance(result, Listing):
                break
        return results
    finally:
        estimate.open_source = open_source
        _safetensors.read_components = read_components
        await asyncio.gather(*(source.source.close() for source, _ in sources.values()), return_exceptions=True)
