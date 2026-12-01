"""Pinned hf-mem v1 adapter and instance catalog helpers."""

import asyncio
import math
from dataclasses import asdict, dataclass
from typing import TypedDict

from hf_mem import Estimate, Listing, __version__

from hf_aws._hf_mem_batch import estimate_layouts
from hf_aws.errors import AwsError, redact

HF_MEM_VERSION = f"hf-mem@{__version__}"


class HfMemError(AwsError):
    """Error running hf-mem estimation."""


@dataclass(frozen=True)
class EstimateOptions:
    """Workload and weight selection passed unchanged to hf-mem."""

    revision: str | None = None
    file: str | None = None
    format: str | None = None
    max_model_len: int | None = None
    batch_size: int = 1
    kv_cache_dtype: str = "auto"
    max_num_batched_tokens: int | None = None

    def validate(self) -> None:
        for name in ("max_model_len", "batch_size", "max_num_batched_tokens"):
            value = getattr(self, name)
            if (name == "batch_size" or value is not None) and (type(value) is not int or value < 1):
                raise HfMemError(f"--{name.replace('_', '-')} must be a positive integer")
        if self.format not in (None, "safetensors", "gguf", "onnx"):
            raise HfMemError("--format must be safetensors, gguf, or onnx")
        if not self.kv_cache_dtype:
            raise HfMemError("--kv-cache-dtype cannot be empty")


@dataclass(frozen=True)
class GpuFit:
    """Upstream's fit assessment for a specific GPU layout."""

    fits: bool
    required_bytes: int
    gpu_count: int
    memory_per_gpu_bytes: int
    needed_gpu_count: int | None
    max_model_len: int


@dataclass(frozen=True)
class HfMemEstimate:
    """Memory fit and warnings for one GPU layout."""

    fit: GpuFit
    warnings: tuple[str, ...]


class InstanceInfo(TypedDict, total=False):
    """Instance type information."""

    instanceType: str
    numGpu: int
    gpuMemGbPerGpu: float
    startupTimeoutSeconds: int
    pricePerHourUsd: float | None
    acceleratorType: str


@dataclass
class InstanceData:
    instances: list[InstanceInfo]
    safety_margin_default: float
    last_updated: str
    pricing_region: str | None = None


def _convert_estimate(result: Estimate | Listing) -> HfMemEstimate:
    if isinstance(result, Listing):
        names = ", ".join(item.file for item in result.files if item.file)
        raise HfMemError(
            "Multiple weight files found; select one with --file or a GGUF quantization tag",
            details=f"Available files: {names}",
        )
    raw_fit = result.fit
    if raw_fit is None:
        raise HfMemError("hf-mem did not return a valid GPU fit")
    fit = GpuFit(
        fits=raw_fit.fits,
        required_bytes=raw_fit.required,
        gpu_count=1 if raw_fit.gpus is None else raw_fit.gpus,
        memory_per_gpu_bytes=raw_fit.gpu_memory,
        needed_gpu_count=raw_fit.needed,
        max_model_len=raw_fit.max_model_len,
    )
    return HfMemEstimate(fit, tuple(result.warnings))


def run_hf_mem_batch(
    model_id: str,
    layouts: list[tuple[int, float]],
    *,
    options: EstimateOptions,
    gpu_memory_utilization: float,
    timeout: int = 120,
    token: str | None = None,
) -> list[HfMemEstimate]:
    """Evaluate ordered GPU layouts with shared model metadata."""
    options.validate()
    if not math.isfinite(gpu_memory_utilization) or not 0 < gpu_memory_utilization <= 1:
        raise HfMemError("GPU memory utilization must be finite and in (0, 1]")
    if not layouts:
        return []
    try:
        results = estimate_layouts(model_id, layouts, asdict(options), gpu_memory_utilization, timeout, token)
    except asyncio.TimeoutError:
        raise HfMemError(
            f"hf-mem timed out for model {model_id}", details=f"Estimation exceeded {timeout}s timeout"
        ) from None
    except Exception as error:
        raise HfMemError(f"hf-mem failed for model {model_id}", details=redact(str(error), token)) from None

    estimates = [_convert_estimate(result) for result in results]
    for (count, memory), estimate in zip(layouts, estimates, strict=True):
        if estimate.fit.gpu_count != count or estimate.fit.memory_per_gpu_bytes != int(memory * 1024**3):
            raise HfMemError("hf-mem GPU fit does not match the requested GPU layout")
    return estimates
