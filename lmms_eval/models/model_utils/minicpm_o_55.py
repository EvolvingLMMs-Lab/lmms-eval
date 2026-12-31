"""Shared compatibility helpers for MiniCPM-o 5.5 HF remote-code wrappers.

MiniCPM-o 5.5 ships custom ``trust_remote_code`` modeling files that were
validated against transformers 5.x.  Two transformer integration details need
guards in lmms-eval:

* older transformers releases iterate ``model._tp_plan`` during
  ``from_pretrained`` after ``torch.distributed`` has been initialized, while
  the custom ``MiniCPMO`` class leaves it as ``None``;
* some torch/transformers combinations do not expose
  ``CudaDeviceProperties.memory_clock_rate``, which the MoE expert dispatcher
  reads when choosing a grouped-GEMM implementation.

Both helpers are idempotent and safe to call from every MiniCPM-o 5.5 wrapper
(the half-duplex chat models and the full-duplex streaming model).
"""

from __future__ import annotations

import functools
from typing import Any, Tuple

import torch


def patch_transformers_tp_plan_bug() -> None:
    """Guard ``caching_allocator_warmup`` when ``model._tp_plan`` is ``None``."""

    try:
        import transformers.modeling_utils as modeling_utils

        warmup = getattr(modeling_utils, "caching_allocator_warmup", None)
        if warmup is None or getattr(warmup, "_minicpmo_tp_plan_patched", False):
            return

        @functools.wraps(warmup)
        def _safe_warmup(model, *args, **kwargs):
            if getattr(model, "_tp_plan", None) is None:
                try:
                    model._tp_plan = []
                except Exception:
                    pass
            return warmup(model, *args, **kwargs)

        _safe_warmup._minicpmo_tp_plan_patched = True
        modeling_utils.caching_allocator_warmup = _safe_warmup
    except Exception:
        pass


def patch_transformers_moe_strategy() -> None:
    """Make the transformers MoE device strategy tolerate missing CUDA props."""

    try:
        from transformers.integrations import moe as hf_moe
    except Exception:
        return
    if getattr(hf_moe, "_minicpmo_safe_strategy", False):
        return
    original = getattr(hf_moe, "_cuda_strategy", None)
    if original is None:
        return

    @functools.lru_cache(maxsize=None)
    def _safe_cuda_strategy(device: Any) -> Tuple[float, bool]:
        try:
            return original(device)
        except (AttributeError, RuntimeError):
            try:
                props = torch.cuda.get_device_properties(device)
                rate = getattr(props, "memory_clock_rate", 0) or 0
                width = getattr(props, "memory_bus_width", 0) or 0
                bandwidth = 2.0 * float(rate) * 1e3 * float(width) / 8.0
            except Exception:
                bandwidth = 0.0
            try:
                cap = torch.cuda.get_device_capability(device)[0]
            except Exception:
                cap = 0
            return bandwidth, cap in (9, 10)

    hf_moe._cuda_strategy = _safe_cuda_strategy
    strategies = getattr(hf_moe, "_DEVICE_STRATEGIES", None)
    if isinstance(strategies, dict):
        strategies["cuda"] = _safe_cuda_strategy
    hf_moe._minicpmo_safe_strategy = True


def patch_transformers_minicpmo() -> None:
    """Apply all MiniCPM-o 5.5 transformers compatibility patches."""

    patch_transformers_tp_plan_bug()
    patch_transformers_moe_strategy()


def resolve_torch_dtype(dtype: Any) -> torch.dtype:
    """Accept either a ``torch.dtype`` or its common string spelling."""

    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        return torch.bfloat16
    try:
        return getattr(torch, str(dtype))
    except AttributeError as exc:
        raise ValueError(f"unsupported dtype: {dtype!r}") from exc
