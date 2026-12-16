"""Shared validation and staging for finite-positive FP32 global scale tensors."""

from __future__ import annotations

import torch


def prepare_fp32_global_scale(
    tensor: torch.Tensor | None,
    *,
    num_elements: int,
    device: torch.device,
    label: str,
    allow_none_as_ones: bool = False,
    dtype_error: type[Exception] = TypeError,
    allow_higher_ndim: bool = False,
    allocate=None,
) -> torch.Tensor | None:
    """Validate a finite, strictly positive FP32 scale tensor and stage it.

    Validates ``tensor`` before invoking ``allocate`` so invalid inputs never
    consume caller-managed arena space.
    """
    if tensor is None:
        if not allow_none_as_ones:
            return None
        alloc = torch.empty if allocate is None else allocate
        with torch.inference_mode(False):
            return alloc((num_elements,), dtype=torch.float32, device=device).fill_(1.0)
    if not isinstance(tensor, torch.Tensor):
        raise dtype_error(f"{label} must be a torch.Tensor or None")
    if tensor.device != device:
        raise ValueError(f"{label} must be on {device}")
    if tensor.dtype != torch.float32:
        raise dtype_error(f"{label} must have dtype torch.float32, got {tensor.dtype}")
    if not allow_higher_ndim and tensor.ndim > 1:
        raise ValueError(f"{label} must be 0-D or 1-D")
    flat = tensor.reshape(-1)
    if num_elements == 1:
        if flat.numel() != 1:
            raise ValueError(f"{label} must be a scalar or 1-element tensor")
    elif flat.numel() not in (1, num_elements):
        raise ValueError(
            f"{label} must have 1 or {num_elements} elements, got {flat.numel()}"
        )
    if not bool((torch.isfinite(flat) & (flat > 0)).all().item()):
        raise ValueError(f"{label} must be finite and strictly positive")
    with torch.inference_mode(False):
        if allocate is None and num_elements == 1:
            return flat.clone(memory_format=torch.contiguous_format)
        alloc = torch.empty if allocate is None else allocate
        out = alloc((num_elements,), dtype=torch.float32, device=device)
        if flat.numel() == 1 and num_elements > 1:
            out.copy_(flat.expand(num_elements))
        else:
            out.copy_(flat)
        return out
