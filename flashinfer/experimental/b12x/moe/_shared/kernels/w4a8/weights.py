"""Prepared weight layout shared by the unified W4A8 MoE kernels."""

from __future__ import annotations

from collections import OrderedDict
import threading
import weakref

import torch


_TILE_N = 256
_TILE_K = 128

W4A8_WEIGHT_PACK_STANDARD = "standard"
W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT = "canonical_presplit"
W4A8_VALID_WEIGHT_PACKS: tuple[str, ...] = (
    W4A8_WEIGHT_PACK_STANDARD,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
)
W4A8_DEFAULT_WEIGHT_PACK = W4A8_WEIGHT_PACK_STANDARD


def normalize_w4a8_weight_pack(weight_pack: str | None) -> str:
    """Validate and normalize a W4A8 repacked weight layout identifier."""
    if weight_pack is None:
        return W4A8_DEFAULT_WEIGHT_PACK
    if not isinstance(weight_pack, str):
        raise TypeError(f"weight_pack must be a str, got {type(weight_pack).__name__}")
    norm = weight_pack.strip().lower()
    if norm not in W4A8_VALID_WEIGHT_PACKS:
        raise ValueError(
            f"unsupported W4A8 weight_pack {weight_pack!r}; "
            f"expected one of {W4A8_VALID_WEIGHT_PACKS}"
        )
    return norm


def require_matching_w4a8_weight_pack(
    expected: str, actual: str, *, context: str
) -> str:
    """Fail fast when a W4A8 consumer and weight buffer disagree on ``weight_pack``."""
    exp = normalize_w4a8_weight_pack(expected)
    act = normalize_w4a8_weight_pack(actual)
    if exp != act:
        raise ValueError(
            f"{context}: W4A8 weight_pack mismatch (expected {exp!r}, got {act!r})"
        )
    return exp


_COMPILED_WEIGHT_PACK_ATTR = "_b12x_w4a8_weight_pack"
_COMPILED_WEIGHT_PACK_LOCK = threading.Lock()
_WEAK_COMPILED_WEIGHT_PACKS: dict[int, tuple[weakref.ref[object], str]] = {}
_NONWEAK_COMPILED_WEIGHT_PACKS: OrderedDict[int, tuple[object, str]] = OrderedDict()
_NONWEAK_COMPILED_WEIGHT_PACKS_MAX = 4096


def tag_compiled_w4a8_weight_pack(compiled: object, weight_pack: str) -> str:
    """Attach validated ``weight_pack`` metadata to a compiled kernel handle.

    Stores ``_b12x_w4a8_weight_pack`` directly when the object supports
    attribute assignment.  When ``setattr`` raises ``AttributeError`` or
    ``TypeError`` (for example on ``__slots__``-only handles or C extensions),
    records the tag in a weakref-cleaned identity registry (or a bounded
    identity registry if weakrefs are also unsupported) so mismatch checks are
    never silently bypassed.
    """
    resolved = normalize_w4a8_weight_pack(weight_pack)
    try:
        setattr(compiled, _COMPILED_WEIGHT_PACK_ATTR, resolved)
        return resolved
    except (AttributeError, TypeError):
        pass
    obj_id = id(compiled)
    try:
        ref = weakref.ref(compiled)
    except TypeError:
        with _COMPILED_WEIGHT_PACK_LOCK:
            _NONWEAK_COMPILED_WEIGHT_PACKS[obj_id] = (compiled, resolved)
            _NONWEAK_COMPILED_WEIGHT_PACKS.move_to_end(obj_id)
            while (
                len(_NONWEAK_COMPILED_WEIGHT_PACKS) > _NONWEAK_COMPILED_WEIGHT_PACKS_MAX
            ):
                _NONWEAK_COMPILED_WEIGHT_PACKS.popitem(last=False)
        return resolved

    def _cleanup(key: int = obj_id, expected_ref: weakref.ref[object] = ref) -> None:
        with _COMPILED_WEIGHT_PACK_LOCK:
            entry = _WEAK_COMPILED_WEIGHT_PACKS.get(key)
            if entry is not None and entry[0] is expected_ref:
                _WEAK_COMPILED_WEIGHT_PACKS.pop(key, None)

    with _COMPILED_WEIGHT_PACK_LOCK:
        _WEAK_COMPILED_WEIGHT_PACKS[obj_id] = (ref, resolved)
    weakref.finalize(compiled, _cleanup)
    return resolved


def get_compiled_w4a8_weight_pack(compiled: object) -> str | None:
    """Return the tagged W4A8 ``weight_pack`` for ``compiled``, or ``None``.

    Inspects instance attributes via ``object.__getattribute__`` so wrapper
    objects such as ``CompiledCuTeProgram`` and ``DeferredCuTeKernel`` never
    trigger ``__getattr__`` side effects (lazy module loads or program
    recording).
    """
    try:
        direct = object.__getattribute__(compiled, _COMPILED_WEIGHT_PACK_ATTR)
    except AttributeError:
        direct = None
    if direct is not None:
        return direct
    obj_id = id(compiled)
    with _COMPILED_WEIGHT_PACK_LOCK:
        weak_entry = _WEAK_COMPILED_WEIGHT_PACKS.get(obj_id)
        if weak_entry is not None:
            ref, pack = weak_entry
            if ref() is compiled:
                return pack
        nonweak_entry = _NONWEAK_COMPILED_WEIGHT_PACKS.get(obj_id)
        if nonweak_entry is not None:
            obj, pack = nonweak_entry
            if obj is compiled:
                return pack
    return None


def require_compiled_w4a8_weight_pack(
    compiled: object, actual_weight_pack: str, *, context: str
) -> str:
    """Verify a compiled W4A8 kernel handle matches ``actual_weight_pack``.

    Fails closed when a ``CompiledCuTeProgram`` or ``DeferredCuTeKernel`` handle
    is missing W4A8 ``weight_pack`` metadata, without triggering ``__getattr__``.
    """
    act = normalize_w4a8_weight_pack(actual_weight_pack)
    compiled_pack = get_compiled_w4a8_weight_pack(compiled)
    if compiled_pack is None:
        from b12x._lib.compile_plan import CompiledCuTeProgram, DeferredCuTeKernel

        if isinstance(compiled, (CompiledCuTeProgram, DeferredCuTeKernel)):
            raise ValueError(
                f"{context}: compiled handle is missing W4A8 weight_pack "
                "metadata; compile via the matching b12x helper"
            )
        return act
    return require_matching_w4a8_weight_pack(compiled_pack, act, context=context)


def apply_w4a8_canonical_lane_u32(words_c4: torch.Tensor) -> torch.Tensor:
    """Apply canonical ``[4c..4c+3, 16+4c..16+4c+3]`` lane alignment along axis -2 (size 4).

    Expects ``words_c4`` with shape ``(..., 4, N8)`` and dtype ``torch.int32``,
    where axis ``-2`` indexes ``cgrp in {0, 1, 2, 3}`` within each K32 group:
      * ``out[..., 0, :] = (w[0] & 0xFFFF) | ((w[2] & 0xFFFF) << 16)``
      * ``out[..., 1, :] = (w[0] >> 16)    | ((w[2] >> 16) << 16)``
      * ``out[..., 2, :] = (w[1] & 0xFFFF) | ((w[3] & 0xFFFF) << 16)``
      * ``out[..., 3, :] = (w[1] >> 16)    | ((w[3] >> 16) << 16)``
    """
    if words_c4.dtype != torch.int32 or words_c4.ndim < 2 or words_c4.shape[-2] != 4:
        raise ValueError(
            f"expected int32 tensor with axis -2 == 4, got {words_c4.dtype} {tuple(words_c4.shape)}"
        )
    u = words_c4.to(torch.int64) & 0xFFFFFFFF
    w0 = u[..., 0, :]
    w1 = u[..., 1, :]
    w2 = u[..., 2, :]
    w3 = u[..., 3, :]
    c0 = (w0 & 0xFFFF) | ((w2 & 0xFFFF) << 16)
    c1 = ((w0 >> 16) & 0xFFFF) | (((w2 >> 16) & 0xFFFF) << 16)
    c2 = (w1 & 0xFFFF) | ((w3 & 0xFFFF) << 16)
    c3 = ((w1 >> 16) & 0xFFFF) | (((w3 >> 16) & 0xFFFF) << 16)
    stacked = torch.stack((c0, c1, c2, c3), dim=-2)
    return torch.where(stacked >= 0x80000000, stacked - 0x100000000, stacked).to(
        torch.int32
    )


def invert_w4a8_canonical_lane_u32(words_c4: torch.Tensor) -> torch.Tensor:
    """Invert :func:`apply_w4a8_canonical_lane_u32` along axis -2 (size 4)."""
    if words_c4.dtype != torch.int32 or words_c4.ndim < 2 or words_c4.shape[-2] != 4:
        raise ValueError(
            f"expected int32 tensor with axis -2 == 4, got {words_c4.dtype} {tuple(words_c4.shape)}"
        )
    u = words_c4.to(torch.int64) & 0xFFFFFFFF
    c0 = u[..., 0, :]
    c1 = u[..., 1, :]
    c2 = u[..., 2, :]
    c3 = u[..., 3, :]
    w0 = (c0 & 0xFFFF) | ((c1 & 0xFFFF) << 16)
    w1 = (c2 & 0xFFFF) | ((c3 & 0xFFFF) << 16)
    w2 = ((c0 >> 16) & 0xFFFF) | (((c1 >> 16) & 0xFFFF) << 16)
    w3 = ((c2 >> 16) & 0xFFFF) | (((c3 >> 16) & 0xFFFF) << 16)
    stacked = torch.stack((w0, w1, w2, w3), dim=-2)
    return torch.where(stacked >= 0x80000000, stacked - 0x100000000, stacked).to(
        torch.int32
    )


def apply_w4a8_nibble_split_u32(words: torch.Tensor) -> torch.Tensor:
    """Permute every int32 word's 8 FP4 nibbles ``[n0..n7] -> [n0,n4,n1,n5,n2,n6,n3,n7]``."""
    if words.dtype != torch.int32:
        raise ValueError(f"expected int32 tensor, got {words.dtype}")
    u = words.to(torch.int64) & 0xFFFFFFFF
    out = (
        (u & 0x0000000F)
        | ((u & 0x000000F0) << 4)
        | ((u & 0x00000F00) << 8)
        | ((u & 0x0000F000) << 12)
        | ((u & 0x000F0000) >> 12)
        | ((u & 0x00F00000) >> 8)
        | ((u & 0x0F000000) >> 4)
        | (u & 0xF0000000)
    )
    return torch.where(out >= 0x80000000, out - 0x100000000, out).to(torch.int32)


def invert_w4a8_nibble_split_u32(words: torch.Tensor) -> torch.Tensor:
    """Invert :func:`apply_w4a8_nibble_split_u32` (``[n0,n4,n1,n5,n2,n6,n3,n7] -> [n0..n7]``)."""
    if words.dtype != torch.int32:
        raise ValueError(f"expected int32 tensor, got {words.dtype}")
    u = words.to(torch.int64) & 0xFFFFFFFF
    out = (
        (u & 0x0000000F)
        | ((u & 0x00000F00) >> 4)
        | ((u & 0x000F0000) >> 8)
        | ((u & 0x0F000000) >> 12)
        | ((u & 0x000000F0) << 12)
        | ((u & 0x0000F000) << 8)
        | ((u & 0x00F00000) << 4)
        | (u & 0xF0000000)
    )
    return torch.where(out >= 0x80000000, out - 0x100000000, out).to(torch.int32)


def repack_w4a8_weights(
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack logical MXFP4 weights for the unified W4A8 MoE kernels.

    ``w_fp4`` is ``[E, N, K/2]`` packed FP4 and ``w_sf`` is the matching
    ``[E, N, K/32]`` E8M0 grid.  The returned tensors use the N256/K128
    lane-major layouts consumed by :class:`MoEDynamicKernelBackend` and the
    persistent/compact/tiny W4A8 consumers.

    When ``weight_pack == "canonical_presplit"`` (opt-in; default is
    ``"standard"``), each K32 group
    is lane-aligned to canonical PTX ``[4c..4c+3, 16+4c..16+4c+3]`` order and
    each 32-bit word is intra-word nibble-split to
    ``[n0, n4, n1, n5, n2, n6, n3, n7]`` so consumers decode directly with
    :func:`e2m1x8_to_qmma_e2m1x8_presplit` at zero extra VRAM and 0 ULP error.

    This is a representation transform, not a standalone GEMM contract.  The
    CUDA preparation path in :mod:`b12x.moe.fused_moe._impl` performs the same
    permutation in-place so serving can reuse checkpoint storage.
    """
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)

    if w_fp4.dim() != 3 or w_sf.dim() != 3:
        raise ValueError("w_fp4 must be [E, N, K/2] and w_sf [E, N, K/32]")
    e, n, k_half = w_fp4.shape
    k = k_half * 2
    if w_sf.shape != (e, n, k // 32):
        raise ValueError(f"w_sf shape {tuple(w_sf.shape)} != {(e, n, k // 32)}")
    if n % _TILE_N != 0:
        raise ValueError(f"N must be divisible by {_TILE_N}, got {n}")
    if k % _TILE_K != 0:
        raise ValueError(f"K must be divisible by {_TILE_K}, got {k}")
    n_tiles = n // _TILE_N
    k_tiles = k // _TILE_K

    b_u32 = w_fp4.contiguous().view(torch.int32).reshape(e, n, k // 8)
    b = b_u32.reshape(e, n_tiles, 8, 4, 8, k_tiles, 4, 4)
    # Shape: [E, n_tiles, k_tiles, k32=4, n8c=8, r8=8, cgrp=4, n8i=4]
    b_perm = b.permute(0, 1, 5, 6, 2, 4, 7, 3)
    if resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
        b_perm = apply_w4a8_canonical_lane_u32(b_perm)
        b_perm = apply_w4a8_nibble_split_u32(b_perm)
    b_rp = b_perm.reshape(e, n_tiles, k_tiles, 4, 8, 32, 4).contiguous()

    sf = w_sf.contiguous().reshape(e, n_tiles, 32, 8, k_tiles, 4)
    sfb = (
        sf.permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .view(torch.int32)
        .reshape(e, n_tiles, k_tiles, 32, 8)
    )
    return b_rp, sfb


__all__ = [
    "W4A8_DEFAULT_WEIGHT_PACK",
    "W4A8_VALID_WEIGHT_PACKS",
    "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT",
    "W4A8_WEIGHT_PACK_STANDARD",
    "apply_w4a8_canonical_lane_u32",
    "apply_w4a8_nibble_split_u32",
    "get_compiled_w4a8_weight_pack",
    "invert_w4a8_canonical_lane_u32",
    "invert_w4a8_nibble_split_u32",
    "normalize_w4a8_weight_pack",
    "repack_w4a8_weights",
    "require_compiled_w4a8_weight_pack",
    "require_matching_w4a8_weight_pack",
    "tag_compiled_w4a8_weight_pack",
]
