"""W4A8-specific prepared-weight utilities for the unified MoE kernels."""

from .weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_VALID_WEIGHT_PACKS,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    apply_w4a8_canonical_lane_u32,
    apply_w4a8_nibble_split_u32,
    get_compiled_w4a8_weight_pack,
    invert_w4a8_canonical_lane_u32,
    invert_w4a8_nibble_split_u32,
    normalize_w4a8_weight_pack,
    repack_w4a8_weights,
    require_compiled_w4a8_weight_pack,
    require_matching_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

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
