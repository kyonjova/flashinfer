# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Geometry contract for prepared fused QK-RMSNorm + RoPE + NVFP4 paged KV writes."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import make_fixed_contract

from ._impl import validate_geometry


@dataclass(frozen=True, kw_only=True)
class FusedRopeNvfp4KvQuery:
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    page_size: int
    rope_interleaved: bool = False
    has_qk_norm: bool = True
    norm_weight_bf16: bool = True
    norm_unit_offset: bool = False
    kv_4o6_v: bool = False
    use_pdl: bool = True

    def __post_init__(self) -> None:
        validate_geometry(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
            page_size=self.page_size,
            rope_interleaved=bool(self.rope_interleaved),
        )
        for name in (
            "rope_interleaved",
            "has_qk_norm",
            "norm_weight_bf16",
            "norm_unit_offset",
            "kv_4o6_v",
            "use_pdl",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")


TUNING = make_fixed_contract(
    component_id="attention.fused_rope_nvfp4_kv",
    query_type=FusedRopeNvfp4KvQuery,
    backend="cute",
)
