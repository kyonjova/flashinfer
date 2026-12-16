# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120 single-launch QK-RMSNorm + RoPE + NVFP4 paged KV-cache write.

Declare ``plan(Caps(...))``, admit through ``PreparationSession``, and invoke
``run(plan, query=..., key=..., value=..., q_out=..., k_cache=..., k_scales=...,
v_cache=..., v_scales=..., slot_mapping=..., positions=..., inv_freq=...)``
through the ``b12x::fused_rope_nvfp4_kv_write`` compiler-visible custom op.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="fused_rope_nvfp4_kv",
    group="attention",
    api_style="planned",
    entry_points=(
        "Caps",
        "Plan",
        "FusedRopeNvfp4KvQuery",
        "FusedRopeNvfp4KvKey",
        "FusedQkNormRopeNvfp4KvWriteKernel",
        "FUSED_ROPE_NVFP4_KV_COMPILE_ID",
        "FUSED_ROPE_NVFP4_KV_COMPILE_VERSION",
        "FUSED_ROPE_NVFP4_KV_THREADS",
        "SUPPORTED_HEAD_DIMS",
        "SUPPORTED_PAGE_SIZES",
        "SUPPORTS_FUSED_ROPE_NVFP4_KV",
        "plan",
        "run",
        "compile_fused_rope_nvfp4_kv_write",
        "fused_qk_norm_rope_nvfp4_kv_write",
        "fused_qk_norm_rope_nvfp4_kv_write_reference",
        "fused_rope_nvfp4_kv_operands",
        "make_rope_inv_freq",
        "validate_geometry",
        "quantize_nvfp4_block16_reference",
        "dequantize_nvfp4_paged_kv",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "nvfp4_4o6k", "nvfp4_4o6kv"),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="024ba0811",
        paths=("flashinfer/experimental/b12x/attention/fused_rope_nvfp4_kv/_impl.py",),
    ),
    test_path="tests/experimental/b12x/attention/test_fused_rope_nvfp4_kv_write.py",
    since="0.7.3",
    notes="SM120/SM121 single-launch fused QK-RMSNorm, RoPE, and NVFP4 paged KV append with PDL.",
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        FUSED_ROPE_NVFP4_KV_COMPILE_ID,
        FUSED_ROPE_NVFP4_KV_COMPILE_VERSION,
        FUSED_ROPE_NVFP4_KV_THREADS,
        SUPPORTED_HEAD_DIMS,
        SUPPORTED_PAGE_SIZES,
        SUPPORTS_FUSED_ROPE_NVFP4_KV,
        Caps,
        FusedQkNormRopeNvfp4KvWriteKernel,
        FusedRopeNvfp4KvKey,
        FusedRopeNvfp4KvQuery,
        Plan,
        clear_caches,
        compile_fused_rope_nvfp4_kv_write,
        dequantize_nvfp4_paged_kv,
        fused_qk_norm_rope_nvfp4_kv_write,
        fused_qk_norm_rope_nvfp4_kv_write_reference,
        fused_rope_nvfp4_kv_operands,
        is_supported,
        make_rope_inv_freq,
        plan,
        quantize_nvfp4_block16_reference,
        run,
        validate_geometry,
    )

install_lazy_api(globals(), META)

_PRIVATE_IMPL_ATTRS = frozenset(
    {
        "_PROGRAM_CACHE",
        "_PROGRAM_CACHE_LOCK",
        "_check_no_illegal_aliasing",
        "_get_e2m1_lut",
        "_tensors_overlap",
    }
)
_BASE_GETATTR = __getattr__  # noqa: F821


def __getattr__(name: str) -> Any:
    if name in _PRIVATE_IMPL_ATTRS:
        impl = importlib.import_module("._impl", __name__)
        value = getattr(impl, name)
        globals()[name] = value
        return value
    return _BASE_GETATTR(name)
