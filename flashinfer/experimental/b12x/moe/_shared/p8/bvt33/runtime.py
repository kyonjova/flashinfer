# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Routed MoE Runtime (Zero .cu/.so/ctypes).

Single-plane E4M3xE4M3 variable/per-rate SMEM pair-LUT (default 8 KiB) across 6 convex-hull rates {0=R150, 1=R200, 3=R250, 5=R300, 6=R350, 7=R400}
with 0 scale bytes (sfb=127), 0 dual-plane MMA doubling, L1::no_allocate L2::evict_first weight streaming,
1-wave Multi-N Regime-0 decode, 4W/8W spill-free Regime-1 QMMA, and warp-specialized Regime-2 prefill.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Mapping

import torch
from cutlass.cutlass_dsl import Int32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import (
    current_cuda_stream,
    effective_cooperative_sms,
    validate_reserve_sms,
)
from b12x.moe._shared.p8.bvt32.kernels_decode import (
    Bvt32PrepAMxfp8Kernel,
    Bvt32ReduceTopkKernel,
    Bvt32RouteGroupKernel,
)
from b12x.moe._shared.p8.bvt32.runtime import (
    BVT32_ARENA_ALIGNMENT,
    BVT32_PREFILL_CHUNK_TOKENS,
    _bvt32_scratch_layout,
    _fake_ptrs,
    _ptr,
)
from b12x.moe._shared.p8.bvt33.kernels_decode import (
    M16_W1_4W_BASE_SMEM_U32,
    M16_W1_8W_BASE_SMEM_U32,
    M16_W2_BASE_SMEM_U32,
    Bvt33DecW1N8FusedSiluKernel,
    Bvt33DecW1N16FusedSiluKernel,
    Bvt33DecW1N16SplitKKernel,
    Bvt33DecW1SplitKReduceKernel,
    Bvt33DecW2FusedH128Kernel,
    Bvt33M16W1Fused4WarpKernel,
    Bvt33M16W1Fused8WarpKernel,
    Bvt33M16W2Kernel,
    dec_w1_n8_smem_u32,
    dec_w1_n16_smem_u32,
    dec_w2_smem_u32,
)
from b12x.moe._shared.p8.bvt33.kernels_prefill import (
    WS_FC1_BASE_SMEM_U32,
    WS_FC1_UNGATED_M96_BASE_SMEM_U32,
    WS_FC1_UNGATED_M192_BASE_SMEM_U32,
    WS_FC2_BASE_SMEM_U32,
    WS_FC2_M96_BASE_SMEM_U32,
    WS_FC2_M192_BASE_SMEM_U32,
    Bvt33CastF32ToBf16Kernel,
    Bvt33WsFc1M128SiluKernel,
    Bvt33WsFc1UngatedKernel,
    Bvt33WsFc2M128Kernel,
    Bvt33WsFc2UngatedKernel,
    Bvt33ZeroF32Kernel,
)
from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_SBITS_FLAGSHIP,
    pack_n32k64_rate_sbits,
)
from b12x.moe._shared.p8.bvt33.lut import (
    CODEC_CONTRACT_PAIR_E4M3_V1,
    PAIR8K_DUAL2_RATE_IDS,
    PAIR8K_RATE_ID_NAMES,
    SIGN_XOR_MODES,
    TILE_LAYOUTS,
    SUPPORTED_ACTIVATIONS,
    build_canonical_pair8k_u16,
    codebook_lut_sha256,
    validate_codebook_lut_u16,
    validate_pair8k_expert_rates,
)

BVT33_COMPILE_VERSION = 38
_SM120_MAX_SMEM_BYTES = 99 * 1024
BVT33_PROGRAM_FACTORY = __name__ + ":compile_bvt33_programs"


def _use_ungated_m96_m192(gated: bool, tile_layout: str) -> bool:
    return (not bool(gated)) and str(tile_layout) in ("n16k128", "hyb_n32k64")


def _pick_n_rep(n_tiles: int, n_routes: int, target_ctas: int) -> int:
    """Choose largest divisor n_rep of n_tiles such that (n_tiles // n_rep) * n_routes >= target_ctas."""
    best = 1
    for rep in (1, 2, 4, 8):
        if n_tiles % rep == 0 and (n_tiles // rep) * n_routes >= target_ctas:
            best = rep
    return best


@dataclass(frozen=True)
class Bvt33ProgramSpec:
    experts: int
    hidden: int
    intermediate: int
    topk: int
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    gated: bool = True
    activation: str = "silu"
    clamp_scale: float = 10.0
    lut_entries: int = 4096
    per_rate_lut: bool = False
    sign_xor_mode: str = "pair_msb"
    tile_layout: str = "n16k128"
    rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED
    use_pdl: bool = True
    use_noalloc: bool = True
    dec_w1_pre_expand_x: bool = False
    m16_w2_ctas_per_sm: int = 6
    m16_w2_max_regs: int = 80
    regime0_max_r: int = 48
    regime1_max_m: int = 1024
    m16_w1_4w_min_m: int = 48
    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    is_bvt33_pair8k: bool = True
    mac_override: int | None = None
    grouped_tile_m: int = 64
    csf_inline_scales: bool = False
    rp2_stride: int = 0
    direct_tokens: int = 128


@dataclass(frozen=True)
class Bvt33CompiledPrograms:
    prep_a: object
    route_grp_16: object
    route_grp_128: object
    dec_w1_n8: object
    dec_w1_n16: object
    dec_w2_64: object
    dec_w2_32: object
    m16_w1_8w: object
    m16_w1_4w: object
    m16_w2: object
    ws_fc1: object
    ws_fc2: object
    zero_f32: object
    cast_f32: object
    cast_f32_accum: object
    reduce_topk: object
    reduce_topk_accum: object
    dec_w1_n16_splitk: object = None
    dec_w1_splitk_reduce: object = None
    route_grp_96: object = None
    route_grp_192: object = None
    ws_fc1_m96: object = None
    ws_fc2_m96: object = None
    ws_fc1_m192: object = None
    ws_fc2_m192: object = None

    @property
    def has_prefill(self) -> bool:
        return (self.ws_fc1 is not None) or (
            self.ws_fc1_m96 is not None and self.ws_fc1_m192 is not None
        )


@program_cache
def _compile_bvt33_bundle(
    experts: int,
    hidden: int,
    intermediate: int,
    topk: int,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    gated: bool,
    activation: str,
    clamp_scale: float,
    lut_entries: int,
    per_rate_lut: bool,
    sign_xor_mode: str,
    tile_layout: str,
    rate_s_bits_packed: int,
    use_pdl: bool,
    use_noalloc: bool,
    dec_w1_pre_expand_x: bool,
    m16_w2_max_regs: int,
    need_prefill: bool,
    ordinal: int = 0,
) -> Bvt33CompiledPrograms:
    dev_idx = int(ordinal)
    with torch.cuda.device(dev_idx):
        stream = current_cuda_stream()
        key_base = (
            experts,
            hidden,
            intermediate,
            topk,
            apply_h128_in,
            apply_h128_mid,
            bool(gated),
            activation,
            float(clamp_scale),
            int(lut_entries),
            bool(per_rate_lut),
            str(sign_xor_mode),
            str(tile_layout),
            int(rate_s_bits_packed),
            use_pdl,
            use_noalloc,
            dec_w1_pre_expand_x,
            m16_w2_max_regs,
        )

        def _c(name: str, kern, n_ptrs: int, n_i32: int = 0, ptxas_extra: str = ""):
            max_regs = getattr(kern, "max_rregcount", None)
            p_opts = []
            if max_regs is not None:
                p_opts.append(f"--maxrregcount={int(max_regs)}")
            if ptxas_extra:
                p_opts.append(ptxas_extra)
            if p_opts:
                joined = " ".join(p_opts)
                opt = f"--opt-level 3 --ptxas-options='{joined}'" if " " in joined else f"--opt-level 3 --ptxas-options={joined}"
            else:
                opt = "--opt-level 3"
            args = (
                _fake_ptrs(n_ptrs) + tuple(Int32(0) for _ in range(n_i32)) + (stream,)
            )
            return b12x_compile(
                kern,
                *args,
                options=opt,
                compile_spec=KernelCompileSpec.from_key(
                    f"bvt33_p8k.{name}", BVT33_COMPILE_VERSION, key_base
                ),
            )

        prep_a = _c(
            "prep_a",
            Bvt32PrepAMxfp8Kernel(
                hidden=hidden, apply_h128=apply_h128_in, use_pdl=use_pdl
            ),
            3,
            1,
        )
        route_grp_16 = _c(
            "route_grp_16",
            Bvt32RouteGroupKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                tile_m_shift=4,
                zero_invalid_routes=False,
                route_is_fp16=True,
                use_pdl=use_pdl,
            ),
            9,
            1,
        )
        dec_w1_n8 = _c(
            "dec_w1_n8",
            Bvt33DecW1N8FusedSiluKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                inter=intermediate,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            9,
            1,
        )
        dec_w1_n16 = _c(
            "dec_w1_n16",
            Bvt33DecW1N16FusedSiluKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                inter=intermediate,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                pre_expand_x=dec_w1_pre_expand_x,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            9,
            2,
        )
        dec_w1_n16_splitk = None
        dec_w1_splitk_reduce = None
        if str(tile_layout) in ("hyb_4x32", "hyb_n32k64"):
            dec_w1_n16_splitk = _c(
                "dec_w1_n16_splitk",
                Bvt33DecW1N16SplitKKernel(
                    experts=experts,
                    topk=topk,
                    hidden=hidden,
                    inter=intermediate,
                    gated=gated,
                    lut_entries=lut_entries,
                    per_rate_lut=per_rate_lut,
                    sign_xor_mode=sign_xor_mode,
                    tile_layout=tile_layout,
                    pre_expand_x=dec_w1_pre_expand_x,
                    use_noalloc=use_noalloc,
                    use_pdl=use_pdl,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                8,
                3,
            )
            dec_w1_splitk_reduce = _c(
                "dec_w1_splitk_reduce",
                Bvt33DecW1SplitKReduceKernel(
                    experts=experts,
                    inter=intermediate,
                    gated=gated,
                    activation=activation,
                    clamp_scale=clamp_scale,
                    use_pdl=use_pdl,
                ),
                4,
                2,
            )
        dec_w2_64 = _c(
            "dec_w2_64",
            Bvt33DecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=64,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            8,
            2,
        )
        dec_w2_32 = _c(
            "dec_w2_32",
            Bvt33DecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=32,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            8,
            2,
        )
        m16_w1_8w = _c(
            "m16_w1_8w",
            Bvt33M16W1Fused8WarpKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=128,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            14,
            1,
            ptxas_extra=("-O2" if (str(tile_layout) == "hyb_n32k64" and (str(sign_xor_mode) == "pair_msb_swap" or (int(intermediate) & (int(intermediate) - 1)) != 0)) else ""),
        )
        m16_w1_4w = _c(
            "m16_w1_4w",
            Bvt33M16W1Fused4WarpKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=(168 if str(tile_layout) == "hyb_n32k64" else 128),
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            14,
            1,
            ptxas_extra=("-O2" if str(tile_layout) == "hyb_n32k64" else ""),
        )
        m16_w2 = _c(
            "m16_w2",
            Bvt33M16W2Kernel(
                hidden=hidden,
                inter=intermediate,
                out_is_fp16=True,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=sign_xor_mode,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=(max(int(m16_w2_max_regs), 128) if str(tile_layout) == "hyb_n32k64" else int(m16_w2_max_regs)),
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            13,
            1,
            ptxas_extra=("-O2" if (str(tile_layout) == "hyb_n32k64" and str(sign_xor_mode) != "pair_msb_swap") else ""),
        )
        reduce_topk = _c(
            "reduce_topk",
            Bvt32ReduceTopkKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                in_is_fp16=True,
                accumulate_output=False,
                use_pdl=use_pdl,
            ),
            4,
            1,
        )
        reduce_topk_accum = _c(
            "reduce_topk_accum",
            Bvt32ReduceTopkKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                in_is_fp16=True,
                accumulate_output=True,
                use_pdl=use_pdl,
            ),
            4,
            1,
        )

        progs = [
            prep_a,
            route_grp_16,
            dec_w1_n8,
            dec_w1_n16,
            dec_w2_64,
            dec_w2_32,
            m16_w1_8w,
            m16_w1_4w,
            m16_w2,
            reduce_topk,
            reduce_topk_accum,
        ]
        route_grp_128 = None
        route_grp_96 = None
        route_grp_192 = None
        ws_fc1 = None
        ws_fc2 = None
        ws_fc1_m96 = None
        ws_fc2_m96 = None
        ws_fc1_m192 = None
        ws_fc2_m192 = None
        zero_f32 = None
        cast_f32 = None
        cast_f32_accum = None
        if need_prefill:
            if _use_ungated_m96_m192(gated, tile_layout):
                ungated_sets = {}
                for tm in (96, 192):
                    rg_t = _c(
                        f"route_grp_{tm}",
                        Bvt32RouteGroupKernel(
                            experts=experts,
                            topk=topk,
                            hidden=hidden,
                            tile_m=tm,
                            zero_invalid_routes=False,
                            route_is_fp16=True,
                            use_pdl=use_pdl,
                        ),
                        9,
                        1,
                    )
                    # Note: CUDA 13.2 ptxas -O2 miscompiles M192 hyb_n32k64 rate=7;
                    # default -O3 is zero-spill on hash_msb_d2 (inter % 128 == 0), and
                    # --register-usage-level=2 eliminates FC1 stack spills on pair_msb_swap
                    # and inter % 128 != 0 tail-64 builds with full 6-rate parity.
                    fc1_t = _c(
                        f"ws_fc1_ungated_m{tm}",
                        Bvt33WsFc1UngatedKernel(
                            hidden=hidden,
                            inter=intermediate,
                            tile_m=tm,
                            apply_h128=apply_h128_mid,
                            activation=activation,
                            clamp_scale=clamp_scale,
                            lut_entries=lut_entries,
                            per_rate_lut=per_rate_lut,
                            sign_xor_mode=sign_xor_mode,
                            tile_layout=tile_layout,
                            use_noalloc=use_noalloc,
                            use_pdl=use_pdl,
                            max_rregcount=128,
                            rate_s_bits_packed=rate_s_bits_packed,
                        ),
                        14,
                        1,
                        ptxas_extra=(
                            "--register-usage-level=2"
                            if (
                                str(tile_layout) == "hyb_n32k64"
                                and (
                                    str(sign_xor_mode) == "pair_msb_swap"
                                    or (int(intermediate) % 128) != 0
                                )
                            )
                            else ""
                        ),
                    )
                    fc2_t = _c(
                        f"ws_fc2_m{tm}",
                        Bvt33WsFc2UngatedKernel(
                            hidden=hidden,
                            inter=intermediate,
                            topk=topk,
                            tile_m=tm,
                            lut_entries=lut_entries,
                            per_rate_lut=per_rate_lut,
                            sign_xor_mode=sign_xor_mode,
                            tile_layout=tile_layout,
                            use_noalloc=use_noalloc,
                            use_pdl=use_pdl,
                            max_rregcount=128,
                            rate_s_bits_packed=rate_s_bits_packed,
                        ),
                        14,
                        1,
                    )
                    ungated_sets[tm] = (rg_t, fc1_t, fc2_t)
                    progs.extend([rg_t, fc1_t, fc2_t])
                route_grp_96, ws_fc1_m96, ws_fc2_m96 = ungated_sets[96]
                route_grp_192, ws_fc1_m192, ws_fc2_m192 = ungated_sets[192]
            else:
                route_grp_128 = _c(
                    "route_grp_128",
                    Bvt32RouteGroupKernel(
                        experts=experts,
                        topk=topk,
                        hidden=hidden,
                        tile_m_shift=7,
                        zero_invalid_routes=False,
                        route_is_fp16=True,
                        use_pdl=use_pdl,
                    ),
                    9,
                    1,
                )
                ws_fc1 = _c(
                    "ws_fc1",
                    Bvt33WsFc1M128SiluKernel(
                        hidden=hidden,
                        inter=intermediate,
                        apply_h128=apply_h128_mid,
                        gated=gated,
                        activation=activation,
                        clamp_scale=clamp_scale,
                        lut_entries=lut_entries,
                        per_rate_lut=per_rate_lut,
                        sign_xor_mode=sign_xor_mode,
                        tile_layout=tile_layout,
                        use_noalloc=use_noalloc,
                        use_pdl=use_pdl,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    14,
                    1,
                    ptxas_extra=(
                        (
                            "--register-usage-level=2"
                            if int(lut_entries) >= 4096
                            else "-O2"
                        )
                        if (
                            str(tile_layout) == "hyb_n32k64"
                            and (
                                str(sign_xor_mode) == "pair_msb_swap"
                                or (int(intermediate) % 128) != 0
                            )
                        )
                        else ""
                    ),
                )
                ws_fc2 = _c(
                    "ws_fc2",
                    Bvt33WsFc2M128Kernel(
                        hidden=hidden,
                        inter=intermediate,
                        topk=topk,
                        lut_entries=lut_entries,
                        per_rate_lut=per_rate_lut,
                        sign_xor_mode=sign_xor_mode,
                        tile_layout=tile_layout,
                        use_noalloc=use_noalloc,
                        use_pdl=use_pdl,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    14,
                    1,
                )
                progs.extend([route_grp_128, ws_fc1, ws_fc2])
            zero_f32 = _c(
                "zero_f32",
                Bvt33ZeroF32Kernel(hidden=hidden, use_pdl=use_pdl),
                1,
                2,
            )
            cast_f32 = _c(
                "cast_f32",
                Bvt33CastF32ToBf16Kernel(
                    hidden=hidden,
                    accumulate_output=False,
                    use_pdl=use_pdl,
                ),
                2,
                2,
            )
            cast_f32_accum = _c(
                "cast_f32_accum",
                Bvt33CastF32ToBf16Kernel(
                    hidden=hidden,
                    accumulate_output=True,
                    use_pdl=use_pdl,
                ),
                2,
                2,
            )
            progs.extend([zero_f32, cast_f32, cast_f32_accum])

    bundle = Bvt33CompiledPrograms(
        prep_a=prep_a,
        route_grp_16=route_grp_16,
        route_grp_128=route_grp_128,
        route_grp_96=route_grp_96,
        route_grp_192=route_grp_192,
        dec_w1_n8=dec_w1_n8,
        dec_w1_n16=dec_w1_n16,
        dec_w1_n16_splitk=dec_w1_n16_splitk,
        dec_w1_splitk_reduce=dec_w1_splitk_reduce,
        dec_w2_64=dec_w2_64,
        dec_w2_32=dec_w2_32,
        m16_w1_8w=m16_w1_8w,
        m16_w1_4w=m16_w1_4w,
        m16_w2=m16_w2,
        ws_fc1=ws_fc1,
        ws_fc2=ws_fc2,
        ws_fc1_m96=ws_fc1_m96,
        ws_fc2_m96=ws_fc2_m96,
        ws_fc1_m192=ws_fc1_m192,
        ws_fc2_m192=ws_fc2_m192,
        zero_f32=zero_f32,
        cast_f32=cast_f32,
        cast_f32_accum=cast_f32_accum,
        reduce_topk=reduce_topk,
        reduce_topk_accum=reduce_topk_accum,
    )
    if dec_w1_n16_splitk is not None:
        progs.extend([dec_w1_n16_splitk, dec_w1_splitk_reduce])
    return attach_programs(bundle, *progs)


def compile_bvt33_programs(
    spec: Bvt33ProgramSpec, tokens: int, ordinal: int = 0
) -> Bvt33CompiledPrograms:
    return _compile_bvt33_bundle(
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        spec.apply_h128_in,
        spec.apply_h128_mid,
        spec.gated,
        spec.activation,
        spec.clamp_scale,
        spec.lut_entries,
        spec.per_rate_lut,
        spec.sign_xor_mode,
        spec.tile_layout,
        spec.rate_s_bits_packed,
        spec.use_pdl,
        spec.use_noalloc,
        spec.dec_w1_pre_expand_x,
        spec.m16_w2_max_regs,
        need_prefill=(int(tokens) > int(spec.regime1_max_m)),
        ordinal=int(ordinal),
    )


def _bvt33_scratch_layout(
    E: int,
    H: int,
    I: int,
    topk: int,
    tokens: int,
    *,
    regime1_max_m: int = 1024,
) -> tuple[dict[str, tuple[int, int]], int]:
    M = max(1, int(tokens))
    R = M * topk
    max_tiles = E + R
    r_dec = min(R, 128)
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def _align_up(n: int) -> int:
        return (int(n) + BVT32_ARENA_ALIGNMENT - 1) & ~(BVT32_ARENA_ALIGNMENT - 1)

    def alloc(name: str, nbytes: int) -> None:
        nonlocal cur
        offsets[name] = (cur, int(nbytes))
        cur = _align_up(cur + max(int(nbytes), 16))

    alloc("packed_a", M * H)
    alloc("scale_flat", M * (H // 32))
    mid_base = cur
    mid_mxfp8 = _align_up(R * I) + _align_up(R * (I // 32))
    mid_dec_f16 = _align_up(r_dec * I * 2)
    offsets["d_act_raw"] = (mid_base, r_dec * I * 2)
    offsets["d_inter_a"] = (mid_base, R * I)
    offsets["d_inter_sf"] = (mid_base + _align_up(R * I), R * (I // 32))
    cur = mid_base + max(mid_mxfp8, mid_dec_f16)

    # Output union: Regime 0/1 (M <= regime1_max_m) uses FP16 per-route buffer,
    # while Regime 2 (M > regime1_max_m) uses L2-resident FP32 fused scatter buffer (M*H*4)
    # instead of 240-480 MiB route_output, saving 160-320 MiB/GPU of retained scratch VRAM.
    ro_tokens = min(M, max(1, int(regime1_max_m)))
    ro_nb = ro_tokens * topk * H * 2
    acc_nb = M * H * 4
    out_base = cur
    offsets["route_output"] = (out_base, ro_nb)
    offsets["d_accum_f32"] = (out_base, acc_nb)
    cur = _align_up(out_base + max(ro_nb, acc_nb))

    alloc("d_sorted_tok", R * 4)
    alloc("d_sorted_route", R * 4)
    alloc("d_tile_eid", max_tiles * 4)
    alloc("d_tile_off", max_tiles * 4)
    alloc("d_tile_cnt", max_tiles * 4)
    alloc("d_meta", 16 * 4)
    alloc("d_w1_splitk", min(R, 16) * 4 * 2 * I * 4)
    return offsets, max(cur, BVT32_ARENA_ALIGNMENT)


def bvt33_capacity_scratch_nbytes(spec: Bvt33ProgramSpec, tokens: int) -> int:
    eff = min(max(1, int(tokens)), BVT32_PREFILL_CHUNK_TOKENS)
    return _bvt33_scratch_layout(
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        eff,
        regime1_max_m=spec.regime1_max_m,
    )[1]


class Bvt33Pair8kNativeTPMoE:
    """100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Routed MoE Runtime."""

    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    is_bvt33_pair8k: bool = True
    full_coupled: bool = True
    # Regimes 0 and 1 (M <= regime1_max_m, including all persistent_decode calls) are bitwise
    # deterministic; Regime 2 (M > regime1_max_m) uses FP32 atomic scatter unless
    # deterministic_prefill=True is requested.
    deterministic_output: bool = True
    activation = "silu"
    swiglu_clamp_after_silu = False
    codebook = "bvt33-pair8k-e4m3"
    alphabet = "e4m3"
    scale_format = "sfb127-fp16-row"

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, str],
        *,
        layer: int,
        tp_rank: int,
        world_size: int,
        device: torch.device,
        topk: int,
        hidden: int,
        intermediate: int,
        gated: bool | None = None,
        activation: str | None = None,
        swiglu_limit: float = 10.0,
        sign_xor_mode: str | None = None,
        tile_layout: str | None = None,
        use_pdl: bool = True,
        use_noalloc: bool = True,
        dec_w1_pre_expand_x: bool = False,
        m16_w2_ctas_per_sm: int = 6,
        m16_w2_max_regs: int = 80,
        regime0_max_r: int = 48,
        regime1_max_m: int = 1024,
        m16_w1_4w_min_m: int = 48,
        deterministic_prefill: bool = False,
    ):
        self.layer = int(layer)
        self.tp_rank = int(tp_rank)
        self.world_size = int(world_size)
        dev_obj = torch.device(device)
        if dev_obj.type == "cuda" and dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        self.device = dev_obj
        self.experts = int(
            metadata.get("num_experts", tensors["w1_expert_rates"].shape[0])
        )
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        meta_act = (
            str(metadata["activation"]).strip().lower()
            if "activation" in metadata and str(metadata["activation"]).strip()
            else None
        )
        arg_act = str(activation).strip().lower() if activation is not None else None
        if meta_act is not None and arg_act is not None and meta_act != arg_act:
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE activation conflict: metadata={meta_act!r} != arg={arg_act!r}"
            )
        self.activation = arg_act or meta_act or "silu"
        if gated is not None:
            self.gated = bool(gated)
        elif "gated" in metadata:
            self.gated = str(metadata["gated"]).strip().lower() not in (
                "0",
                "false",
                "no",
            )
        elif self.activation == "clamped_relu2":
            self.gated = False
        else:
            w1s = tensors["w1_row_scales"]
            self.gated = int(w1s.shape[-1]) != int(intermediate)
        if self.activation not in SUPPORTED_ACTIVATIONS:
            extra = (
                " (ungated 'relu2' is not supported on Bvt33's 2*I gated W1 path; use 'gated_relu2')"
                if self.activation == "relu2"
                else ""
            )
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE supports activation in {sorted(SUPPORTED_ACTIVATIONS)}; "
                f"got {self.activation!r}{extra}"
            )
        self.swiglu_limit = float(swiglu_limit)
        if not math.isfinite(self.swiglu_limit) or self.swiglu_limit < 0.0:
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires finite swiglu_limit >= 0.0; got {self.swiglu_limit}"
            )
        self.clamp_scale = self.swiglu_limit
        if not (1 <= self.experts <= 512):
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires 1 <= experts <= 512, got {self.experts}"
            )
        if not (512 <= self.hidden <= 8192 and self.hidden % 128 == 0):
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires 512 <= hidden <= 8192 and hidden % 128 == 0, got {self.hidden}"
            )
        if not (128 <= self.intermediate <= 4096 and self.intermediate % 64 == 0):
            raise ValueError(
                "Bvt33Pair8kNativeTPMoE requires 128 <= intermediate <= 4096 and "
                f"intermediate % 64 == 0, got {self.intermediate}"
            )
        if not (1 <= self.topk <= self.experts):
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires 1 <= topk <= experts ({self.experts}), got {self.topk}"
            )
        codec_contract = str(
            metadata.get("codec_contract", CODEC_CONTRACT_PAIR_E4M3_V1)
        ).strip()
        if codec_contract != CODEC_CONTRACT_PAIR_E4M3_V1:
            raise ValueError(
                f"Unsupported codec_contract={codec_contract!r}; expected {CODEC_CONTRACT_PAIR_E4M3_V1!r}"
            )
        self.codec_contract = codec_contract
        if int(regime1_max_m) < 128:
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires regime1_max_m >= 128, got {regime1_max_m}"
            )
        self.use_pdl = bool(use_pdl)
        self.use_noalloc = bool(use_noalloc)
        self.dec_w1_pre_expand_x = bool(dec_w1_pre_expand_x)
        self.m16_w2_ctas_per_sm = int(m16_w2_ctas_per_sm)
        self.m16_w2_max_regs = int(m16_w2_max_regs)
        self.regime0_max_r = int(regime0_max_r)
        if not (0 <= self.regime0_max_r <= 128):
            raise ValueError(
                f"Bvt33Pair8kNativeTPMoE requires 0 <= regime0_max_r <= 128, got {self.regime0_max_r}"
            )
        self.regime1_max_m = int(regime1_max_m)
        self.m16_w1_4w_min_m = int(m16_w1_4w_min_m)
        self.deterministic_prefill = bool(deterministic_prefill)
        self.apply_h128_in = bool(int(metadata.get("apply_h128_in", "1")))
        self.apply_h128_mid = bool(int(metadata.get("apply_h128_mid", "1")))
        self.w2_output_h512_fused = bool(int(metadata.get("w2_output_h512_fused", "0")))
        if self.w2_output_h512_fused:
            raise ValueError(
                "Bvt33Pair8kNativeTPMoE does not support w2_output_h512_fused=True; "
                "output H512 fusion is not implemented in bvt33 W2 kernels"
            )
        self.sidecar_manifest_sha256: str = ""

        dev = self.device
        self.w1_codes = (
            tensors["w1_codes"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w1_expert_offsets = (
            tensors["w1_expert_offsets"].to(device=dev, dtype=torch.int64).contiguous()
        )
        self.w1_expert_rates = (
            tensors["w1_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w1_row_scales = (
            tensors["w1_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )

        self.w2_codes = (
            tensors["w2_codes"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w2_expert_offsets = (
            tensors["w2_expert_offsets"].to(device=dev, dtype=torch.int64).contiguous()
        )
        self.w2_expert_rates = (
            tensors["w2_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w2_row_scales = (
            tensors["w2_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )

        lut_meta: dict[str, object] = {}
        if "lut" in metadata:
            raw_lut_meta = metadata["lut"]
            if isinstance(raw_lut_meta, Mapping):
                lut_meta = dict(raw_lut_meta)
            elif isinstance(raw_lut_meta, str):
                if raw_lut_meta.strip():
                    try:
                        parsed = json.loads(raw_lut_meta)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON in metadata['lut']: {exc}"
                        ) from exc
                    if not isinstance(parsed, Mapping):
                        raise ValueError(
                            f"metadata['lut'] JSON must decode to a mapping; got {type(parsed).__name__}"
                        )
                    lut_meta = dict(parsed)
            elif raw_lut_meta is not None:
                raise ValueError(
                    f"metadata['lut'] must be a mapping or JSON object string; got {type(raw_lut_meta).__name__}"
                )

        resolved_xor = (
            (
                sign_xor_mode
                if sign_xor_mode is not None
                else str(
                    lut_meta.get(
                        "sign_xor_mode", metadata.get("sign_xor_mode", "pair_msb")
                    )
                )
            )
            .strip()
            .lower()
        )
        if resolved_xor not in SIGN_XOR_MODES:
            raise ValueError(
                f"Unsupported sign_xor_mode={resolved_xor!r}; expected one of {sorted(SIGN_XOR_MODES)}"
            )
        self.sign_xor_mode = resolved_xor

        self.tile_layout = str(
            tile_layout
            if tile_layout is not None
            else metadata.get("tile_layout", "n16k128")
        ).strip()
        if self.tile_layout not in TILE_LAYOUTS:
            raise ValueError(
                f"Unsupported tile_layout={self.tile_layout!r}; expected one of {sorted(TILE_LAYOUTS)}"
            )
        if self.tile_layout != "hyb_n32k64" and (self.intermediate % 128) != 0:
            raise ValueError(
                f"tile_layout={self.tile_layout!r} requires intermediate % 128 == 0, got {self.intermediate}"
            )
        if self.tile_layout == "hyb_n32k64" and resolved_xor not in ("hash_msb_d2", "pair_msb_swap"):
            raise ValueError(
                f"tile_layout='hyb_n32k64' requires explicit sign_xor_mode in ('hash_msb_d2', 'pair_msb_swap'); "
                f"got {resolved_xor!r} (do NOT overload 'pair_msb')"
            )
        self.rate_s_bits = N32K64_RATE_SBITS_FLAGSHIP
        self.rate_s_bits_packed = N32K64_DEFAULT_SBITS_PACKED
        if self.tile_layout == "hyb_n32k64":
            def _parse_int_seq(key: str):
                raw = metadata.get(key)
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    return None
                val = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(val, (list, tuple)):
                    raise ValueError(f"metadata[{key!r}] must be a list/tuple of ints; got {val!r}")
                return tuple(int(x) for x in val)

            hdr_rate_ids = _parse_int_seq("rate_ids")
            if hdr_rate_ids is not None and hdr_rate_ids != (0, 1, 3, 5, 6, 7):
                raise ValueError(
                    f"tile_layout='hyb_n32k64' requires rate_ids=(0, 1, 3, 5, 6, 7); got {hdr_rate_ids}"
                )
            hdr_k_step = _parse_int_seq("rate_k_step")
            if hdr_k_step is not None and hdr_k_step != (3, 4, 5, 6, 7, 8):
                raise ValueError(
                    f"tile_layout='hyb_n32k64' requires rate_k_step=(3, 4, 5, 6, 7, 8); got {hdr_k_step}"
                )
            hdr_s_bits = _parse_int_seq("rate_s_bits")
            self.rate_s_bits = (
                tuple(hdr_s_bits) if hdr_s_bits is not None else N32K64_RATE_SBITS_FLAGSHIP
            )
            self.rate_s_bits_packed = pack_n32k64_rate_sbits(self.rate_s_bits)
        allow_dual2 = (resolved_xor == "hyb_octant_dual2") or (
            self.tile_layout in ("hyb_4x32", "hyb_n32k64") and resolved_xor == "pair_msb_swap"
        )
        w1_rates = validate_pair8k_expert_rates(
            self.w1_expert_rates, label="w1_expert_rates", allow_dual2=allow_dual2
        )
        w2_rates = validate_pair8k_expert_rates(
            self.w2_expert_rates, label="w2_expert_rates", allow_dual2=allow_dual2
        )
        active_rates = tuple(sorted(set(w1_rates) | set(w2_rates)))

        lut_tensor_name = str(lut_meta.get("tensor_name", "")).strip()
        lut_raw = None
        for cand in (
            lut_tensor_name,
            "codebook_lut_u16",
            "pair8k_lut_u16",
            "codebook_lut_u8",
            "pair8k_lut_u8",
        ):
            if cand and cand in tensors:
                lut_raw = tensors[cand]
                break
        if lut_raw is None:
            lut_raw = build_canonical_pair8k_u16().copy()

        lut_2d, num_luts, lut_entries = validate_codebook_lut_u16(
            lut_raw, active_rate_ids=active_rates
        )
        if "lut_entries" in lut_meta and int(lut_meta["lut_entries"]) != lut_entries:
            raise ValueError(
                f"metadata lut.lut_entries={lut_meta['lut_entries']} != tensor lut_entries={lut_entries}"
            )
        if "num_luts" in lut_meta and int(lut_meta["num_luts"]) != num_luts:
            raise ValueError(
                f"metadata lut.num_luts={lut_meta['num_luts']} != tensor num_luts={num_luts}"
            )
        self.lut_entries = int(lut_entries)
        dual2_rates = sorted(set(active_rates) & PAIR8K_DUAL2_RATE_IDS)
        if dual2_rates and self.lut_entries < 4096:
            raise ValueError(
                f"Dual-plane rates {dual2_rates} require lut_entries >= 4096; "
                f"got lut_entries={self.lut_entries}"
            )
        self.num_luts = int(num_luts)
        self.per_rate_lut = self.num_luts > 1
        self.codebook_lut_sha256 = codebook_lut_sha256(
            lut_2d, active_rate_ids=active_rates
        )
        self.pair8k_lut_sha256 = self.codebook_lut_sha256
        if "sha256" in lut_meta and str(lut_meta["sha256"]).strip():
            expected_sha = str(lut_meta["sha256"]).strip().lower()
            if expected_sha != self.codebook_lut_sha256:
                raise ValueError(
                    f"Codebook LUT SHA-256 mismatch: metadata={expected_sha}, "
                    f"tensor={self.codebook_lut_sha256}"
                )

        # Enforce SM120 99 KiB SMEM ceiling derived from the exact kernel SMEM layouts.
        lut_u32 = self.lut_entries // 2
        ws_smem_u32 = (
            (
                WS_FC1_UNGATED_M96_BASE_SMEM_U32 + lut_u32,
                WS_FC2_M96_BASE_SMEM_U32 + lut_u32,
                WS_FC1_UNGATED_M192_BASE_SMEM_U32 + lut_u32,
                WS_FC2_M192_BASE_SMEM_U32 + lut_u32,
            )
            if _use_ungated_m96_m192(self.gated, self.tile_layout)
            else (
                WS_FC1_BASE_SMEM_U32 + lut_u32,
                WS_FC2_BASE_SMEM_U32 + lut_u32,
            )
        )
        max_smem_bytes = (
            max(
                dec_w1_n8_smem_u32(self.hidden, self.lut_entries),
                dec_w1_n16_smem_u32(
                    self.hidden, self.lut_entries, self.dec_w1_pre_expand_x
                ),
                dec_w2_smem_u32(self.intermediate, self.lut_entries),
                M16_W1_4W_BASE_SMEM_U32 + lut_u32,
                M16_W1_8W_BASE_SMEM_U32 + lut_u32,
                M16_W2_BASE_SMEM_U32 + lut_u32,
                *ws_smem_u32,
            )
            * 4
        )
        if max_smem_bytes > _SM120_MAX_SMEM_BYTES:
            raise ValueError(
                f"Bvt33 SMEM requirement {max_smem_bytes} B exceeds SM120 ceiling "
                f"{_SM120_MAX_SMEM_BYTES} B (hidden={self.hidden}, inter={self.intermediate}, "
                f"lut_entries={self.lut_entries})"
            )

        self.pair8k_lut_u8 = (
            torch.from_numpy(lut_2d.copy())
            .to(device=dev)
            .contiguous()
            .view(torch.uint8)
        )

        self.gate_up_suh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.down_svh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.rate_set = tuple(PAIR8K_RATE_ID_NAMES[r] for r in active_rates)
        self._compiled: Bvt33CompiledPrograms | None = None
        self._compiled_max_tokens: int = 0

    @property
    def program_spec(self) -> Bvt33ProgramSpec:
        return Bvt33ProgramSpec(
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            topk=self.topk,
            apply_h128_in=self.apply_h128_in,
            apply_h128_mid=self.apply_h128_mid,
            gated=self.gated,
            activation=self.activation,
            clamp_scale=self.clamp_scale,
            lut_entries=self.lut_entries,
            per_rate_lut=self.per_rate_lut,
            sign_xor_mode=self.sign_xor_mode,
            tile_layout=self.tile_layout,
            rate_s_bits_packed=self.rate_s_bits_packed,
            use_pdl=self.use_pdl,
            use_noalloc=self.use_noalloc,
            dec_w1_pre_expand_x=self.dec_w1_pre_expand_x,
            m16_w2_ctas_per_sm=self.m16_w2_ctas_per_sm,
            m16_w2_max_regs=self.m16_w2_max_regs,
            regime0_max_r=self.regime0_max_r,
            regime1_max_m=self.regime1_max_m,
            m16_w1_4w_min_m=self.m16_w1_4w_min_m,
        )

    @property
    def persistent_tensors(self) -> tuple[str, ...]:
        return (
            "w1_codes",
            "w1_expert_offsets",
            "w1_expert_rates",
            "w1_row_scales",
            "w2_codes",
            "w2_expert_offsets",
            "w2_expert_rates",
            "w2_row_scales",
            "pair8k_lut_u8",
            "gate_up_suh",
            "down_svh",
        )

    @property
    def resident_nbytes(self) -> int:
        return sum(
            getattr(self, k).numel() * getattr(self, k).element_size()
            for k in self.persistent_tensors
        )

    def scratch_specs(self, device: torch.device, tokens: int, config=None) -> tuple:
        del config
        return (
            scratch_buffer_spec(
                "trellismx_p8",
                nbytes=bvt33_capacity_scratch_nbytes(self.program_spec, int(tokens)),
                device=device,
                alignment=BVT32_ARENA_ALIGNMENT,
            ),
        )

    def launch_spec(self, config=None) -> Bvt33ProgramSpec:
        del config
        return self.program_spec

    def install_compiled_programs(
        self, programs: Bvt33CompiledPrograms, tokens: int = 0, config=None
    ) -> None:
        del config
        self._compiled = programs
        self._compiled_max_tokens = max(self._compiled_max_tokens, int(tokens))

    def _require_programs(
        self, tokens: int, *, force_prefill: bool = False
    ) -> Bvt33CompiledPrograms:
        need_prefill = bool(force_prefill) or (int(tokens) > self.regime1_max_m)
        if self._compiled is None or (need_prefill and not self._compiled.has_prefill):
            ordinal = int(self.device.index) if self.device.index is not None else 0
            req_toks = max(
                int(tokens),
                self._compiled_max_tokens,
                self.regime1_max_m + 1 if need_prefill else 0,
            )
            self._compiled = compile_bvt33_programs(
                self.program_spec, req_toks, ordinal
            )
            self._compiled_max_tokens = max(self._compiled_max_tokens, req_toks)
        return self._compiled

    def scratch_views(
        self, tokens: int, scratch: torch.Tensor, config=None
    ) -> dict[str, torch.Tensor]:
        del config
        M = max(1, int(tokens))
        if M > self.regime1_max_m:
            raise ValueError(
                f"Bvt33 scratch_views route_output requires M <= regime1_max_m ({self.regime1_max_m}), got M={M}"
            )
        offs, req = _bvt33_scratch_layout(
            self.experts,
            self.hidden,
            self.intermediate,
            self.topk,
            M,
            regime1_max_m=self.regime1_max_m,
        )
        if scratch.numel() * scratch.element_size() < req:
            raise ValueError(
                f"Bvt33 scratch too small: {scratch.numel() * scratch.element_size()} < {req}"
            )
        raw = scratch.view(torch.uint8)
        pa_off, pa_nb = offs["packed_a"]
        sf_off, sf_nb = offs["scale_flat"]
        ro_off, ro_nb = offs["route_output"]
        return {
            "packed_a": raw[pa_off : pa_off + pa_nb].view(M, self.hidden),
            "scale_flat": raw[sf_off : sf_off + sf_nb].view(M, self.hidden // 32),
            "route_output": raw[ro_off : ro_off + ro_nb]
            .view(torch.float16)
            .view(M, self.topk, self.hidden),
            "gate_up_suh": self.gate_up_suh,
            "down_svh": self.down_svh,
            "supports_prepacked_input": True,
            "p8_input_mode": "bvt32_h128",
            "rp2_stride": 0,
            "fp16_route_output": True,
        }

    def _run_chunk(
        self,
        x: torch.Tensor | None,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor | None,
        output: torch.Tensor | None,
        *,
        scratch: torch.Tensor,
        prepacked_input: bool,
        per_route_out: bool,
        accumulate_output: bool = False,
        reserve_sms: int = 0,
        force_regime: int = -1,
        force_m16_w1: str = "",
        force_dec_n_rep: int = 0,
        force_dec_split_k: int = 0,
    ) -> torch.Tensor:
        validate_reserve_sms(reserve_sms)
        M = int(topk_ids.shape[0])
        R = M * self.topk
        regime = int(force_regime)
        if regime < 0:
            if M <= 128 and R <= self.regime0_max_r:
                regime = 0
            elif M <= self.regime1_max_m or per_route_out:
                regime = 1
            else:
                regime = 2
        if regime not in (0, 1, 2):
            raise ValueError(f"Invalid Bvt33 regime={regime}; expected 0, 1, or 2")
        if regime == 0 and R > 128:
            raise ValueError(
                f"Bvt33 Regime 0 scratch (d_act_raw) supports R <= 128; got R={R} (M={M}, topk={self.topk})"
            )
        if regime == 2 and per_route_out:
            raise ValueError(
                "Bvt33 Regime 2 uses fused FP32 scatter and does not support per_route_out=True"
            )
        uses_internal_route_buf = regime < 2 and not (
            per_route_out and output is not None
        )
        if uses_internal_route_buf and M > self.regime1_max_m:
            raise ValueError(
                f"Bvt33 Regime {regime} internal route_output scratch requires "
                f"M <= regime1_max_m ({self.regime1_max_m}), got M={M}"
            )
        progs = self._require_programs(M, force_prefill=(regime == 2))
        offs, req = _bvt33_scratch_layout(
            self.experts,
            self.hidden,
            self.intermediate,
            self.topk,
            M,
            regime1_max_m=self.regime1_max_m,
        )
        raw = scratch.view(torch.uint8)
        if raw.numel() < req:
            raise ValueError(
                f"Bvt33 scratch too small for M={M}: {raw.numel()} < {req}"
            )

        def v(name: str) -> torch.Tensor:
            o, nb = offs[name]
            return raw[o : o + nb]

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            eff_sms = effective_cooperative_sms(self.device, reserve_sms, stream=stream)
            p_pa = _ptr(v("packed_a"))
            p_sf = _ptr(v("scale_flat"))
            p_lut = _ptr(self.pair8k_lut_u8)

            if not prepacked_input:
                assert x is not None
                x_c = x if x.is_contiguous() else x.contiguous()
                progs.prep_a(_ptr(x_c), p_pa, p_sf, Int32(M), stream)

            ids_c = (
                topk_ids
                if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            route_buf = (
                output
                if (per_route_out and output is not None)
                else (
                    v("route_output")
                    .view(torch.float16)
                    .view(M, self.topk, self.hidden)
                    if regime < 2
                    else v("d_accum_f32")
                )
            )
            p_rt = _ptr(route_buf)

            p_w1c, p_w1o, p_w1r, p_w1s = (
                _ptr(self.w1_codes),
                _ptr(self.w1_expert_offsets),
                _ptr(self.w1_expert_rates),
                _ptr(self.w1_row_scales),
            )
            p_w2c, p_w2o, p_w2r, p_w2s = (
                _ptr(self.w2_codes),
                _ptr(self.w2_expert_offsets),
                _ptr(self.w2_expert_rates),
                _ptr(self.w2_row_scales),
            )
            p_ids = _ptr(ids_c)

            if regime == 0:
                p_act = _ptr(v("d_act_raw"))
                if self.tile_layout not in ("hyb_4x32", "hyb_n32k64") and (force_dec_n_rep < 0 or (force_dec_n_rep == 0 and R <= 16)):
                    # M=1..2 (R<=16): N=8 maximizes CTA wave balance across mixed rates
                    progs.dec_w1_n8(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_ids,
                        p_act,
                        Int32(R),
                        stream,
                    )
                else:
                    rep_w1 = int(force_dec_n_rep) if force_dec_n_rep > 0 else 1
                    split_k_w1 = int(force_dec_split_k)
                    if split_k_w1 <= 0 and self.tile_layout in ("hyb_4x32", "hyb_n32k64") and R <= 16 and rep_w1 == 1:
                        gx = (self.intermediate + 31) // 32
                        if self.tile_layout == "hyb_n32k64" and (self.hidden // 64) >= 8:
                            # Fill 1 wave (<= 5 CTAs/SM) to eliminate tail waves!
                            if gx * R * 4 <= eff_sms * 5:
                                split_k_w1 = 4
                            elif gx * R * 2 <= eff_sms * 5:
                                split_k_w1 = 2
                            else:
                                split_k_w1 = 1
                        elif gx * R < eff_sms:
                            split_k_w1 = 4 if (gx * R * 2 < eff_sms and (self.hidden // 64) >= 8) else 2
                        else:
                            split_k_w1 = 1
                    if split_k_w1 > 1 and progs.dec_w1_n16_splitk is not None and R <= 16:
                        p_sk = _ptr(v("d_w1_splitk"))
                        progs.dec_w1_n16_splitk(
                            p_w1c,
                            p_w1o,
                            p_w1r,
                            p_lut,
                            p_pa,
                            p_sf,
                            p_ids,
                            p_sk,
                            Int32(R),
                            Int32(rep_w1),
                            Int32(min(split_k_w1, 4)),
                            stream,
                        )
                        progs.dec_w1_splitk_reduce(
                            p_sk,
                            p_w1s,
                            p_ids,
                            p_act,
                            Int32(R),
                            Int32(min(split_k_w1, 4)),
                            stream,
                        )
                    else:
                        progs.dec_w1_n16(
                            p_w1c,
                            p_w1o,
                            p_w1r,
                            p_w1s,
                            p_lut,
                            p_pa,
                            p_sf,
                            p_ids,
                            p_act,
                            Int32(R),
                            Int32(rep_w1),
                            stream,
                        )

                n64_tiles = self.hidden // 64
                if force_dec_n_rep <= 0 and R <= 8:
                    # M=1 (R=8): n_tile=32 gives 1,280 CTAs <= 1,504 (8 CTAs/SM -> 1 full wave)
                    progs.dec_w2_32(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_lut,
                        p_act,
                        p_ids,
                        p_rt,
                        Int32(R),
                        Int32(1),
                        stream,
                    )
                else:
                    rep_w2 = (
                        int(force_dec_n_rep)
                        if force_dec_n_rep > 0
                        else _pick_n_rep(n64_tiles, R, eff_sms * 6)
                    )
                    progs.dec_w2_64(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_lut,
                        p_act,
                        p_ids,
                        p_rt,
                        Int32(R),
                        Int32(rep_w2),
                        stream,
                    )
            elif regime == 1:
                p_stok, p_srt = _ptr(v("d_sorted_tok")), _ptr(v("d_sorted_route"))
                p_teid, p_toff, p_tcnt, p_meta = (
                    _ptr(v("d_tile_eid")),
                    _ptr(v("d_tile_off")),
                    _ptr(v("d_tile_cnt")),
                    _ptr(v("d_meta")),
                )
                p_ia, p_isf = _ptr(v("d_inter_a")), _ptr(v("d_inter_sf"))
                progs.route_grp_16(
                    p_ids,
                    p_w1r,
                    p_stok,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    Int32(M),
                    stream,
                )
                # Empirically optimal GB202 schedule: 8W beats 4W on M=16..24; 4W wins on M=8..15 & M>=32 (96-100.6% GDDR7 peak)
                use_4w = (not self.gated) or (force_m16_w1 == "4w") or (
                    force_m16_w1 == "" and (M < 16 or M >= self.m16_w1_4w_min_m)
                )
                if use_4w:
                    progs.m16_w1_4w(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        Int32(eff_sms * 4),
                        stream,
                    )
                else:
                    progs.m16_w1_8w(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        Int32(eff_sms * 2),
                        stream,
                    )
                progs.m16_w2(
                    p_w2c,
                    p_w2o,
                    p_w2r,
                    p_w2s,
                    p_lut,
                    p_ia,
                    p_isf,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    Int32(eff_sms * self.m16_w2_ctas_per_sm),
                    stream,
                )
            else:
                assert topk_weights is not None
                if accumulate_output and output is None:
                    raise ValueError(
                        "Bvt33Pair8kNativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
                    )
                wts_c = (
                    topk_weights
                    if (
                        topk_weights.dtype == torch.float32
                        and topk_weights.is_contiguous()
                    )
                    else topk_weights.to(torch.float32).contiguous()
                )
                out_bf16 = (
                    output
                    if output is not None
                    else torch.empty(
                        (M, self.hidden), dtype=torch.bfloat16, device=self.device
                    )
                )
                p_stok, p_srt = _ptr(v("d_sorted_tok")), _ptr(v("d_sorted_route"))
                p_teid, p_toff, p_tcnt, p_meta = (
                    _ptr(v("d_tile_eid")),
                    _ptr(v("d_tile_off")),
                    _ptr(v("d_tile_cnt")),
                    _ptr(v("d_meta")),
                )
                p_ia, p_isf = _ptr(v("d_inter_a")), _ptr(v("d_inter_sf"))
                p_acc = _ptr(v("d_accum_f32"))
                if progs.ws_fc1 is not None:
                    rg_ws = progs.route_grp_128
                    k_ws_fc1 = progs.ws_fc1
                    k_ws_fc2 = progs.ws_fc2
                    ws_fc1_ctas = Int32(eff_sms)
                    ws_fc2_ctas = Int32(eff_sms * 2)
                elif M * self.topk <= self.experts * (
                    144 if self.tile_layout == "hyb_n32k64" else 96
                ):
                    rg_ws = progs.route_grp_96
                    k_ws_fc1 = progs.ws_fc1_m96
                    k_ws_fc2 = progs.ws_fc2_m96
                    lut_u32 = self.lut_entries // 2
                    m96_fc1_2cta = (
                        (WS_FC1_UNGATED_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024
                    ) * 2 <= _SM120_MAX_SMEM_BYTES
                    m96_fc2_2cta = (
                        (WS_FC2_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024
                    ) * 2 <= _SM120_MAX_SMEM_BYTES
                    ws_fc1_ctas = Int32(eff_sms * 2 if m96_fc1_2cta else eff_sms)
                    ws_fc2_ctas = Int32(eff_sms * 2 if m96_fc2_2cta else eff_sms)
                else:
                    rg_ws = progs.route_grp_192
                    k_ws_fc1 = progs.ws_fc1_m192
                    k_ws_fc2 = progs.ws_fc2_m192
                    ws_fc1_ctas = Int32(eff_sms)
                    ws_fc2_ctas = Int32(eff_sms)
                rg_ws(
                    p_ids,
                    p_w1r,
                    p_stok,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_acc,
                    Int32(M),
                    stream,
                )
                progs.zero_f32(p_acc, Int32(M), Int32(eff_sms), stream)
                k_ws_fc1(
                    p_w1c,
                    p_w1o,
                    p_w1r,
                    p_w1s,
                    p_lut,
                    p_pa,
                    p_sf,
                    p_stok,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_ia,
                    p_isf,
                    ws_fc1_ctas,
                    stream,
                )
                k_ws_fc2(
                    p_w2c,
                    p_w2o,
                    p_w2r,
                    p_w2s,
                    p_lut,
                    p_ia,
                    p_isf,
                    p_srt,
                    _ptr(wts_c),
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_acc,
                    ws_fc2_ctas,
                    stream,
                )
                caster = progs.cast_f32_accum if accumulate_output else progs.cast_f32
                caster(p_acc, _ptr(out_bf16), Int32(M), Int32(eff_sms), stream)
                return out_bf16

            if per_route_out:
                return route_buf

            assert topk_weights is not None
            if accumulate_output and output is None:
                raise ValueError(
                    "Bvt33Pair8kNativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
                )
            wts_c = (
                topk_weights
                if (
                    topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
                )
                else topk_weights.to(torch.float32).contiguous()
            )
            out_bf16 = (
                output
                if output is not None
                else torch.empty(
                    (M, self.hidden), dtype=torch.bfloat16, device=self.device
                )
            )
            reducer = (
                progs.reduce_topk_accum if accumulate_output else progs.reduce_topk
            )
            reducer(p_rt, p_ids, _ptr(wts_c), _ptr(out_bf16), Int32(M), stream)
            return out_bf16

    @staticmethod
    def _has_real_storage(t: torch.Tensor) -> bool:
        return (
            not isinstance(t, torch._subclasses.fake_tensor.FakeTensor)
            and t.untyped_storage().data_ptr() != 0
        )

    @classmethod
    def _validate_real_storage_guards(
        cls,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        scratch: torch.Tensor,
    ) -> None:
        """Validate 16B alignment and scratch disjointness on real storage (safe under FakeTensorMode)."""
        if cls._has_real_storage(x):
            if not x.is_contiguous() or x.data_ptr() % 16 != 0:
                raise ValueError(
                    "Bvt33Pair8kNativeTPMoE input x must be contiguous and 16-byte aligned"
                )
        if cls._has_real_storage(out):
            if not out.is_contiguous() or out.data_ptr() % 16 != 0:
                raise ValueError(
                    "Bvt33Pair8kNativeTPMoE output must be contiguous and 16-byte aligned"
                )
        if cls._has_real_storage(scratch):
            s_lo = scratch.data_ptr()
            s_hi = s_lo + scratch.numel() * scratch.element_size()
            for label, tensor in (
                ("input x", x),
                ("topk_ids", topk_ids),
                ("topk_weights", topk_weights),
                ("output", out),
            ):
                if cls._has_real_storage(tensor) and tensor.numel() > 0:
                    t_lo = tensor.data_ptr()
                    t_hi = t_lo + tensor.numel() * tensor.element_size()
                    if t_lo < s_hi and s_lo < t_hi:
                        raise ValueError(
                            f"Bvt33Pair8kNativeTPMoE {label} tensor must not alias scratch arena"
                        )

    def run_routed_fc1_fc2(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        prepacked_input: bool = True,
    ) -> tuple[torch.Tensor, bool]:
        """Stage-2 entry for persistent_decode (returns FP16 [M, topk, H] route_output, True)."""
        del config, topk_weights
        validate_reserve_sms(reserve_sms)
        route_buf = self._run_chunk(
            None,
            topk_ids,
            None,
            None,
            scratch=scratch,
            prepacked_input=prepacked_input,
            per_route_out=True,
            reserve_sms=reserve_sms,
        )
        return route_buf, True

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        skip_zero_scatter: bool = False,
        force_regime: int = -1,
        force_m16_w1: str = "",
        force_dec_n_rep: int = 0,
        force_dec_split_k: int = 0,
    ) -> torch.Tensor:
        del config
        validate_reserve_sms(reserve_sms)
        M = int(x.shape[0])
        acc = bool(skip_zero_scatter)
        if acc and output is None:
            raise ValueError(
                "Bvt33Pair8kNativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
            )
        out = (
            output
            if output is not None
            else torch.empty((M, self.hidden), dtype=torch.bfloat16, device=self.device)
        )
        if M == 0:
            return out
        self._validate_real_storage_guards(x, topk_ids, topk_weights, out, scratch)
        chunk_tokens = (
            min(self.regime1_max_m, BVT32_PREFILL_CHUNK_TOKENS)
            if (self.deterministic_prefill and force_regime != 2)
            else BVT32_PREFILL_CHUNK_TOKENS
        )
        if M <= chunk_tokens:
            return self._run_chunk(
                x,
                topk_ids,
                topk_weights,
                out,
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                reserve_sms=reserve_sms,
                force_regime=force_regime,
                force_m16_w1=force_m16_w1,
                force_dec_n_rep=force_dec_n_rep,
            )
        for off in range(0, M, chunk_tokens):
            end = min(off + chunk_tokens, M)
            self._run_chunk(
                x[off:end],
                topk_ids[off:end],
                topk_weights[off:end],
                out[off:end],
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                reserve_sms=reserve_sms,
                force_regime=force_regime,
                force_m16_w1=force_m16_w1,
                force_dec_n_rep=force_dec_n_rep,
            )
        return out
