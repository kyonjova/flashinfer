# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM120 GPU PreparationSession tests for exported SM120 PDL fusion ops."""

from __future__ import annotations

import pytest
import torch

import b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import PreparationSession, PreparedCall


def _requires_sm12x() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cap = torch.cuda.get_device_capability()
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"SM120/SM121 required, got SM{cap[0]}{cap[1]}")


def test_bundle_restore_tolerates_unannotated_aot_placeholders() -> None:
    from b12x.norm.mhc._fused_mhc_combine_norm_mxfp8 import (
        _FusedMhcCombineNormMxfp8Bundle,
    )
    from b12x.quantization.mxfp8._fused_act_mxfp8 import (
        _restore_fused_act_mxfp8_bundle,
    )
    from b12x.quantization.nvfp4._fused_act_nvfp4 import (
        _restore_fused_act_nvfp4_bundle,
    )

    class _UnavailablePlaceholder:
        pass

    ph = _UnavailablePlaceholder()
    b_nvfp4 = _restore_fused_act_nvfp4_bundle(
        (ph,),
        {
            "max_m": 128,
            "intermediate_size": 1024,
            "activation": "silu_and_mul",
            "w13_layout": "w31",
            "scale_layout": "swizzled_128x4",
            "emit_act": False,
            "dynamic_global_scale": False,
            "per_row_global_scale": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert b_nvfp4.programs == (ph,)

    b_mxfp8 = _restore_fused_act_mxfp8_bundle(
        (ph,),
        {
            "max_m": 128,
            "intermediate_size": 1024,
            "activation": "relu2",
            "w13_layout": "w13",
            "scale_layout": "swizzled_128x4",
            "emit_act": False,
            "emit_scale_rows": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert b_mxfp8.programs == (ph,)

    b_mhc = _FusedMhcCombineNormMxfp8Bundle(
        _kernels=(ph,),
        max_tokens=128,
        hidden_size=4096,
        has_pre_mix=True,
        pre_mix_dtype="float32",
        weight_dtype="bfloat16",
        norm_precision="fp32",
        scale_layout="swizzled_128x4",
        round_combined=True,
        eps_outside_sqrt=False,
        emit_norm_bf16=False,
        emit_combined_bf16=False,
        min_amax=0.0,
        use_pdl=True,
        device_ordinal=0,
    )
    assert b_mhc.programs == (ph,)
    assert getattr(b_nvfp4, "__b12x_programs__", None) is None
    assert getattr(b_mxfp8, "__b12x_programs__", None) is None
    assert getattr(b_mhc, "__b12x_programs__", None) is None

    from b12x._lib.compile_plan import program_keys

    # Valid carrier-free callables/strings (used by CPU compile-isolation mocks)
    # still attach empty program_keys so _record_and_retain succeeds.
    b_nvfp4_mock = _restore_fused_act_nvfp4_bundle(
        ("compiled_1",),
        {
            "max_m": 128,
            "intermediate_size": 1024,
            "activation": "silu_and_mul",
            "w13_layout": "w31",
            "scale_layout": "swizzled_128x4",
            "emit_act": False,
            "dynamic_global_scale": False,
            "per_row_global_scale": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert program_keys(b_nvfp4_mock) == ()
    b_mxfp8_mock = _restore_fused_act_mxfp8_bundle(
        (lambda *a, **k: None,),
        {
            "max_m": 128,
            "intermediate_size": 1024,
            "activation": "relu2",
            "w13_layout": "w13",
            "scale_layout": "swizzled_128x4",
            "emit_act": False,
            "emit_scale_rows": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert program_keys(b_mxfp8_mock) == ()
    b_mhc_mock = _FusedMhcCombineNormMxfp8Bundle(
        _kernels=(lambda *a, **k: None,),
        max_tokens=128,
        hidden_size=4096,
        has_pre_mix=True,
        pre_mix_dtype="float32",
        weight_dtype="bfloat16",
        norm_precision="fp32",
        scale_layout="swizzled_128x4",
        round_combined=True,
        eps_outside_sqrt=False,
        emit_norm_bf16=False,
        emit_combined_bf16=False,
        min_amax=0.0,
        use_pdl=True,
        device_ordinal=0,
    )
    assert program_keys(b_mhc_mock) == ()


def test_pdl_fusion_wave_registry_and_exports_cpu() -> None:
    assert "attention.fused_rope_nvfp4_kv" in b12x._OPS
    assert "moe.combine_norm" in b12x._OPS
    assert (
        b12x.find_op("attention.fused_rope_nvfp4_kv").qualname
        == "attention.fused_rope_nvfp4_kv"
    )
    assert b12x.find_op("moe.combine_norm").qualname == "moe.combine_norm"

    from b12x import gemm
    from b12x.attention import fused_rope_nvfp4_kv
    from b12x.moe import combine_norm
    from b12x.norm import mhc
    from b12x.quantization import mxfp8, nvfp4

    assert fused_rope_nvfp4_kv.SUPPORTS_FUSED_ROPE_NVFP4_KV is True
    assert nvfp4.SUPPORTS_FUSED_ACT_NVFP4 is True
    assert mxfp8.SUPPORTS_FUSED_ACT_MXFP8 is True
    assert combine_norm.SUPPORTS_FUSED_MOE_COMBINE_NORM is True
    assert mhc.SUPPORTS_FUSED_MHC_COMBINE_NORM_MXFP8 is True
    assert callable(gemm.nvfp4_mm_bases)

    # Plan declarations are metadata-only and work on CPU without GPU compilation.
    p1 = fused_rope_nvfp4_kv.plan(
        fused_rope_nvfp4_kv.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=128,
            page_size=64,
        )
    )
    p2 = nvfp4.plan_fused_act(
        nvfp4.FusedActCaps(
            device="cuda:0",
            max_m=16,
            intermediate_size=256,
            activation="silu_and_mul",
            w13_layout="w31",
        )
    )
    p3 = mxfp8.plan_fused_act(
        mxfp8.FusedActCaps(
            device="cuda:0",
            max_m=16,
            intermediate_size=256,
            activation="relu2",
        )
    )
    p4 = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0",
            hidden_size=256,
            top_k=4,
            has_shared_expert=True,
            has_residual=True,
            norm_dtype="fp32",
        )
    )
    p5 = mhc.plan_combine_norm_mxfp8(
        mhc.FusedMhcCombineNormMxfp8Caps(
            device="cuda:0",
            max_tokens=16,
            hidden_size=256,
            has_pre_mix=True,
        )
    )
    assert p1.component_id == "attention.fused_rope_nvfp4_kv"
    assert p2.component_id == "quantization.nvfp4_fused_act"
    assert p3.component_id == "quantization.mxfp8_fused_act"
    assert p4.component_id == "moe.combine_norm"
    assert p5.component_id == "norm.mhc_combine_norm_mxfp8"

    b12x.clear_all_caches()


def test_prepared_fused_rope_nvfp4_kv_compile_and_graph_gpu() -> None:
    _requires_sm12x()
    from b12x.attention import fused_rope_nvfp4_kv

    device = torch.device("cuda", 0)
    torch.manual_seed(0)
    t, hq, hkv, d, p = 8, 8, 2, 128, 64
    pages = 4
    q = torch.randn((t, hq, d), dtype=torch.bfloat16, device=device)
    k = torch.randn((t, hkv, d), dtype=torch.bfloat16, device=device)
    v = torch.randn((t, hkv, d), dtype=torch.bfloat16, device=device)
    q_out = torch.empty_like(q)
    k_cache = torch.zeros((pages, p, hkv, d // 2), dtype=torch.uint8, device=device)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros((pages, p, hkv, d // 16), dtype=torch.uint8, device=device)
    v_scales = torch.zeros_like(k_scales)
    slots = torch.arange(t, dtype=torch.int64, device=device)
    positions = torch.arange(t, dtype=torch.int64, device=device)
    inv_freq, mscale = fused_rope_nvfp4_kv.make_rope_inv_freq(d, device=device)
    qw = torch.ones((d,), dtype=torch.bfloat16, device=device)
    kw = torch.ones((d,), dtype=torch.bfloat16, device=device)

    plan = fused_rope_nvfp4_kv.plan(
        fused_rope_nvfp4_kv.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            rope_dim=d,
            page_size=p,
            has_qk_norm=True,
            norm_weight_bf16=True,
            use_pdl=True,
        )
    )
    with PreparationSession(device=device) as session:
        session.prepare(
            (
                plan.request(
                    name="test_fused_rope_nvfp4_kv",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            query=q,
                            key=k,
                            value=v,
                            q_out=q_out,
                            k_cache=k_cache,
                            k_scales=k_scales,
                            v_cache=v_cache,
                            v_scales=v_scales,
                            slot_mapping=slots,
                            positions=positions,
                            inv_freq=inv_freq,
                            q_norm_weight=qw,
                            k_norm_weight=kw,
                            eps=1e-6,
                            mscale=mscale,
                        )
                    ),
                ),
            ),
            autotune=False,
        )

        def _fn(q_, k_, v_, qo_, kc_, ks_, vc_, vs_, sl_, pos_, inv_, qw_, kw_):
            fused_rope_nvfp4_kv.run(
                plan,
                query=q_,
                key=k_,
                value=v_,
                q_out=qo_,
                k_cache=kc_,
                k_scales=ks_,
                v_cache=vc_,
                v_scales=vs_,
                slot_mapping=sl_,
                positions=pos_,
                inv_freq=inv_,
                q_norm_weight=qw_,
                k_norm_weight=kw_,
                eps=1e-6,
                mscale=mscale,
            )
            return qo_

        compiled_fn = torch.compile(_fn, fullgraph=True)
        with kernel_resolution_guard():
            compiled_fn(
                q,
                k,
                v,
                q_out,
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                slots,
                positions,
                inv_freq,
                qw,
                kw,
            )
            torch.cuda.synchronize()

    ref_q = torch.empty_like(q)
    ref_kc = torch.zeros_like(k_cache)
    ref_ks = torch.zeros_like(k_scales)
    ref_vc = torch.zeros_like(v_cache)
    ref_vs = torch.zeros_like(v_scales)
    fused_rope_nvfp4_kv.fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q,
        key=k,
        value=v,
        q_out=ref_q,
        k_cache=ref_kc,
        k_scales=ref_ks,
        v_cache=ref_vc,
        v_scales=ref_vs,
        slot_mapping=slots,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
    )
    torch.testing.assert_close(q_out.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(k_cache, ref_kc)
    assert torch.equal(v_cache, ref_vc)


def test_prepared_fused_act_nvfp4_mxfp8_combine_norm_and_mhc_gpu() -> None:
    _requires_sm12x()
    from b12x.moe import combine_norm
    from b12x.norm import mhc
    from b12x.quantization import mxfp8, nvfp4

    device = torch.device("cuda", 0)
    torch.manual_seed(1)
    m, inter, h = 16, 256, 256

    # 1) FusedActNvfp4 + PreparationSession + torch.compile
    x_gu = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device)
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_shape = nvfp4.fused_act_nvfp4_scale_shape(
        m, inter, scale_layout="swizzled_128x4"
    )
    fp4_sf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    p_nvfp4 = nvfp4.plan_fused_act(
        nvfp4.FusedActCaps(
            device=device,
            max_m=m,
            intermediate_size=inter,
            activation="silu_and_mul",
            w13_layout="w31",
            scale_layout="swizzled_128x4",
            use_pdl=True,
        )
    )

    # 2) FusedActMxfp8 + PreparationSession + torch.compile
    x_r2 = torch.randn((m, inter), dtype=torch.bfloat16, device=device)
    mx_q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    mx_sf_shape = mxfp8.dense_rows_storage_shapes(m, inter)[2]
    mx_sf = torch.empty(mx_sf_shape, dtype=torch.uint8, device=device)
    p_mxfp8 = mxfp8.plan_fused_act(
        mxfp8.FusedActCaps(
            device=device,
            max_m=m,
            intermediate_size=inter,
            activation="relu2",
            scale_layout="swizzled_128x4",
            use_pdl=True,
        )
    )

    # 3) MoE combine + residual + RMSNorm + PreparationSession + torch.compile
    top_k = 4
    exp_out = torch.randn((m * top_k, h), dtype=torch.bfloat16, device=device)
    unperm = torch.arange(m * top_k, dtype=torch.int32, device=device).view(m, top_k)
    exp_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    shared = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    res = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    nw = torch.ones((h,), dtype=torch.bfloat16, device=device)
    moe_y = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    p_moe = combine_norm.plan(
        combine_norm.Caps(
            device=device,
            hidden_size=h,
            top_k=top_k,
            has_shared_expert=True,
            has_residual=True,
            norm_dtype="fp32",
            norm_weight_dtype=torch.bfloat16,
            use_pdl=True,
        )
    )

    # 4) mHC combine + RMSNorm + MXFP8 + PreparationSession + torch.compile
    mhc_state = torch.randn((m, 4, h), dtype=torch.bfloat16, device=device)
    pre_mix = torch.full((m, 4), 0.25, dtype=torch.float32, device=device)
    mhc_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=device)
    mhc_sf = torch.empty(
        mxfp8.dense_rows_storage_shapes(m, h)[2], dtype=torch.uint8, device=device
    )
    mhc_norm_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    p_mhc = mhc.plan_combine_norm_mxfp8(
        mhc.FusedMhcCombineNormMxfp8Caps(
            device=device,
            max_tokens=m,
            hidden_size=h,
            has_pre_mix=True,
            pre_mix_dtype=torch.float32,
            weight_dtype=torch.bfloat16,
            norm_precision="fp32",
            scale_layout="swizzled_128x4",
            emit_norm_bf16=True,
            use_pdl=True,
        )
    )

    with PreparationSession(device=device) as session:
        session.prepare(
            (
                p_nvfp4.request(
                    name="nvfp4_act",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_gu, fp4_out, fp4_sf, global_scale=gs)
                    ),
                ),
                p_mxfp8.request(
                    name="mxfp8_act",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_r2, mx_q, mx_sf)
                    ),
                ),
                p_moe.request(
                    name="moe_exit",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            exp_out,
                            unperm,
                            exp_w,
                            moe_y,
                            shared_expert=shared,
                            residual=res,
                            norm_weight=nw,
                        )
                    ),
                ),
                p_mhc.request(
                    name="mhc_exit",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            mhc_state,
                            nw,
                            mhc_fp8,
                            mhc_sf,
                            pre_mix=pre_mix,
                            norm_out=mhc_norm_bf16,
                        )
                    ),
                ),
            ),
            autotune=False,
        )

        @torch.compile(fullgraph=True)
        def _run_all(
            x_gu_,
            gs_,
            fp4_o_,
            fp4_s_,
            x_r2_,
            mx_q_,
            mx_s_,
            exp_o_,
            unperm_,
            exp_w_,
            shared_,
            res_,
            nw_,
            moe_y_,
            mhc_st_,
            pm_,
            mhc_f8_,
            mhc_s_,
            mhc_nb_,
        ):
            nvfp4.run_fused_act(
                plan=p_nvfp4,
                x=x_gu_,
                fp4_out=fp4_o_,
                scale_out=fp4_s_,
                global_scale=gs_,
            )
            mxfp8.run_fused_act(plan=p_mxfp8, x=x_r2_, q_out=mx_q_, scale_out=mx_s_)
            combine_norm.run(
                p_moe,
                exp_o_,
                unperm_,
                exp_w_,
                moe_y_,
                shared_expert=shared_,
                residual=res_,
                norm_weight=nw_,
            )
            mhc.run_combine_norm_mxfp8(
                plan=p_mhc,
                state=mhc_st_,
                norm_weight=nw_,
                fp8_out=mhc_f8_,
                scale_out=mhc_s_,
                pre_mix=pm_,
                norm_out=mhc_nb_,
            )
            return moe_y_, mhc_nb_

        with kernel_resolution_guard():
            y_moe, y_mhc = _run_all(
                x_gu,
                gs,
                fp4_out,
                fp4_sf,
                x_r2,
                mx_q,
                mx_sf,
                exp_out,
                unperm,
                exp_w,
                shared,
                res,
                nw,
                moe_y,
                mhc_state,
                pre_mix,
                mhc_fp8,
                mhc_sf,
                mhc_norm_bf16,
            )
            torch.cuda.synchronize()

    # Check MoE combine+residual+norm parity against FP32 reference.
    ref_comb = (
        (exp_out.view(m, top_k, h).float() * exp_w.unsqueeze(-1)).sum(dim=1)
        + shared.float()
        + res.float()
    )
    ref_moe = (
        ref_comb
        * torch.rsqrt(ref_comb.square().mean(dim=-1, keepdim=True) + 1e-6)
        * nw.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(y_moe.float(), ref_moe.float(), atol=2e-2, rtol=2e-2)

    # Check mHC combine+norm parity against FP32 reference.
    mhc_comb = (
        (mhc_state.float() * pre_mix.unsqueeze(-1))
        .sum(dim=1)
        .to(torch.bfloat16)
        .float()
    )
    ref_mhc = (
        mhc_comb
        * torch.rsqrt(mhc_comb.square().mean(dim=-1, keepdim=True) + 1e-6)
        * nw.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(y_mhc.float(), ref_mhc.float(), atol=2e-2, rtol=2e-2)


def test_prepared_fused_act_nvfp4_into_nvfp4_mm_bases_gpu() -> None:
    _requires_sm12x()
    from b12x import gemm
    from b12x.gemm import blockscaled
    from b12x.quantization import nvfp4

    device = torch.device("cuda", 0)
    torch.manual_seed(7)
    m, inter, out_features = 64, 256, 256
    x_gu = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device) * 0.5
    w_bf16 = (
        torch.randn((out_features, inter), dtype=torch.bfloat16, device=device) * 0.2
    )
    w_gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    p_wquant = nvfp4.plan(out_features, inter)
    w_qout = nvfp4.allocate_outputs(p_wquant, device=device)
    with PreparationSession(device=device) as qsess:
        qsess.prepare(
            (
                p_wquant.request(
                    name="w_quant",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(w_bf16, w_gs, w_qout)
                    ),
                ),
            ),
            autotune=False,
        )
        nvfp4.run(plan=p_wquant, x=w_bf16, global_scale=w_gs, outputs=w_qout)
        torch.cuda.synchronize()
    w_nvfp4 = blockscaled.pack_weight(
        w_qout.packed_a_storage.view(out_features, inter // 2),
        w_qout.scale_storage.view(torch.uint8),
        recipe="nvfp4",
        global_scale=w_gs,
        global_scale_kind="reciprocal",
    )
    a_gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    w_scale = (1.0 / w_gs) if w_nvfp4.global_scale_kind == "reciprocal" else w_gs
    alpha = (w_scale / a_gs).contiguous()

    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_shape = nvfp4.fused_act_nvfp4_scale_shape(
        m, inter, scale_layout="swizzled_128x4"
    )
    fp4_sf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    y_out = torch.empty((m, out_features), dtype=torch.bfloat16, device=device)

    p_act = nvfp4.plan_fused_act(
        nvfp4.FusedActCaps(
            device=device,
            max_m=m,
            intermediate_size=inter,
            activation="silu_and_mul",
            w13_layout="w31",
            scale_layout="swizzled_128x4",
            use_pdl=True,
        )
    )
    w_values, w_scales, _, _ = blockscaled.weight_parts(w_nvfp4)
    w_scale_bytes = blockscaled.scale_storage(w_scales, out_features, inter, 16)
    from b12x._lib.intrinsics.reference import as_grouped_scale_view

    raw_a = (
        fp4_out.view(m, inter // 2, 1),
        as_grouped_scale_view(fp4_sf.reshape(1, -1), m, inter),
    )
    raw_b = (w_values.view(out_features, inter // 2, 1), w_scales)
    raw_out = y_out.view(m, out_features, 1)
    q_gemm = blockscaled.query_from_call(
        raw_a,
        raw_b,
        out=raw_out,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        sf_vec_size=16,
    )
    from dataclasses import replace

    q_gemm = replace(q_gemm, workspace_form="provided", workspace_nbytes=None)
    p_gemm = blockscaled.plan(q_gemm)
    workspace = torch.empty(1 << 20, dtype=torch.uint8, device=device)

    with PreparationSession(device=device) as session:
        session.prepare(
            (
                p_act.request(
                    name="fused_act_nvfp4",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_gu, fp4_out, fp4_sf, global_scale=a_gs)
                    ),
                ),
                p_gemm.request(
                    name="nvfp4_mm",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            raw_a[0],
                            raw_a[1],
                            raw_b[0],
                            raw_b[1],
                            alpha,
                            raw_out,
                            workspace.view(torch.float32),
                            torch.bfloat16,
                            None,
                        )
                    ),
                ),
            ),
            autotune=False,
        )

        @torch.compile(fullgraph=True)
        def _run_fused(x_, a_gs_, w_v_, w_s_, alpha_, ws_):
            q_a = torch.empty((m, inter // 2), dtype=torch.uint8, device=x_.device)
            sf_a = torch.empty(sf_shape, dtype=torch.uint8, device=x_.device)
            out = torch.empty((m, out_features), dtype=torch.bfloat16, device=x_.device)
            nvfp4.run_fused_act(
                plan=p_act, x=x_, fp4_out=q_a, scale_out=sf_a, global_scale=a_gs_
            )
            return gemm.nvfp4_mm_bases(
                q_a, sf_a, w_v_, w_s_, alpha_, out, ws_, plan=p_gemm
            )

        with kernel_resolution_guard():
            actual = _run_fused(x_gu, a_gs, w_values, w_scale_bytes, alpha, workspace)
            torch.cuda.synchronize()

    gate, up = x_gu.chunk(2, dim=-1)
    ref_inter = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
    ref = (ref_inter.float() @ w_bf16.float().t()).to(torch.bfloat16)
    cos = float(
        torch.nn.functional.cosine_similarity(
            actual.float().reshape(1, -1), ref.float().reshape(1, -1)
        ).item()
    )
    assert cos > 0.99, f"Expected NVFP4 fused act+GEMM cosine > 0.99, got {cos:.5f}"
