# SPDX-License-Identifier: Apache-2.0
"""Unit and SM120/SM121 CUDA tests for Pure-CuTeDSL BVT v3.3 PAIR8K MoE runtime."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_SB_BYTES, P8K_RATE_SB_BYTES
from b12x.moe._shared.p8.bvt33.lut import (
    CODEC_CONTRACT_PAIR_E4M3_V1,
    PAIR8K_RESERVED_RATE_IDS,
    build_canonical_pair8k_u16,
    codebook_lut_sha256,
    validate_codebook_lut_u16,
)
from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    _bvt33_scratch_layout,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)

BVT33_RATES = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt33_runtime(
    *,
    experts: int = 10,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    use_pdl: bool = False,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    sign_xor_mode: str = "pair_msb",
    lut_tensor: torch.Tensor | None = None,
    rates_list: list[int] | None = None,
    regime1_max_m: int = 1024,
    deterministic_prefill: bool = False,
    dec_w1_pre_expand_x: bool = False,
    gated: bool = True,
    tile_layout: str = "n16k128",
) -> tuple[Bvt33Pair8kNativeTPMoE, dict[str, str]]:
    """Build a compact mixed-rate BVT v3.3 PAIR8K / HYB-N32K64 runtime covering all 6 rates."""
    torch.manual_seed(4321)
    w1_rows = 2 * inter if gated else inter
    is_n32k64 = tile_layout == "hyb_n32k64"
    n_k_w1 = hidden // (64 if is_n32k64 else 128)
    n_n_w1 = w1_rows // (32 if is_n32k64 else 16)
    n_k_w2 = inter // (64 if is_n32k64 else 128)
    n_n_w2 = hidden // (32 if is_n32k64 else 16)
    sb_table = N32K64_RATE_SB_BYTES if is_n32k64 else P8K_RATE_SB_BYTES

    rates = (
        list(rates_list)
        if rates_list is not None
        else [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    )
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = sb_table[r]
        nb1 = n_n_w1 * n_k_w1 * sb
        nb2 = n_n_w2 * n_k_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, w1_rows), dtype=torch.float16) * 0.05,
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
    }
    if lut_tensor is not None:
        tensors["codebook_lut_u16"] = lut_tensor
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "gated": "1" if gated else "0",
        "sign_xor_mode": sign_xor_mode,
        "tile_layout": tile_layout,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        sign_xor_mode=sign_xor_mode,
        tile_layout=tile_layout,
        use_pdl=use_pdl,
        dec_w1_pre_expand_x=dec_w1_pre_expand_x,
        regime1_max_m=regime1_max_m,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_bvt33_pure_cutedsl_and_canonical_lut():
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt33"
    )
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o")
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt
            assert "load_inline" not in txt

    lut = build_canonical_pair8k_u16()
    assert lut.shape == (4096,)
    assert lut.nbytes == 8192


def test_bvt33_contracts_bounds_alphabet_and_scratch_guards(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    cpu = torch.device("cpu")

    def _min_tensors(experts: int = 8, hidden: int = 512, inter: int = 256):
        return {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w1_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w2_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
        }

    # Static SMEM / geometry / swiglu_limit validation.
    for kwargs, match in (
        (
            {"experts": 513, "hidden": 512, "inter": 256, "swiglu_limit": 10.0},
            "experts <= 512",
        ),
        (
            {"experts": 8, "hidden": 8320, "inter": 256, "swiglu_limit": 10.0},
            "hidden <= 8192",
        ),
        (
            {"experts": 8, "hidden": 576, "inter": 256, "swiglu_limit": 10.0},
            "hidden % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 4224, "swiglu_limit": 10.0},
            "intermediate <= 4096",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 192, "swiglu_limit": 10.0},
            "intermediate % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 256, "swiglu_limit": -1.0},
            r"swiglu_limit >= 0.0",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt33Pair8kNativeTPMoE(
                _min_tensors(kwargs["experts"], kwargs["hidden"], kwargs["inter"]),
                {"num_experts": str(kwargs["experts"])},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=kwargs["hidden"],
                intermediate=kwargs["inter"],
                swiglu_limit=kwargs["swiglu_limit"],
            )

    # Prepared bundle stamps e4m3 alphabet consistently and passes check_owner.
    rt = Bvt33Pair8kNativeTPMoE(
        _min_tensors(8, 512, 256),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        regime1_max_m=256,
    )
    bundle = prepare_trellismx_bvt32_experts(
        rt, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
    )
    att = trellismx_p8_attachment(bundle)
    assert att is not None and att.runtime is rt
    assert att.contract.alphabet == "e4m3"
    assert bundle._impl.representation.value.trellis_alphabet == "e4m3"

    # _bvt33_scratch_layout respects custom regime1_max_m and rejects OOB scratch_views / force_regime=1.
    offs_small, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=256)
    offs_large, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=512)
    assert offs_small["route_output"][1] == 256 * 4 * 512 * 2
    assert offs_large["route_output"][1] == 512 * 4 * 512 * 2

    dummy_scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, 512), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="regime1_max_m"):
        rt.scratch_views(512, dummy_scratch)

    with pytest.raises(ValueError, match="regime1_max_m"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            torch.ones((512, 4), dtype=torch.float32),
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=1,
        )

    with pytest.raises(ValueError, match="does not support per_route_out"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            None,
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=True,
            force_regime=2,
        )

    # compile_bvt33_programs forwards ordinal and gates need_prefill on spec.regime1_max_m.
    seen: list[tuple[bool, int]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen.append((bool(kwargs["need_prefill"]), int(kwargs["ordinal"]))),
            object(),
        )[1],
    )
    spec = Bvt33ProgramSpec(
        experts=10, hidden=512, intermediate=256, topk=4, regime1_max_m=1024
    )
    compile_bvt33_programs(spec, 512, ordinal=2)
    compile_bvt33_programs(spec, 1024, ordinal=2)
    compile_bvt33_programs(spec, 1025, ordinal=3)
    assert seen == [(False, 2), (False, 2), (True, 3)]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt33_all_regimes_parity_and_scatter_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=use_pdl, regime1_max_m=256
    )
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.contract.alphabet == "e4m3"

    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )

    # Regime 0 (M=4) vs Regime 1 parity + invalid -1 routes + skip_zero_scatter.
    torch.manual_seed(120 + int(use_pdl))
    x4 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids4 = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    ids4[-1, -1] = -1
    w4 = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    w4[-1, -1] = 0.0

    out_r0 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r1 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r0,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=0,
    )
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_r0).all() and torch.isfinite(out_r1).all()
    cos01 = torch.nn.functional.cosine_similarity(
        out_r0.float().flatten(), out_r1.float().flatten(), dim=0
    ).item()
    assert cos01 > 0.998, f"BVT33 R0 vs R1 mismatch: {cos01}"

    # Regime 1 vs Regime 2 fused FP32 scatter parity at M=256 + skip_zero_scatter on Regime 2 (M=384).
    x256 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids256 = torch.randint(0, 10, (256, 4), dtype=torch.int32, device=dev)
    ids256[-1, -1] = -1
    w256 = torch.softmax(torch.randn((256, 4), dtype=torch.float32, device=dev), dim=-1)
    w256[-1, -1] = 0.0
    out_m256_r1 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    out_m256_r2 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r2,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=2,
    )
    torch.cuda.synchronize()
    cos12 = torch.nn.functional.cosine_similarity(
        out_m256_r1.float().flatten(), out_m256_r2.float().flatten(), dim=0
    ).item()
    assert cos12 > 0.999, f"BVT33 R1 vs R2 mismatch: {cos12}"

    # Regime 2 skip_zero_scatter=True at M=384 (> regime1_max_m=256)
    x384 = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids384 = torch.randint(0, 10, (384, 4), dtype=torch.int32, device=dev)
    w384 = torch.softmax(torch.randn((384, 4), dtype=torch.float32, device=dev), dim=-1)
    out_r2 = torch.empty((384, 512), dtype=torch.bfloat16, device=dev)
    rt(x384, w384, ids384, out_r2, scratch=scratch)
    base = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_r2_acc = base.clone()
    rt(x384, w384, ids384, out_r2_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out_r2.float()).to(torch.bfloat16)
    assert (out_r2_acc.float() - expected.float()).abs().max().item() <= 5e-2


def test_bvt33_lut_validation_reserved_rates_cache_key_and_host_guards():
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode

    cpu = torch.device("cpu")
    base_lut = build_canonical_pair8k_u16().copy()
    arr_base, n_luts_base, n_ent_base = validate_codebook_lut_u16(base_lut)
    assert arr_base.shape == (1, 4096) and n_luts_base == 1 and n_ent_base == 4096

    # Reject bad shape/dtype and OCP FP8 E4M3 NaN/Inf bytes (0x7F / 0xFF).
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((1000,), dtype=np.uint16))
    bad_lo = base_lut.copy()
    bad_lo[0] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_lo)
    bad_hi = base_lut.copy()
    bad_hi[3] = np.uint16(0xFF00)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_hi)

    def _base_tensors(rate: int = 1, lut_np=None):
        t = {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w1_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w1_row_scales": torch.ones((8, 512), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w2_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w2_row_scales": torch.ones((8, 512), dtype=torch.float16),
        }
        if lut_np is not None:
            t["pair8k_lut_u16"] = torch.from_numpy(lut_np.copy())
        return t

    # Fail closed on every reserved and unknown rate_id.
    for bad_rate in (*sorted(PAIR8K_RESERVED_RATE_IDS), 99):
        with pytest.raises(ValueError, match="unsupported PAIR8K rate_id"):
            Bvt33Pair8kNativeTPMoE(
                _base_tensors(rate=bad_rate),
                {"num_experts": "8"},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=512,
                intermediate=256,
            )

    # Distinct LUT or metadata produces distinct TrellisMxP8Contract computation digest.
    alt_lut = base_lut.copy()
    alt_lut[0] = np.uint16(0x0000)
    assert codebook_lut_sha256(alt_lut) != codebook_lut_sha256(base_lut)
    rt_a = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, base_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    rt_b = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, alt_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    att_a = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_a, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    att_b = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_b, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    assert att_a is not None and att_b is not None
    assert att_a.contract.computation() != att_b.contract.computation()
    assert att_a.contract.swiglu_limit == 0.0
    assert att_a.contract.w2_output_h512_fused is False

    # Host guards: M == 0 early return, invalid reserve_sms, FakeTensorMode M == 0.
    dummy_scratch = torch.empty((1024,), dtype=torch.uint8)
    out0 = rt_a(
        torch.empty((0, 512), dtype=torch.bfloat16),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.int32),
        scratch=dummy_scratch,
    )
    assert out0.shape == (0, 512)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt_a(
            torch.empty((0, 512), dtype=torch.bfloat16),
            torch.empty((0, 4), dtype=torch.float32),
            torch.empty((0, 4), dtype=torch.int32),
            scratch=dummy_scratch,
            reserve_sms=-1,
        )
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((0, 512), dtype=torch.bfloat16)
        fw = torch.empty((0, 4), dtype=torch.float32)
        fi = torch.empty((0, 4), dtype=torch.int32)
        fout = rt_a(fx, fw, fi, scratch=dummy_scratch)
        assert fout.shape == (0, 512)
        # M > 0 guard path must not dereference FakeTensor data_ptr() on x/out/scratch/routing.
        fx_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fw_nz = torch.empty((4, 4), dtype=torch.float32)
        fi_nz = torch.empty((4, 4), dtype=torch.int32)
        fout_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fscratch_nz = torch.empty((4096,), dtype=torch.uint8)
        rt_a._validate_real_storage_guards(fx_nz, fi_nz, fw_nz, fout_nz, fscratch_nz)

    # Real-storage scratch overlap guards cover x, topk_ids, topk_weights, and output.
    arena = torch.zeros((4096,), dtype=torch.uint8)
    x_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    ids_ok = torch.zeros((2, 4), dtype=torch.int32)
    wts_ok = torch.zeros((2, 4), dtype=torch.float32)
    out_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    x_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="input x.*alias scratch"):
        rt_a._validate_real_storage_guards(x_alias, ids_ok, wts_ok, out_ok, arena)
    ids_alias = arena[: 2 * 4 * 4].view(torch.int32).view(2, 4)
    with pytest.raises(ValueError, match="topk_ids.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_alias, wts_ok, out_ok, arena)
    wts_alias = arena[: 2 * 4 * 4].view(torch.float32).view(2, 4)
    with pytest.raises(ValueError, match="topk_weights.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_alias, out_ok, arena)
    out_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="output.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_ok, out_alias, arena)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_sm_portability_40sms_reserve_sms_and_glm54_unclamped_cuda(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    from b12x._lib.utils.device import get_active_sm_count, limit_active_sm_count

    dev = torch.device("cuda:0")
    # 1. SM-portability (full SMs vs limit_active_sm_count(40)) + reserve_sms=16 with ONE compiled bundle.
    rt, _meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=True, regime1_max_m=256
    )
    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    compile_calls = 0
    orig_compile = bvt33_rt.b12x_compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(bvt33_rt, "b12x_compile", _counting_compile)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(777)
    for m_tok, force_reg in ((4, 0), (64, 1), (320, 2)):
        x = torch.randn((m_tok, 512), dtype=torch.bfloat16, device=dev) * 0.25
        ids = torch.randint(0, 10, (m_tok, 4), dtype=torch.int32, device=dev)
        wts = torch.softmax(
            torch.randn((m_tok, 4), dtype=torch.float32, device=dev), dim=-1
        )
        out_full = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_resv = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_sm40 = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, out_full, scratch=scratch, force_regime=force_reg)
        rt(
            x,
            wts,
            ids,
            out_resv,
            scratch=scratch,
            reserve_sms=16,
            force_regime=force_reg,
        )
        with limit_active_sm_count(40, device=dev):
            rt(x, wts, ids, out_sm40, scratch=scratch, force_regime=force_reg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_resv).all() and torch.isfinite(out_sm40).all()
        cos_resv = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_resv.float().flatten(), dim=0
        ).item()
        cos_sm40 = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_sm40.float().flatten(), dim=0
        ).item()
        assert cos_resv > 0.9999, f"reserve_sms=16 mismatch reg={force_reg}: {cos_resv}"
        assert cos_sm40 > 0.9999, f"sm=40 mismatch reg={force_reg}: {cos_sm40}"
    # Zero recompilations across reserve_sms and limit_active_sm_count(40).
    assert compile_calls == 0
    assert compile_bvt33_programs(rt.program_spec, max_m, 0) is progs
    # reserve_sms >= active_sms raises ValueError (matches effective_cooperative_sms).
    active_sms = get_active_sm_count(dev)
    x_sm = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids_sm = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    wts_sm = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt(x_sm, wts_sm, ids_sm, scratch=scratch, reserve_sms=active_sms)
    # Stage-2 persistent decode entry forwards reserve_sms cleanly.
    route_buf, is_fp16 = rt.run_routed_fc1_fc2(
        wts_sm, ids_sm, scratch=scratch, reserve_sms=16, prepacked_input=True
    )
    torch.cuda.synchronize()
    assert is_fp16 is True and route_buf.shape == (4, 4, 512)

    # 2. GLM-5.4 shape (H=6144, I=640, swiglu_limit=0.0 unclamped) across Regimes 0/1/2.
    rt_glm, meta_glm = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=6144,
        inter=640,
        topk=4,
        device=dev,
        use_pdl=True,
        swiglu_limit=0.0,
        regime1_max_m=128,
    )
    bundle_glm = prepare_trellismx_bvt32_experts(rt_glm, meta_glm, top_k=4)
    assert bundle_glm.plan.activation.swiglu_limit == 0.0
    progs_glm = compile_bvt33_programs(rt_glm.program_spec, 192, 0)
    rt_glm.install_compiled_programs(progs_glm, 192, None)
    scratch_glm = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_glm.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    x_glm = torch.randn((16, 6144), dtype=torch.bfloat16, device=dev) * 1.5
    ids_glm = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    wts_glm = torch.softmax(
        torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1
    )
    g0 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g1 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g2 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    rt_glm(x_glm, wts_glm, ids_glm, g0, scratch=scratch_glm, force_regime=0)
    rt_glm(x_glm, wts_glm, ids_glm, g1, scratch=scratch_glm, force_regime=1)
    rt_glm(x_glm, wts_glm, ids_glm, g2, scratch=scratch_glm, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(g0).all()
        and torch.isfinite(g1).all()
        and torch.isfinite(g2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g0.float().flatten(), g1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g1.float().flatten(), g2.float().flatten(), dim=0
        ).item()
        > 0.998
    )


def test_bvt33_general_codebook_contracts_cpu():
    """Verify bvt_pair_e4m3_v1 CPU contracts: R150, variable & per-rate LUTs, activation, cache keys."""
    import numpy as np

    # 1. Variable power-of-2 lut_entries (16..16384) and per-rate 2D [num_luts, lut_entries] validation.
    base_lut = build_canonical_pair8k_u16()
    arr2d, n_luts, n_ent = validate_codebook_lut_u16(
        base_lut, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert arr2d.shape == (1, 4096) and n_luts == 1 and n_ent == 4096

    lut_256 = np.ascontiguousarray(base_lut[:256])
    a256, nl, ne = validate_codebook_lut_u16(lut_256, active_rate_ids=(0, 1, 7))
    assert a256.shape == (1, 256) and nl == 1 and ne == 256

    lut_16k = np.ascontiguousarray(np.tile(base_lut, 4))
    a16k, nl, ne = validate_codebook_lut_u16(lut_16k, active_rate_ids=(0, 7))
    assert a16k.shape == (1, 16384) and nl == 1 and ne == 16384

    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 17)
    apr, nl, ne = validate_codebook_lut_u16(
        per_rate, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert apr.shape == (8, 4096) and nl == 8 and ne == 4096

    # Fail-closed checks: non-power-of-2, out-of-range, short num_luts, NaN byte on active row
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((300,), dtype=np.uint16))
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((32768,), dtype=np.uint16))
    with pytest.raises(ValueError, match="num_luts"):
        validate_codebook_lut_u16(per_rate[:6], active_rate_ids=(0, 7))
    bad_row = per_rate.copy()
    bad_row[7, 42] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_row, active_rate_ids=(0, 7))

    # 2. Cache-key identity distinguishes lut_entries, num_luts, sign_xor_mode, activation, clamp_scale, lut_sha256.
    cpu = torch.device("cpu")
    rt1, meta1 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="silu",
        swiglu_limit=10.0,
        lut_tensor=torch.from_numpy(lut_256.copy()),
        sign_xor_mode="none",
    )
    rt2, meta2 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="gated_relu2",
        swiglu_limit=16.0,
        lut_tensor=torch.from_numpy(per_rate.copy()),
        sign_xor_mode="pair_msb",
    )
    b1 = prepare_trellismx_bvt32_experts(rt1, meta1, top_k=2)
    b2 = prepare_trellismx_bvt32_experts(rt2, meta2, top_k=2)
    c1 = trellismx_p8_attachment(b1).contract.computation()
    c2 = trellismx_p8_attachment(b2).contract.computation()
    assert c1["codec_contract"] == CODEC_CONTRACT_PAIR_E4M3_V1
    assert (
        c1["lut_entries"] == 256
        and c1["num_luts"] == 1
        and c1["sign_xor_mode"] == "none"
    )
    assert (
        c2["lut_entries"] == 4096
        and c2["num_luts"] == 8
        and c2["sign_xor_mode"] == "pair_msb"
    )
    assert c2["activation"] == "gated_relu2" and c2["swiglu_limit"] == 16.0
    assert c1["lut_sha256"] != c2["lut_sha256"]

    # Shared b12x activation contract: gated_relu2 is gated (2*I), relu2 stays ungated (1*I) & rejected by Bvt33.
    from b12x.moe._shared.kernels.activations import (
        GATED_RELU2,
        is_gated_moe_activation,
        moe_activation_w1_rows,
    )

    assert is_gated_moe_activation(GATED_RELU2) is True
    assert moe_activation_w1_rows(GATED_RELU2, 128) == 256
    assert is_gated_moe_activation("relu2") is False
    with pytest.raises(ValueError, match="gated_relu2"):
        _make_synthetic_bvt33_runtime(
            experts=6, hidden=512, inter=256, topk=2, device=cpu, activation="relu2"
        )

    # Distinct active rate subsets produce distinct rate_set and contract digests.
    rt_r0, meta_r0 = _make_synthetic_bvt33_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[0, 0, 1, 1]
    )
    rt_r7, meta_r7 = _make_synthetic_bvt33_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[5, 5, 7, 7]
    )
    assert rt_r0.rate_set == ("r150", "r200")
    assert rt_r7.rate_set == ("r300", "r400")
    assert (
        trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r0, meta_r0, top_k=2)
        ).contract.computation()
        != trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r7, meta_r7, top_k=2)
        ).contract.computation()
    )

    # Inactive reserved 2D LUT row (row 2) with 0x7F/0xFF is allowed when inactive; active row is rejected.
    per_rate_unused_nan = per_rate.copy()
    per_rate_unused_nan[2, 0] = np.uint16(0x007F)
    rt_unused, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=128,
        topk=2,
        device=cpu,
        lut_tensor=torch.from_numpy(per_rate_unused_nan),
        rates_list=[0, 1, 3, 5, 6, 7],
    )
    assert len(rt_unused.codebook_lut_sha256) == 64

    # Fail-closed metadata & config guards: w2_output_h512_fused, regime0_max_r > 128, activation conflict, bad metadata['lut'].
    base_t = {
        "w1_codes": rt_r0.w1_codes,
        "w1_expert_offsets": rt_r0.w1_expert_offsets,
        "w1_expert_rates": rt_r0.w1_expert_rates,
        "w1_row_scales": rt_r0.w1_row_scales,
        "w2_codes": rt_r0.w2_codes,
        "w2_expert_offsets": rt_r0.w2_expert_offsets,
        "w2_expert_rates": rt_r0.w2_expert_rates,
        "w2_row_scales": rt_r0.w2_row_scales,
    }
    with pytest.raises(ValueError, match="w2_output_h512_fused"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "w2_output_h512_fused": "1"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )
    with pytest.raises(ValueError, match="regime0_max_r"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            meta_r0,
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            regime0_max_r=129,
        )
    with pytest.raises(ValueError, match="activation conflict"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "activation": "silu"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            activation="gated_relu2",
        )
    with pytest.raises(ValueError, match=r"metadata\['lut'\]"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "lut": "[1, 2, 3]"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )

    # 3. plan_execution + _TrellisMxP8State.bind() propagate non-10.0 swiglu_limit and activation end-to-end.
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8LaunchConfig,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
    )

    for act_name, lim_val in (("silu", 0.0), ("gated_relu2", 16.0)):
        rt_p, meta_p = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=512,
            inter=256,
            topk=2,
            device=cpu,
            activation=act_name,
            swiglu_limit=lim_val,
        )
        bundle_p = prepare_trellismx_bvt32_experts(rt_p, meta_p, top_k=2)
        plan_p = fused_moe.plan_execution(
            experts=bundle_p,
            capacity=fused_moe.ExecutionCapacity(max_tokens=4, top_k=2),
        )
        assert plan_p.query.activation == act_name
        assert plan_p.query.swiglu_limit == lim_val
        specs_p = _scratch_specs(cpu, rt_p.program_spec, 4, None)
        state_p = _TrellisMxP8State(
            experts=bundle_p,
            max_tokens=4,
            config=P8LaunchConfig.serving(),
            scratch=_P8Scratch(specs_p),
        )
        arena_p = torch.zeros(specs_p[0].nbytes, dtype=torch.uint8)
        binding_p = state_p.bind(
            a=torch.zeros((4, 512), dtype=torch.bfloat16),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
            scratch=(arena_p,),
        )
        assert binding_p.swiglu_limit == lim_val


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_coalition_spec_r150_per_rate_lut_variable_size_gated_relu2_cuda():
    """SM120/SM121 cross-regime verification for R150, per-rate LUTs, lut_entries in {256, 16384}, sign_xor=none, gated_relu2+cap16, hidden%512!=0, and 0x7F scratch poisoning."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Case A: Per-rate [8, 4096] LUT + ALL 6 rates {0=R150, 1, 3, 5, 6, 7} + relu2 + clamp_scale=16.0 + 0x7F scratch poisoning.
    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 31)
    rt_pr, _ = _make_synthetic_bvt33_runtime(
        experts=12,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="gated_relu2",
        swiglu_limit=16.0,
        sign_xor_mode="pair_msb",
        lut_tensor=torch.from_numpy(per_rate.copy()),
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_pr = compile_bvt33_programs(rt_pr.program_spec, 192, 0)
    rt_pr.install_compiled_programs(progs_pr, 192, None)
    scratch_pr = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_pr.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(2026)
    x = torch.randn((16, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.randint(0, 12, (16, 4), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1)
    y0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_pr(x, wts, ids, y0, scratch=scratch_pr, force_regime=0)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y1, scratch=scratch_pr, force_regime=1)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y2, scratch=scratch_pr, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(y0).all()
        and torch.isfinite(y1).all()
        and torch.isfinite(y2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y1.float().flatten(), y2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case B: Pure R150 (rate_id=0, B=12, 384 B/SB) + 256-entry LUT + sign_xor_mode="none"
    lut_256 = np.ascontiguousarray(base_lut[:256])
    rt_r150, _ = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="silu",
        swiglu_limit=0.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_256.copy()),
        rates_list=[0] * 8,
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_r150 = compile_bvt33_programs(rt_r150.program_spec, 192, 0)
    rt_r150.install_compiled_programs(progs_r150, 192, None)
    scratch_r150 = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_r150.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    ids8 = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    r0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_r150(x, wts, ids8, r0, scratch=scratch_r150, force_regime=0)
    rt_r150(x, wts, ids8, r1, scratch=scratch_r150, force_regime=1)
    rt_r150(x, wts, ids8, r2, scratch=scratch_r150, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(r0).all()
        and torch.isfinite(r1).all()
        and torch.isfinite(r2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r0.float().flatten(), r1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r1.float().flatten(), r2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case C: 16384-entry (32 KiB) LUT + sign_xor_mode="none" (exact direct 14-bit LUT lookup across R300/R350/R400)
    lut_16k = np.ascontiguousarray(
        np.concatenate([np.roll(base_lut, k * 13) for k in range(4)])
    )
    rt_16k, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=dev,
        activation="silu",
        swiglu_limit=10.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_16k.copy()),
        rates_list=[0, 1, 3, 5, 6, 7],
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_16k = compile_bvt33_programs(rt_16k.program_spec, 192, 0)
    rt_16k.install_compiled_programs(progs_16k, 192, None)
    scratch_16k = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_16k.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    ids6 = torch.randint(0, 6, (16, 2), dtype=torch.int32, device=dev)
    wts2 = torch.softmax(torch.randn((16, 2), dtype=torch.float32, device=dev), dim=-1)
    q0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_16k(x, wts2, ids6, q0, scratch=scratch_16k, force_regime=0)
    rt_16k(x, wts2, ids6, q1, scratch=scratch_16k, force_regime=1)
    rt_16k(x, wts2, ids6, q2, scratch=scratch_16k, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(q0).all()
        and torch.isfinite(q1).all()
        and torch.isfinite(q2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q0.float().flatten(), q1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q1.float().flatten(), q2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case D: hidden % 512 != 0 (hidden=640) across BOTH dec_w1_pre_expand_x=False (DecW1N8 R=8 & DecW1N16 R=24)
    # and dec_w1_pre_expand_x=True (DecW1N16 R=24), verifying 16B LUT SMEM alignment and zero tail truncation.
    for pre_expand in (False, True):
        rt_h640, _ = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=640,
            inter=256,
            topk=4,
            device=dev,
            activation="silu",
            swiglu_limit=0.0,
            dec_w1_pre_expand_x=pre_expand,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs_h640 = compile_bvt33_programs(rt_h640.program_spec, 64, 0)
        rt_h640.install_compiled_programs(progs_h640, 64, None)
        scratch_h640 = torch.empty(
            bvt33_capacity_scratch_nbytes(rt_h640.program_spec, 64),
            dtype=torch.uint8,
            device=dev,
        )
        # M=2 (R=8 <= 16 -> DecW1N8) and M=6 (R=24 > 16 -> DecW1N16)
        for m_h640 in (2, 6):
            x640 = torch.randn((m_h640, 640), dtype=torch.bfloat16, device=dev) * 0.5
            ids640 = torch.randint(0, 6, (m_h640, 4), dtype=torch.int32, device=dev)
            wts640 = torch.softmax(
                torch.randn((m_h640, 4), dtype=torch.float32, device=dev), dim=-1
            )
            h0 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
            h1 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
            rt_h640(x640, wts640, ids640, h0, scratch=scratch_h640, force_regime=0)
            rt_h640(x640, wts640, ids640, h1, scratch=scratch_h640, force_regime=1)
            torch.cuda.synchronize()
            assert torch.isfinite(h0).all() and torch.isfinite(h1).all()
            assert (
                torch.nn.functional.cosine_similarity(
                    h0.float().flatten(), h1.float().flatten(), dim=0
                ).item()
                > 0.998
            )


def _e4m3_byte_to_f32_table():
    import numpy as np

    tbl = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            tbl[b] = np.nan
        elif exp == 0:
            tbl[b] = s * (man / 8.0) * (2.0**-6)
        else:
            tbl[b] = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return tbl


def _h128_matrix_f32():
    import math
    import numpy as np

    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


def _decode_bvt33_expert_matrix_py(
    codes_u8,
    offset: int,
    rate: int,
    row_scales_f16,
    lut_2d_u16,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str,
):
    """Independent pure-Python/NumPy golden decoder for a BVT33 PAIR8K expert weight matrix."""
    import numpy as np
    from b12x.moe._shared.p8.bvt33.ops import (
        P8K_RATE_KSTEP,
        P8K_RATE_LBITS,
        P8K_RATE_SB_BYTES,
    )

    e4m3_tbl = _e4m3_byte_to_f32_table()
    sb_bytes = P8K_RATE_SB_BYTES[rate]
    k_step = P8K_RATE_KSTEP[rate]
    l_bits = P8K_RATE_LBITS[rate]
    num_luts, lut_entries = lut_2d_u16.shape
    lut_row = lut_2d_u16[0 if num_luts == 1 else rate]
    lut_bits = int(lut_entries).bit_length() - 1
    eff_bits = min(l_bits, lut_bits)
    idx_mask = (1 << eff_bits) - 1
    do_sign = sign_xor_mode == "pair_msb" and l_bits > lut_bits
    n_sign = 2 if (l_bits - lut_bits) >= 2 else 1

    def _u32(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 4], dtype=np.uint32)[0])

    def _u16(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 2], dtype=np.uint16)[0])

    def _shf_r(lo, hi, s):
        return ((lo >> s) | ((hi << (32 - s)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def _xor_sign(p, w):
        if not do_sign:
            return p
        b0 = lut_bits
        s0 = ((w >> (b0 - 7)) if b0 >= 7 else (w << (7 - b0))) & 0x80
        if n_sign == 1:
            return p ^ (s0 | (s0 << 8))
        b1 = b0 + 1
        s1 = ((w << (15 - b1)) if b1 <= 15 else (w >> (b1 - 15))) & 0x8000
        return p ^ s0 ^ s1

    n_n16 = rows // 16
    n_k128 = cols // 128
    out = np.zeros((rows, cols), dtype=np.float32)
    raw_bytes = codes_u8.detach().cpu().numpy().tobytes()
    scales = row_scales_f16.detach().cpu().numpy().astype(np.float32)

    for n16 in range(n_n16):
        for k128 in range(n_k128):
            sbp = offset + (n16 * n_k128 + k128) * sb_bytes
            for half in (0, 1):
                for lane in range(32):
                    r_in_8 = lane >> 2
                    t_in_4 = lane & 3
                    row_idx = n16 * 16 + half * 8 + r_in_8
                    # Load raw half words matching bvt33_load_raw_half_const
                    if rate == 0:
                        a0 = _u32(raw_bytes, sbp + lane * 8 + half * 4)
                        a1 = _u16(raw_bytes, sbp + 256 + lane * 4 + half * 2)
                        a2 = a3 = 0
                    elif rate == 1:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = a3 = 0
                    elif rate == 3:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u16(raw_bytes, sbp + 512 + lane * 4 + half * 2)
                        a3 = 0
                    elif rate == 5:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = 0
                    elif rate == 6:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = _u16(raw_bytes, sbp + 768 + lane * 4 + half * 2)
                    else:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8)
                        a3 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8 + 4)

                    for ks in range(4):
                        if rate == 0:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 12)
                            elif ks == 2:
                                w_lo = _shf_r(a0, a1, 24)
                            else:
                                w_lo = ((a1 >> 4) & 0xFFF) | ((a0 << 12) & 0xFFFFFFFF)
                            w_s3 = w_lo >> 9
                        elif rate == 1:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 16)
                            elif ks == 2:
                                w_lo = a1
                            else:
                                w_lo = _shf_r(a1, a0, 16)
                            w_s3 = w_lo >> 12
                        elif rate == 3:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 20)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 8)
                            else:
                                w_lo = (
                                    (a1 >> 28)
                                    | ((a2 << 4) & 0xFFFFFFFF)
                                    | ((a0 << 20) & 0xFFFFFFFF)
                                )
                            w_s3 = w_lo >> 15
                        elif rate == 5:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 24)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 16)
                            else:
                                w_lo = _shf_r(a2, a0, 8)
                            w_s3 = w_lo >> 18
                        elif rate == 6:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 21)
                            elif ks == 1:
                                w_lo, w_s3 = _shf_r(a0, a1, 28), _shf_r(a1, a2, 17)
                            elif ks == 2:
                                w_lo, w_s3 = _shf_r(a1, a2, 24), a2 >> 13
                            else:
                                w_lo = (a2 >> 20) | ((a3 << 12) & 0xFFFFFFFF)
                                w_s3 = ((a3 >> 9) & 0x7F) | ((a0 & 0x7F) << 7)
                        else:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 24)
                            elif ks == 1:
                                w_lo, w_s3 = a1, _shf_r(a1, a2, 24)
                            elif ks == 2:
                                w_lo, w_s3 = a2, _shf_r(a2, a3, 24)
                            else:
                                w_lo, w_s3 = a3, _shf_r(a3, a0, 24)

                        ws = (w_lo, w_lo >> k_step, w_lo >> (2 * k_step), w_s3)
                        pairs = [_xor_sign(int(lut_row[w & idx_mask]), w) for w in ws]
                        k32 = k128 * 4 + ks
                        xb_lo = k32 * 32 + t_in_4 * 4
                        xb_hi = xb_lo + 16
                        out[row_idx, xb_lo + 0] = e4m3_tbl[pairs[0] & 0xFF]
                        out[row_idx, xb_lo + 1] = e4m3_tbl[(pairs[0] >> 8) & 0xFF]
                        out[row_idx, xb_lo + 2] = e4m3_tbl[pairs[1] & 0xFF]
                        out[row_idx, xb_lo + 3] = e4m3_tbl[(pairs[1] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 0] = e4m3_tbl[pairs[2] & 0xFF]
                        out[row_idx, xb_hi + 1] = e4m3_tbl[(pairs[2] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 2] = e4m3_tbl[pairs[3] & 0xFF]
                        out[row_idx, xb_hi + 3] = e4m3_tbl[(pairs[3] >> 8) & 0xFF]

    return out * scales[:, None]


def _k32_perm_128(arr):
    import numpy as np

    v = arr.reshape(*arr.shape[:-1], 32, 4)
    out = np.empty_like(v)
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            out[..., lane, 0] = v[..., src_lo, 0]
            out[..., lane, 1] = v[..., src_lo, 1]
            out[..., lane, 2] = v[..., src_hi, 0]
            out[..., lane, 3] = v[..., src_hi, 1]
        else:
            out[..., lane, 0] = v[..., src_lo, 2]
            out[..., lane, 1] = v[..., src_lo, 3]
            out[..., lane, 2] = v[..., src_hi, 2]
            out[..., lane, 3] = v[..., src_hi, 3]
    return out.reshape(arr.shape)


def _golden_bvt33_forward_py(
    rt: Bvt33Pair8kNativeTPMoE, x_bf16, topk_weights, topk_ids
):
    """Independent Python/NumPy golden forward reference for Bvt33Pair8kNativeTPMoE."""
    import numpy as np

    h128 = _h128_matrix_f32()
    x = x_bf16.detach().cpu().float().numpy()
    if rt.apply_h128_in:
        x = (x.reshape(x.shape[0], -1, 128) @ h128).reshape(x.shape)
    x = _k32_perm_128(x.reshape(x.shape[0], -1, 128)).reshape(x.shape)

    lut_2d = (
        rt.pair8k_lut_u8.detach()
        .cpu()
        .numpy()
        .view(np.uint16)
        .reshape(rt.num_luts, rt.lut_entries)
    )
    w1_rates = rt.w1_expert_rates.detach().cpu().numpy()
    w2_rates = rt.w2_expert_rates.detach().cpu().numpy()
    w1_offs = rt.w1_expert_offsets.detach().cpu().numpy()
    w2_offs = rt.w2_expert_offsets.detach().cpu().numpy()

    ids = topk_ids.detach().cpu().numpy()
    wts = topk_weights.detach().cpu().float().numpy()
    active_e = sorted({int(e) for e in ids.ravel() if 0 <= int(e) < rt.experts})
    w1_mats = {
        e: _decode_bvt33_expert_matrix_py(
            rt.w1_codes,
            int(w1_offs[e]),
            int(w1_rates[e]),
            rt.w1_row_scales[e],
            lut_2d,
            rows=2 * rt.intermediate,
            cols=rt.hidden,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }
    w2_mats = {
        e: _decode_bvt33_expert_matrix_py(
            rt.w2_codes,
            int(w2_offs[e]),
            int(w2_rates[e]),
            rt.w2_row_scales[e],
            lut_2d,
            rows=rt.hidden,
            cols=rt.intermediate,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }

    M = x.shape[0]
    out = np.zeros((M, rt.hidden), dtype=np.float32)
    lim = float(rt.clamp_scale)
    for m in range(M):
        for k in range(rt.topk):
            e = int(ids[m, k])
            if e < 0 or e >= rt.experts:
                continue
            gu = w1_mats[e] @ x[m]
            g = gu[: rt.intermediate]
            u = gu[rt.intermediate :]
            if lim > 0.0:
                gc = np.minimum(g, lim)
                uc = np.clip(u, -lim, lim)
            else:
                gc = g
                uc = u
            if rt.activation == "silu":
                act = (gc / (1.0 + np.exp(-gc))) * uc
            else:
                r = np.maximum(gc, 0.0)
                act = (r * r) * uc
            if rt.apply_h128_mid:
                act = (act.reshape(-1, 128) @ h128).reshape(-1)
            act = _k32_perm_128(act.reshape(-1, 128)).reshape(-1)
            y = w2_mats[e] @ act
            out[m] += float(wts[m, k]) * y
    return torch.from_numpy(out)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_golden_python_reference_cuda():
    """Verify all 3 GPU regimes against an independent Python/NumPy golden decoder across rates, LUT sizes, sign_xor modes, and activations."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Covers 1-bit pair_msb sign-XOR across lut_entries in {1024 (R150), 2048 (R200), 4096 (R250), 8192 (R300/350/400)},
    # 2-bit pair_msb sign-XOR, sign_xor_mode="none" (lut_entries=256), per-rate 2D LUT, silu (cap0 & cap10), and gated_relu2 (cap16).
    per_rate_1k = np.zeros((8, 1024), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate_1k[rid] = np.roll(base_lut, rid * 53)[:1024]

    cases = [
        (
            "all6_lut4096_silu0",
            base_lut.copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r150_lut1024_1bit_xor",
            base_lut[:1024].copy(),
            [0, 0, 1, 3, 5, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "r200_lut2048_1bit_xor",
            base_lut[:2048].copy(),
            [1, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r300_lut8192_1bit_xor",
            np.tile(base_lut, 2).copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "per_rate_1k_gated_relu2",
            per_rate_1k,
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "gated_relu2",
            16.0,
        ),
        (
            "lut256_none_silu0",
            base_lut[:256].copy(),
            [0, 1, 3, 5, 6, 7],
            "none",
            "silu",
            0.0,
        ),
    ]

    for name, lut_np, rates, xor_mode, act_name, lim in cases:
        rt, _ = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=512,
            inter=128,
            topk=2,
            device=dev,
            activation=act_name,
            swiglu_limit=lim,
            sign_xor_mode=xor_mode,
            lut_tensor=torch.from_numpy(lut_np.copy()),
            rates_list=rates,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs = compile_bvt33_programs(rt.program_spec, 16, 0)
        rt.install_compiled_programs(progs, 16, None)
        scratch = torch.empty(
            bvt33_capacity_scratch_nbytes(rt.program_spec, 16),
            dtype=torch.uint8,
            device=dev,
        )
        torch.manual_seed(9001)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [0, 5]], dtype=torch.int32, device=dev
        )
        wts = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.8, 0.2]],
            dtype=torch.float32,
            device=dev,
        )
        ref = _golden_bvt33_forward_py(rt, x, wts, ids)
        assert torch.isfinite(ref).all(), f"{name}: non-finite golden ref"
        for reg in (0, 1, 2):
            out = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            rt(x, wts, ids, out, scratch=scratch, force_regime=reg)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"{name} reg={reg}: non-finite output"
            cos = torch.nn.functional.cosine_similarity(
                out.cpu().float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.995, f"{name} reg={reg} golden mismatch: cos={cos:.6f}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_e4m3_regime0_fp16_overflow_guard_cuda():
    """Regression test: HYB-E4M3 (|w|<=64) Regime 0 DecW1/DecW2 must never FP16-overflow to NaN/Inf.

    Verifies pre-scaling E4M3 activations by 2^-5 in b33_e4m3x8_to_h2x4_unscaled, power-of-two
    per-route normalization of s_x_h2 in Bvt33DecW2FusedH128Kernel, and BVT4-008 dual-FP32 dot +
    saturated FP16 stores remain finite and closely match Regime 1 across extreme outliers.
    """
    from b12x.moe._shared.p8.bvt33.lut import build_canonical_hyb8k_d2_u16
    from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_SB_BYTES

    dev = torch.device("cuda:0")
    lut_hyb = torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    hidden, inter, experts, topk = 512, 256, 8, 4
    w1_rows = 2 * inter
    n_k64_w1, n_n32_w1 = hidden // 64, w1_rows // 32
    n_k64_w2, n_n32_w2 = inter // 64, hidden // 32
    rates = [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    torch.manual_seed(44800)
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1, nb2 = n_n32_w1 * n_k64_w1 * sb, n_n32_w2 * n_k64_w2 * sb
        w1_offs.append(c1); w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1; c2 += nb2
    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.full((experts, w1_rows), 0.01, dtype=torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.full((experts, hidden), 0.01, dtype=torch.float16),
        "codebook_lut_u16": lut_hyb,
    }
    meta = {
        "codebook": "bvt33-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "[0,1,3,5,6,7]",
        "rate_k_step": "[3,4,5,6,7,8]",
        "rate_s_bits": "[11,11,11,10,9,8]",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=True,
        activation="silu",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    progs = compile_bvt33_programs(rt.program_spec, 16, 0)
    rt.install_compiled_programs(progs, 16, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, 16),
        dtype=torch.uint8,
        device=dev,
    )
    # 1) Single-channel outlier per 128-block -> all 32 lanes quantize to E4M3=+-448
    amp = 1.74 * (128.0**0.5)
    for m_tok in (1, 2, 5, 6):
        x = torch.zeros((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        x[:, 0::128] = amp
        ids = torch.randint(0, experts, (m_tok, topk), dtype=torch.int32, device=dev)
        wts = torch.full((m_tok, topk), 1.0 / topk, dtype=torch.float32, device=dev)
        y0 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        y1 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, y0, scratch=scratch, force_regime=0)
        rt(x, wts, ids, y1, scratch=scratch, force_regime=1)
        torch.cuda.synchronize()
        assert torch.isfinite(y0).all(), f"Regime 0 non-finite on E4M3=448 outlier at M={m_tok}"
        assert torch.isfinite(y1).all(), f"Regime 1 non-finite on E4M3=448 outlier at M={m_tok}"
        cos = torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        assert cos > 0.99, f"Regime 0 vs 1 drift on E4M3=448 outlier at M={m_tok}: cos={cos:.6f}"
    # 2) Large uncapped SwiGLU activation stressing DecW2 s_x_h2 power-of-two normalization
    x_big = torch.randn((2, hidden), dtype=torch.bfloat16, device=dev) * 25.0
    ids2 = torch.randint(0, experts, (2, topk), dtype=torch.int32, device=dev)
    wts2 = torch.full((2, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    y0_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    y1_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    rt(x_big, wts2, ids2, y0_b, scratch=scratch, force_regime=0)
    rt(x_big, wts2, ids2, y1_b, scratch=scratch, force_regime=1)
    torch.cuda.synchronize()
    assert torch.isfinite(y0_b).all() and torch.isfinite(y1_b).all()
    assert (
        torch.nn.functional.cosine_similarity(
            y0_b.float().flatten(), y1_b.float().flatten(), dim=0
        ).item()
        > 0.99
    )


def test_bvt33_ungated_m96_m192_and_hyb_ptxas_contracts_cpu(monkeypatch):
    """Verify M96/M192 SMEM/tile contracts, hyb_n32k64 -O2 ptxas flags, and Regime 2 dispatch on CPU."""
    import inspect
    from types import SimpleNamespace

    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod
    from b12x.moe._shared.p8.bvt32.kernels_decode import Bvt32RouteGroupKernel
    from b12x.moe._shared.p8.bvt33.kernels_prefill import (
        WS_FC1_UNGATED_M96_BASE_SMEM_U32,
        WS_FC1_UNGATED_M192_BASE_SMEM_U32,
        WS_FC2_M96_BASE_SMEM_U32,
        WS_FC2_M192_BASE_SMEM_U32,
        Bvt33WsFc1UngatedKernel,
        Bvt33WsFc2UngatedKernel,
    )
    from b12x.moe._shared.p8.bvt33.ops import b33_st_na_evict_u32

    assert bvt33_rt_mod.BVT33_COMPILE_VERSION >= 36
    sm12x_max_smem = 99 * 1024
    lut_u32 = 4096 // 2
    assert ((WS_FC1_UNGATED_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024) * 2 <= sm12x_max_smem
    assert ((WS_FC2_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024) * 2 <= sm12x_max_smem
    assert (WS_FC1_UNGATED_M192_BASE_SMEM_U32 + lut_u32) * 4 + 1024 <= sm12x_max_smem
    assert (WS_FC2_M192_BASE_SMEM_U32 + lut_u32) * 4 + 1024 <= sm12x_max_smem
    for tm in (96, 192):
        k1 = Bvt33WsFc1UngatedKernel(tile_m=tm, tile_layout="hyb_n32k64")
        k2 = Bvt33WsFc2UngatedKernel(tile_m=tm, tile_layout="hyb_n32k64")
        assert k1.max_rregcount == 128 and k1.tile_m == tm
        assert k2.max_rregcount == 128 and k2.tile_m == tm
    with pytest.raises(ValueError, match="tile_m"):
        Bvt33WsFc1UngatedKernel(tile_m=128)
    with pytest.raises(ValueError, match="tile_m"):
        Bvt33WsFc2UngatedKernel(tile_m=256)
    assert "st.global.L1::no_allocate.L2::cache_hint.b32" in inspect.getsource(
        b33_st_na_evict_u32
    )

    rg96 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=96)
    rg192 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=192)
    rg128 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m_shift=7)
    rg64 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=64)
    assert rg96.tile_m == 96 and not rg96.tile_m_is_pow2
    assert rg192.tile_m == 192 and not rg192.tile_m_is_pow2
    assert rg128.tile_m == 128 and rg128.tile_m_is_pow2 and rg128.tile_m_shift == 7
    assert rg64.tile_m == 64 and rg64.tile_m_is_pow2 and rg64.tile_m_shift == 6
    with pytest.raises(ValueError, match="tile_m"):
        Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=-1)

    class _NullCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NullCtx())
    monkeypatch.setattr(bvt33_rt_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(bvt33_rt_mod, "attach_programs", lambda b, *p: b)

    compiled_opts: dict[str, str] = {}
    compiled_kerns: dict[str, object] = {}

    def _fake_compile(kern, *args, options="", compile_spec=None, **kwargs):
        compiled_opts[compile_spec.kernel_id] = options
        compiled_kerns[compile_spec.kernel_id] = kern
        return SimpleNamespace(name=compile_spec.kernel_id, options=options)

    monkeypatch.setattr(bvt33_rt_mod, "b12x_compile", _fake_compile)
    raw_bundle_fn = bvt33_rt_mod._compile_bvt33_bundle.__wrapped__

    # Ungated hyb_n32k64 hash_msb_d2: m16_w1_4w gets -O2; M96/M192 avoid -O2 (ptxas 13.2 rate=7 bug)
    # and forward use_noalloc cleanly.
    bundle_u = raw_bundle_fn(
        16, 1536, 3584, 4, True, True, False, "clamped_relu2", 16.0,
        4096, False, "hash_msb_d2", "hyb_n32k64",
        bvt33_rt_mod.N32K64_DEFAULT_SBITS_PACKED, True, False, False, 80, True, 0,
    )
    assert bundle_u.has_prefill and bundle_u.ws_fc1 is None
    assert bundle_u.ws_fc1_m96 is not None and bundle_u.ws_fc2_m96 is not None
    assert bundle_u.ws_fc1_m192 is not None and bundle_u.ws_fc2_m192 is not None
    assert "-O2" in compiled_opts["bvt33_p8k.m16_w1_4w"]
    for kname in (
        "bvt33_p8k.ws_fc1_ungated_m96",
        "bvt33_p8k.ws_fc2_m96",
        "bvt33_p8k.ws_fc1_ungated_m192",
        "bvt33_p8k.ws_fc2_m192",
    ):
        assert "-O2" not in compiled_opts[kname], f"{kname} must not pass -O2: {compiled_opts[kname]}"
        assert compiled_kerns[kname].use_noalloc is False

    # Ungated hyb_n32k64 pair_msb_swap and inter % 128 != 0 (I=576): m16_w1_4w gets -O2,
    # M96/M192 FC1 get --register-usage-level=2 (never -O2) and forward use_noalloc=True.
    for xor_m, inter_m in (("pair_msb_swap", 3584), ("hash_msb_d2", 576)):
        compiled_opts.clear()
        compiled_kerns.clear()
        bundle_reg2 = raw_bundle_fn(
            16, 1536, inter_m, 4, True, True, False, "clamped_relu2", 16.0,
            4096, False, xor_m, "hyb_n32k64",
            bvt33_rt_mod.N32K64_DEFAULT_SBITS_PACKED, True, True, False, 80, True, 0,
        )
        assert bundle_reg2.has_prefill and bundle_reg2.ws_fc1_m192 is not None
        assert "-O2" in compiled_opts["bvt33_p8k.m16_w1_4w"]
        assert "--register-usage-level=2" in compiled_opts["bvt33_p8k.ws_fc1_ungated_m96"]
        assert "--register-usage-level=2" in compiled_opts["bvt33_p8k.ws_fc1_ungated_m192"]
        assert "-O2" not in compiled_opts["bvt33_p8k.ws_fc1_ungated_m192"]
        assert compiled_kerns["bvt33_p8k.ws_fc1_ungated_m96"].use_noalloc is True
        assert compiled_kerns["bvt33_p8k.ws_fc2_m192"].use_noalloc is True

    # Gated hyb_n32k64 keeps M128 ws_fc1/ws_fc2, preserves BVT4-009 inter % 64 == 0 guard,
    # and still passes -O2 to m16_w1_4w.
    compiled_opts.clear()
    bundle_g = raw_bundle_fn(
        16, 3584, 576, 4, True, True, True, "silu", 10.0,
        4096, False, "hash_msb_d2", "hyb_n32k64",
        bvt33_rt_mod.N32K64_DEFAULT_SBITS_PACKED, True, False, False, 80, True, 0,
    )
    assert bundle_g.has_prefill and bundle_g.ws_fc1 is not None and bundle_g.ws_fc1_m96 is None
    assert "-O2" in compiled_opts["bvt33_p8k.m16_w1_4w"]
    assert "--register-usage-level=2" in compiled_opts["bvt33_p8k.ws_fc1"]

    # inter % 64 == 0 validation: hyb_n32k64 accepts I=576 and rejects I=160; n16k128 rejects I=576.
    rt_576, _ = _make_synthetic_bvt33_runtime(
        experts=4, hidden=512, inter=576, topk=2, device=torch.device("cpu"),
        gated=False, activation="clamped_relu2", swiglu_limit=16.0,
        sign_xor_mode="hash_msb_d2", tile_layout="hyb_n32k64",
    )
    assert rt_576.intermediate == 576
    with pytest.raises(ValueError, match="intermediate % 64 == 0"):
        _make_synthetic_bvt33_runtime(
            experts=4, hidden=512, inter=160, topk=2, device=torch.device("cpu"),
            gated=False, activation="clamped_relu2", swiglu_limit=16.0,
            sign_xor_mode="hash_msb_d2", tile_layout="hyb_n32k64",
        )
    with pytest.raises(ValueError, match="intermediate % 128 == 0"):
        _make_synthetic_bvt33_runtime(
            experts=4, hidden=512, inter=576, topk=2, device=torch.device("cpu"),
            gated=False, activation="clamped_relu2", swiglu_limit=16.0,
            sign_xor_mode="pair_msb", tile_layout="n16k128",
        )
    with pytest.raises(ValueError, match="lut_entries >= 4096"):
        _make_synthetic_bvt33_runtime(
            experts=4, hidden=512, inter=256, topk=2, device=torch.device("cpu"),
            gated=False, activation="clamped_relu2", swiglu_limit=16.0,
            sign_xor_mode="pair_msb_swap", tile_layout="hyb_n32k64",
            rates_list=[8, 12, 3, 5],
            lut_tensor=torch.zeros((2048,), dtype=torch.uint16),
        )

    # Regime 2 dispatch threshold:
    # - hyb_n32k64: M * topk <= experts * 144 -> M96 (2*SMs), > -> M192 (1*SM)
    # - n16k128:    M * topk <= experts * 96  -> M96 (2*SMs), > -> M192 (1*SM)
    calls: list[tuple[str, int]] = []

    def _rec(name: str):
        def _fn(*args):
            grid = int(args[-2]) if name.startswith("ws_fc") else 0
            calls.append((name, grid))
        return _fn

    fake_progs_u = SimpleNamespace(
        prep_a=_rec("prep_a"),
        route_grp_128=None,
        route_grp_96=_rec("route_grp_96"),
        route_grp_192=_rec("route_grp_192"),
        ws_fc1=None,
        ws_fc2=None,
        ws_fc1_m96=_rec("ws_fc1_m96"),
        ws_fc2_m96=_rec("ws_fc2_m96"),
        ws_fc1_m192=_rec("ws_fc1_m192"),
        ws_fc2_m192=_rec("ws_fc2_m192"),
        zero_f32=_rec("zero_f32"),
        cast_f32=_rec("cast_f32"),
        cast_f32_accum=_rec("cast_f32_accum"),
        has_prefill=True,
    )
    monkeypatch.setattr(
        bvt33_rt_mod, "effective_cooperative_sms", lambda _d, _r, stream=None: 48
    )
    for layout, xor_mode, m_lo, m_hi in (
        ("hyb_n32k64", "hash_msb_d2", 230, 231),  # 16*144/10 = 230.4
        ("n16k128", "pair_msb", 153, 154),        # 16*96/10  = 153.6
    ):
        rt_u, _ = _make_synthetic_bvt33_runtime(
            experts=16, hidden=512, inter=256, topk=10, device=torch.device("cpu"),
            gated=False, activation="clamped_relu2", swiglu_limit=16.0,
            sign_xor_mode=xor_mode, tile_layout=layout,
        )
        monkeypatch.setattr(rt_u, "_require_programs", lambda *a, **kw: fake_progs_u)
        for m_tok, exp_rg, exp_fc1, exp_fc2, exp_grid in (
            (m_lo, "route_grp_96", "ws_fc1_m96", "ws_fc2_m96", 96),
            (m_hi, "route_grp_192", "ws_fc1_m192", "ws_fc2_m192", 48),
        ):
            calls.clear()
            _, req = _bvt33_scratch_layout(16, 512, 256, 10, m_tok, regime1_max_m=1024)
            scr = torch.empty((req,), dtype=torch.uint8)
            rt_u(
                torch.zeros((m_tok, 512), dtype=torch.bfloat16),
                torch.ones((m_tok, 10), dtype=torch.float32),
                torch.zeros((m_tok, 10), dtype=torch.int32),
                torch.empty((m_tok, 512), dtype=torch.bfloat16),
                scratch=scr,
                force_regime=2,
            )
            names = [c[0] for c in calls]
            assert exp_rg in names and exp_fc1 in names and exp_fc2 in names
            assert dict(calls)[exp_fc1] == exp_grid and dict(calls)[exp_fc2] == exp_grid


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_n32k64_m96_m192_parity_and_pair8k_regression_cuda():
    """Verify ungated hyb_n32k64 and bvt_v33_pair8k M96/M192 prefill parity (M=16..4608), edge tiles, and 40-SM portability."""
    from b12x._lib.utils.device import limit_active_sm_count

    dev = torch.device("cuda:0")
    hidden, inter = 512, 256

    def _run_m16_ref(rt: Bvt33Pair8kNativeTPMoE, x, wts, ids, scr):
        m_tot = int(x.shape[0])
        out = torch.empty((m_tot, hidden), dtype=torch.bfloat16, device=dev)
        for off in range(0, m_tot, 512):
            end = min(off + 512, m_tot)
            scr.fill_(0x7F)
            rt(x[off:end], wts[off:end], ids[off:end], out[off:end], scratch=scr, force_regime=1)
        return out

    # 1. hyb_n32k64 ungated parity across M=16, 64, 96, 128, 192, 512, 4096 (M96) & 4608 (M192).
    # With experts=30, topk=1: threshold is 30*144=4320 -> M<=4096 uses M96, M=4608 uses M192.
    rt_hyb, _ = _make_synthetic_bvt33_runtime(
        experts=30,
        hidden=hidden,
        inter=inter,
        topk=1,
        device=dev,
        gated=False,
        activation="clamped_relu2",
        swiglu_limit=16.0,
        sign_xor_mode="hash_msb_d2",
        tile_layout="hyb_n32k64",
        rates_list=[BVT33_RATES[e % len(BVT33_RATES)] for e in range(30)],
        use_pdl=True,
        regime1_max_m=512,
    )
    _, req_big = _bvt33_scratch_layout(30, hidden, inter, 1, 4608, regime1_max_m=512)
    scr_big = torch.empty((req_big,), dtype=torch.uint8, device=dev)
    for m_tok in (16, 64, 96, 128, 192, 512, 4096, 4608):
        g = torch.Generator(device="cpu").manual_seed(6100 + m_tok)
        x = torch.randn((m_tok, hidden), dtype=torch.bfloat16, generator=g).to(dev) * 0.5
        ids = torch.randint(0, 30, (m_tok, 1), dtype=torch.int32, generator=g).to(dev)
        wts = torch.ones((m_tok, 1), dtype=torch.float32, device=dev)
        ref = _run_m16_ref(rt_hyb, x, wts, ids, scr_big)
        out = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        scr_big.fill_(0x7F)
        rt_hyb(x, wts, ids, out, scratch=scr_big, force_regime=2)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out).all(), f"hyb_n32k64 M={m_tok}: non-finite output"
        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0
        ).item()
        assert cos >= 0.99999, f"hyb_n32k64 M={m_tok}: cos={cos:.6f} < 0.99999"

    # 2. Edge tile counts, 40-SM portability, inter=128 minimum K, all-invalid (-1) routes,
    #    and bvt_v33_pair8k (n16k128) regression check across both M96 and M192.
    for layout, xor_mode in (("hyb_n32k64", "hash_msb_d2"), ("n16k128", "pair_msb")):
        rt, _ = _make_synthetic_bvt33_runtime(
            experts=16,
            hidden=hidden,
            inter=inter,
            topk=4,
            device=dev,
            gated=False,
            activation="clamped_relu2",
            swiglu_limit=16.0,
            sign_xor_mode=xor_mode,
            tile_layout=layout,
            rates_list=[0, 1, 3, 5, 6, 7, 3, 5, 0, 1, 3, 5, 6, 7, 3, 5],
            use_pdl=True,
            regime1_max_m=640,
        )
        # M=320 (avg_m=80 -> M96) and M=640 (avg_m=160 -> M192 for both hyb_n32k64 and n16k128)
        for m_tok, target_counts in (
            (320, [1, 15, 16, 48, 49, 64, 65, 95, 96, 97, 128, 192, 200]),
            (640, [1, 15, 16, 48, 49, 64, 65, 96, 97, 128, 129, 191, 192, 193, 256]),
        ):
            r_tot = m_tok * 4
            flat_ids: list[int] = []
            for e_idx, cnt in enumerate(target_counts):
                flat_ids.extend([e_idx] * cnt)
            rem_e = 16 - len(target_counts)
            for i in range(r_tot - len(flat_ids)):
                flat_ids.append(len(target_counts) + (i % max(1, rem_e)))
            g = torch.Generator(device="cpu").manual_seed(7200 + m_tok)
            perm = torch.randperm(r_tot, generator=g).tolist()
            ids = torch.tensor(
                [flat_ids[p] for p in perm], dtype=torch.int32, device=dev
            ).view(m_tok, 4)
            x = torch.randn((m_tok, hidden), dtype=torch.bfloat16, generator=g).to(dev) * 0.5
            wts = torch.softmax(
                torch.randn((m_tok, 4), dtype=torch.float32, generator=g), dim=-1
            ).to(dev)
            _, req = _bvt33_scratch_layout(16, hidden, inter, 4, m_tok, regime1_max_m=640)
            scr = torch.empty((req,), dtype=torch.uint8, device=dev)
            ref = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
            y_r2 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
            y_40 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
            scr.fill_(0x7F)
            rt(x, wts, ids, ref, scratch=scr, force_regime=1)
            scr.fill_(0x7F)
            rt(x, wts, ids, y_r2, scratch=scr, force_regime=2)
            scr.fill_(0x7F)
            with limit_active_sm_count(40, device=dev):
                rt(x, wts, ids, y_40, scratch=scr, force_regime=2)
            torch.cuda.synchronize(dev)
            assert torch.isfinite(y_r2).all() and torch.isfinite(y_40).all()
            for tag, cand in (("full", y_r2), ("40sm", y_40)):
                cos = torch.nn.functional.cosine_similarity(
                    ref.float().flatten(), cand.float().flatten(), dim=0
                ).item()
                assert cos >= 0.99999, f"{layout} M={m_tok} {tag}: cos={cos:.6f}"

        # All-invalid (-1) routes -> exact zeros.
        ids_inv = torch.full((320, 4), -1, dtype=torch.int32, device=dev)
        y_inv = torch.full((320, hidden), 1.0, dtype=torch.bfloat16, device=dev)
        _, req_inv = _bvt33_scratch_layout(16, hidden, inter, 4, 320, regime1_max_m=512)
        scr_inv = torch.empty((req_inv,), dtype=torch.uint8, device=dev)
        scr_inv.fill_(0x7F)
        rt(
            torch.zeros((320, hidden), dtype=torch.bfloat16, device=dev),
            torch.ones((320, 4), dtype=torch.float32, device=dev),
            ids_inv,
            y_inv,
            scratch=scr_inv,
            force_regime=2,
        )
        torch.cuda.synchronize(dev)
        assert torch.all(y_inv == 0), f"{layout}: all-invalid routes did not zero output"

    # Minimum k_dim boundary (inter=128 -> n_k64=2, n_k32=4) on hyb_n32k64.
    rt_min, _ = _make_synthetic_bvt33_runtime(
        experts=16, hidden=hidden, inter=128, topk=4, device=dev,
        gated=False, activation="clamped_relu2", swiglu_limit=16.0,
        sign_xor_mode="hash_msb_d2", tile_layout="hyb_n32k64",
        rates_list=[0, 1, 3, 5, 6, 7, 3, 5, 0, 1, 3, 5, 6, 7, 3, 5],
        use_pdl=True, regime1_max_m=512,
    )
    g_m = torch.Generator(device="cpu").manual_seed(7999)
    x_m = torch.randn((320, hidden), dtype=torch.bfloat16, generator=g_m).to(dev) * 0.5
    wts_m = torch.softmax(torch.randn((320, 4), dtype=torch.float32, generator=g_m), dim=-1).to(dev)
    ids_m = torch.randint(0, 16, (320, 4), dtype=torch.int32, generator=g_m).to(dev)
    _, req_m = _bvt33_scratch_layout(16, hidden, 128, 4, 320, regime1_max_m=512)
    scr_m = torch.empty((req_m,), dtype=torch.uint8, device=dev)
    ref_m = torch.empty((320, hidden), dtype=torch.bfloat16, device=dev)
    y_m = torch.empty((320, hidden), dtype=torch.bfloat16, device=dev)
    scr_m.fill_(0x7F)
    rt_min(x_m, wts_m, ids_m, ref_m, scratch=scr_m, force_regime=1)
    scr_m.fill_(0x7F)
    rt_min(x_m, wts_m, ids_m, y_m, scratch=scr_m, force_regime=2)
    torch.cuda.synchronize(dev)
    cos_m = torch.nn.functional.cosine_similarity(
        ref_m.float().flatten(), y_m.float().flatten(), dim=0
    ).item()
    assert cos_m >= 0.99999, f"hyb_n32k64 inter=128 cos={cos_m:.6f}"

    # 3. BVT4-009 tail-64 support: inter=576 (inter % 64 == 0, inter % 128 == 64) ungated
    #    hyb_n32k64 across Regime 0/1 and Regime 2 M96 (M=320) & M192 (M=640), plus isolated
    #    tail-64 column signal check (cols 512..575 active, cols 0..511 zero-scaled).
    rt_576, _ = _make_synthetic_bvt33_runtime(
        experts=16, hidden=hidden, inter=576, topk=4, device=dev,
        gated=False, activation="clamped_relu2", swiglu_limit=16.0,
        sign_xor_mode="hash_msb_d2", tile_layout="hyb_n32k64",
        rates_list=[0, 1, 3, 5, 6, 7, 3, 5, 0, 1, 3, 5, 6, 7, 3, 5],
        use_pdl=True, regime1_max_m=640,
    )
    for m_tok in (16, 320, 640):
        g5 = torch.Generator(device="cpu").manual_seed(8576 + m_tok)
        x5 = torch.randn((m_tok, hidden), dtype=torch.bfloat16, generator=g5).to(dev) * 0.5
        wts5 = torch.softmax(
            torch.randn((m_tok, 4), dtype=torch.float32, generator=g5), dim=-1
        ).to(dev)
        ids5 = torch.randint(0, 16, (m_tok, 4), dtype=torch.int32, generator=g5).to(dev)
        _, req5 = _bvt33_scratch_layout(16, hidden, 576, 4, m_tok, regime1_max_m=640)
        scr5 = torch.empty((req5,), dtype=torch.uint8, device=dev)
        ref5 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        y5 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        scr5.fill_(0x7F)
        rt_576(x5, wts5, ids5, ref5, scratch=scr5, force_regime=1)
        scr5.fill_(0x7F)
        rt_576(x5, wts5, ids5, y5, scratch=scr5, force_regime=2)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(y5).all(), f"hyb_n32k64 I=576 M={m_tok}: non-finite output"
        cos5 = torch.nn.functional.cosine_similarity(
            ref5.float().flatten(), y5.float().flatten(), dim=0
        ).item()
        assert cos5 >= 0.99999, f"hyb_n32k64 I=576 M={m_tok}: cos={cos5:.6f}"
        if m_tok == 16:
            y5_r0 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
            scr5.fill_(0x7F)
            rt_576(x5, wts5, ids5, y5_r0, scratch=scr5, force_regime=0)
            torch.cuda.synchronize(dev)
            cos5_r0 = torch.nn.functional.cosine_similarity(
                y5_r0.float().flatten(), y5.float().flatten(), dim=0
            ).item()
            assert cos5_r0 >= 0.998, f"hyb_n32k64 I=576 R0-vs-R2: cos={cos5_r0:.6f}"

    # Isolated tail-64 check: zero cols 0..511 scales so ONLY cols 512..575 (FWHT-64) drive output.
    rt_576.w1_row_scales[:, :512].zero_()
    for m_tok in (320, 640):
        g_t = torch.Generator(device="cpu").manual_seed(9576 + m_tok)
        x_t = torch.randn((m_tok, hidden), dtype=torch.bfloat16, generator=g_t).to(dev) * 0.5
        wts_t = torch.softmax(
            torch.randn((m_tok, 4), dtype=torch.float32, generator=g_t), dim=-1
        ).to(dev)
        ids_t = torch.randint(0, 16, (m_tok, 4), dtype=torch.int32, generator=g_t).to(dev)
        _, req_t = _bvt33_scratch_layout(16, hidden, 576, 4, m_tok, regime1_max_m=640)
        scr_t = torch.empty((req_t,), dtype=torch.uint8, device=dev)
        ref_t = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        y_t = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        scr_t.fill_(0x7F)
        rt_576(x_t, wts_t, ids_t, ref_t, scratch=scr_t, force_regime=1)
        scr_t.fill_(0x7F)
        rt_576(x_t, wts_t, ids_t, y_t, scratch=scr_t, force_regime=2)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(y_t).all() and y_t.float().abs().max().item() > 1e-4
        cos_t = torch.nn.functional.cosine_similarity(
            ref_t.float().flatten(), y_t.float().flatten(), dim=0
        ).item()
        assert cos_t >= 0.99999, f"hyb_n32k64 I=576 tail-64 M={m_tok}: cos={cos_t:.6f}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_n32k64_pair_msb_swap_dual2_m96_m192_cuda():
    """Verify ungated hyb_n32k64 pair_msb_swap with dual2 rates 8/12 across M96 and M192 (bar.sync(5) mid-K path)."""
    dev = torch.device("cuda:0")
    hidden, inter, experts, topk = 512, 256, 16, 4
    rates = [0, 1, 3, 5, 6, 7, 8, 12, 8, 12, 8, 12, 3, 5, 8, 12]
    rt, _ = _make_synthetic_bvt33_runtime(
        experts=experts,
        hidden=hidden,
        inter=inter,
        topk=topk,
        device=dev,
        gated=False,
        activation="clamped_relu2",
        swiglu_limit=16.0,
        sign_xor_mode="pair_msb_swap",
        tile_layout="hyb_n32k64",
        rates_list=rates,
        use_pdl=True,
        regime1_max_m=640,
    )
    # M=320 (avg_m=80 -> M96) and M=640 (avg_m=160 -> M192, including both t_cnt<=96 and t_cnt>96 on dual2 experts).
    for m_tok, counts in (
        (320, [48, 64, 80, 80, 80, 80, 96, 97, 64, 128, 48, 95, 80, 80, 80, 80]),
        (640, [96, 128, 160, 160, 160, 160, 48, 64, 192, 193, 256, 160, 160, 160, 192, 271]),
    ):
        r_tot = m_tok * topk
        assert sum(counts) == r_tot
        flat_ids: list[int] = []
        for e_idx, cnt in enumerate(counts):
            flat_ids.extend([e_idx] * cnt)
        g = torch.Generator(device="cpu").manual_seed(9812 + m_tok)
        perm = torch.randperm(r_tot, generator=g).tolist()
        ids = torch.tensor(
            [flat_ids[p] for p in perm], dtype=torch.int32, device=dev
        ).view(m_tok, topk)
        x = torch.randn((m_tok, hidden), dtype=torch.bfloat16, generator=g).to(dev) * 0.5
        wts = torch.softmax(
            torch.randn((m_tok, topk), dtype=torch.float32, generator=g), dim=-1
        ).to(dev)
        _, req = _bvt33_scratch_layout(experts, hidden, inter, topk, m_tok, regime1_max_m=640)
        scr = torch.empty((req,), dtype=torch.uint8, device=dev)
        ref = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        out = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        scr.fill_(0x7F)
        rt(x, wts, ids, ref, scratch=scr, force_regime=1)
        scr.fill_(0x7F)
        rt(x, wts, ids, out, scratch=scr, force_regime=2)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out).all(), f"pair_msb_swap dual2 M={m_tok}: non-finite output"
        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0
        ).item()
        assert cos >= 0.99999, f"pair_msb_swap dual2 M={m_tok}: cos={cos:.6f}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_n32k64_m16_4w_and_m96_m192_zero_spill_cuda(tmp_path, monkeypatch):
    """Audit cuobjdump resource usage on hyb_n32k64 hash_msb_d2: STACK=0, LOCAL=0 on m16_w1_4w and M96/M192."""
    import re
    import shutil
    import subprocess

    from b12x._lib import compiler as b12x_compiler
    from b12x.moe._shared.p8.bvt33.runtime import _compile_bvt33_bundle

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not pathlib.Path(cuobjdump).is_file():
        pytest.skip("cuobjdump not found")

    for inter_val in (3584, 576):
        sub_dir = tmp_path / f"i{inter_val}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_dir))
        b12x_compiler._MEMORY_CACHE.clear()
        spec = Bvt33ProgramSpec(
            experts=16,
            hidden=1536,
            intermediate=inter_val,
            topk=4,
            gated=False,
            activation="clamped_relu2",
            clamp_scale=16.0,
            lut_entries=4096,
            sign_xor_mode="hash_msb_d2",
            tile_layout="hyb_n32k64",
        )
        _compile_bvt33_bundle.__wrapped__(
            spec.experts, spec.hidden, spec.intermediate, spec.topk,
            spec.apply_h128_in, spec.apply_h128_mid, spec.gated, spec.activation,
            spec.clamp_scale, spec.lut_entries, spec.per_rate_lut, spec.sign_xor_mode,
            spec.tile_layout, spec.rate_s_bits_packed, spec.use_pdl, spec.use_noalloc,
            spec.dec_w1_pre_expand_x, spec.m16_w2_max_regs, True, 0,
        )

        obj_files = sorted(sub_dir.rglob("*.o"))
        assert obj_files, f"No compiled .o cubin wrappers written under {sub_dir}"

        checked: dict[str, tuple[int, int, int]] = {}
        for obj in obj_files:
            raw = obj.read_bytes()
            # Extract embedded CUDA ELF cubin(s) from host .o wrapper.
            pos = 0
            elf_idx = 0
            while True:
                idx = raw.find(b"\x7fELF", pos)
                if idx < 0:
                    break
                pos = idx + 4
                if idx == 0:
                    continue
                cubin = sub_dir / f"{obj.stem}_{elf_idx}.cubin"
                cubin.write_bytes(raw[idx:])
                elf_idx += 1
                proc = subprocess.run(
                    [cuobjdump, "--dump-resource-usage", str(cubin)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0 or "REG:" not in proc.stdout:
                    continue
                cur_fn = ""
                for line in proc.stdout.splitlines():
                    m_fn = re.search(r"Function\s+([^:]+):", line)
                    if m_fn:
                        cur_fn = m_fn.group(1)
                    m_res = re.search(
                        r"REG:(\d+)\s+STACK:(\d+).*?LOCAL:(\d+)", line
                    )
                    if m_res and cur_fn:
                        reg, stk, loc = int(m_res.group(1)), int(m_res.group(2)), int(m_res.group(3))
                        checked[f"{obj.stem}:{cur_fn}"] = (reg, stk, loc)
                        assert stk == 0 and loc == 0, (
                            f"Kernel spill detected for I={inter_val} in {cur_fn} ({obj.name}): "
                            f"REG={reg}, STACK={stk}, LOCAL={loc}"
                        )

        required_substrings = (
            "Bvt33M16W1Fused4WarpKernel",
            "Bvt33WsFc1UngatedKernel",
            "Bvt33WsFc2UngatedKernel",
        )
        for req_sub in required_substrings:
            matches = [k for k in checked if req_sub in k]
            assert matches, f"Missing cuobjdump audit entry for I={inter_val} {req_sub}; got {sorted(checked)}"
            if "UngatedKernel" in req_sub:
                assert len(matches) >= 2, f"Expected both M96 and M192 for I={inter_val} {req_sub}; got {matches}"
                for fn in matches:
                    assert checked[fn][0] <= 128, f"I={inter_val} {fn} exceeded 128 regs: {checked[fn]}"
