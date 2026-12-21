"""Tests for device-L2-aware prefill_evict_b, tc_gemv_dsmem, and SM-scaled bf16_gemv tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv import _preparation as bf16_prep
from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
from b12x.gemm.bf16_gemv._tuning import (
    TUNING,
    GemvConfig,
    GemvQuery,
    _PREFILL_TK128_TILES,
    _tc_split_k_candidates,
    bf16_prefill_default_evict_b,
    bf16_prefill_l2_size_bytes,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    MemoryRequirements,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.device import detect_device
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_GC24 = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 GC24")
SM121_GC16 = DeviceIdentity("nvidia", (12, 1), 16, "NVIDIA GB10 GC16")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM120_110 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
SM120_GC48 = DeviceIdentity("nvidia", (12, 0), 48, "SM120 GC48")
SM120_GC24 = DeviceIdentity("nvidia", (12, 0), 24, "SM120 GC24")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "SM89")


def _q(
    *,
    max_rows: int = 256,
    in_features: int = 5120,
    out_features: int = 2048,
    output_dtype: str = "bfloat16",
    bias_dtype: str | None = None,
    effort: str = "default",
) -> GemvQuery:
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype=output_dtype,
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=bias_dtype,
        autotune_effort=effort,
    )


def _assert_contract_invariants(q: GemvQuery, device) -> GemvConfig:
    cfg = TUNING.default_config(q, device)
    TUNING.validate_config(q, cfg, device)
    TUNING.parameter_space(q, device).validate(TUNING.config_payload(cfg))
    default_choices = {c for _, c in TUNING.choices(q, device)}
    off_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    audit_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), device)
    }
    assert cfg in default_choices
    assert off_choices == {cfg}
    assert default_choices <= audit_choices
    return cfg


def test_schema_versions_and_backward_compatible_decode():
    assert TUNING.config_schema_version == 26
    assert TUNING.candidate_contract_version == 39

    legacy_payload = {
        "backend": "prefill",
        "rows_per_tile": 8,
        "block_threads": 128,
        "split_k": 1,
        "prefill_tile": (64, 64, 128, 4, 2),
    }
    decoded = TUNING.decode_config(legacy_payload)
    assert decoded == GemvConfig(
        backend="prefill",
        prefill_tile=(64, 64, 128, 4, 2),
        prefill_evict_b=None,
        tc_gemv_dsmem=None,
    )


def test_bf16_prefill_l2_size_and_auto_evict_b_thresholds():
    for dev in (
        SM121_48,
        SM121_44,
        SM121_40,
        DetectedDevice(0, SM121_48),
        SimpleNamespace(compute_capability=(12, 1)),
    ):
        assert bf16_prefill_l2_size_bytes(dev) == 24 << 20
    for dev in (SM120_188, SM120_GC48, SM103, SM89, None):
        assert bf16_prefill_l2_size_bytes(dev) == 96 << 20

    tile = (64, 64, 128, 4, 2)
    # 10 MiB (< 12 MiB SM121 threshold, < 32 MiB SM120 threshold) -> False everywhere.
    assert (
        bf16_prefill_default_evict_b(1280, 4096, prefill_tile=tile, device=SM121_48)
        is False
    )
    assert (
        bf16_prefill_default_evict_b(1280, 4096, prefill_tile=tile, device=SM120_188)
        is False
    )

    # 12 MiB, 20 MiB, 30 MiB -> True on SM121 (>= 12 MiB), False on SM120/SM103/None (< 32 MiB).
    for n, k in ((1536, 4096), (2048, 5120), (3072, 5120)):
        assert (
            bf16_prefill_default_evict_b(n, k, prefill_tile=tile, device=SM121_48)
            is True
        )
        for other in (SM120_188, SM103, None):
            assert (
                bf16_prefill_default_evict_b(n, k, prefill_tile=tile, device=other)
                is False
            )

    # 32 MiB -> True everywhere.
    for dev in (SM121_48, SM120_188, SM103, None):
        assert (
            bf16_prefill_default_evict_b(4096, 4096, prefill_tile=tile, device=dev)
            is True
        )

    # Default prefill_tile=None and direct_vec=False preserve the 4 MiB threshold on all devices.
    for dev in (SM121_48, SM120_188, None):
        assert (
            bf16_prefill_default_evict_b(384, 5120, prefill_tile=None, device=dev)
            is False
        )
        assert (
            bf16_prefill_default_evict_b(512, 4096, prefill_tile=None, device=dev)
            is True
        )
        assert (
            bf16_prefill_default_evict_b(
                512, 4096, prefill_tile=tile, direct_vec=False, device=dev
            )
            is True
        )


def test_offline_compile_jobs_resolve_prefill_evict_b_without_cuda_queries(monkeypatch):
    from b12x._lib import compiler

    q = _q(max_rows=256, out_features=2048, in_features=5120)  # 20 MiB
    cfg_auto = GemvConfig(backend="prefill", prefill_tile=(64, 64, 128, 4, 2))
    cfg_true = GemvConfig(
        backend="prefill", prefill_tile=(64, 64, 128, 4, 2), prefill_evict_b=True
    )
    cfg_false = GemvConfig(
        backend="prefill", prefill_tile=(64, 64, 128, 4, 2), prefill_evict_b=False
    )

    def _forbid_cuda_props(*_args, **_kwargs):
        raise AssertionError("offline resolution must not call get_device_properties")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_cuda_props)

    decl = bf16_prep.plan(q)
    jobs_sm121_auto = decl._compile_jobs(cfg_auto, DetectedDevice(0, SM121_48))
    jobs_sm121_true = decl._compile_jobs(cfg_true, DetectedDevice(0, SM121_48))
    jobs_sm120_auto = decl._compile_jobs(cfg_auto, DetectedDevice(0, SM120_188))
    jobs_sm120_false = decl._compile_jobs(cfg_false, DetectedDevice(0, SM120_188))

    assert jobs_sm121_auto[0].args[1]["prefill_evict_b"] is True
    assert jobs_sm120_auto[0].args[1]["prefill_evict_b"] is False
    # Auto resolves to the same CompileJob payload as the matching explicit bool.
    assert jobs_sm121_auto == jobs_sm121_true
    assert jobs_sm120_auto == jobs_sm120_false

    # Offline compile worker with populated _DEVICE_ARCH_KEYS resolves SM121 without CUDA driver.
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
    monkeypatch.setitem(compiler._DEVICE_ARCH_KEYS, 0, ("cuda", (12, 1), 48))
    assert bf16_prefill_l2_size_bytes(0) == 24 << 20
    assert (
        bf16_prefill_default_evict_b(
            2048, 5120, prefill_tile=(64, 64, 128, 4, 2), device=0
        )
        is True
    )


def test_prefill_evict_b_validation_and_l2_transition_band_choices():
    q_20m = _q(max_rows=256, out_features=2048, in_features=5120)  # 20 MiB
    for bad_backend in ("simt", "tc", "mma", "torch"):
        with pytest.raises(ValueError, match="prefill_evict_b"):
            TUNING.validate_config(
                q_20m, GemvConfig(backend=bad_backend, prefill_evict_b=True), SM121_48
            )
    for bad_val in (0, 1, "true"):
        with pytest.raises(ValueError, match="prefill_evict_b"):
            TUNING.validate_config(
                q_20m,
                GemvConfig(backend="prefill", prefill_evict_b=bad_val),
                SM121_48,
            )
    for valid_val in (None, False, True):
        TUNING.validate_config(
            q_20m,
            GemvConfig(
                backend="prefill",
                prefill_tile=(64, 64, 128, 4, 2),
                prefill_evict_b=valid_val,
            ),
            SM121_48,
        )

    # SM121 (24 MiB L2 -> transition band [6 MiB, 48 MiB]):
    # 20 MiB: explicit tiles auto-resolve to True -> default races (None, False) = 2x per tile.
    _assert_contract_invariants(q_20m, SM121_48)
    sm121_20m_prefill = [
        c for _, c in TUNING.choices(q_20m, SM121_48) if c.backend == "prefill"
    ]
    for tile in (None, *_PREFILL_TK128_TILES):
        evicts = {
            c.prefill_evict_b for c in sm121_20m_prefill if c.prefill_tile == tile
        }
        assert evicts == {None, False}

    # 8 MiB on SM121 (inside [6 MiB, 48 MiB]): explicit tiles auto=False -> race (None, True),
    # while prefill_tile=None auto=True (>= 4 MiB) -> race (None, False).
    q_8m = _q(max_rows=128, out_features=1024, in_features=4096)  # 8 MiB
    _assert_contract_invariants(q_8m, SM121_48)
    sm121_8m_prefill = [
        c for _, c in TUNING.choices(q_8m, SM121_48) if c.backend == "prefill"
    ]
    assert {c.prefill_evict_b for c in sm121_8m_prefill if c.prefill_tile is None} == {
        None,
        False,
    }
    for tile in _PREFILL_TK128_TILES:
        assert {
            c.prefill_evict_b for c in sm121_8m_prefill if c.prefill_tile == tile
        } == {None, True}

    # Outside SM121 transition band (315 MiB LM head > 48 MiB): stays 1x (None only).
    q_lm = _q(max_rows=256, out_features=32320, in_features=5120)
    _assert_contract_invariants(q_lm, SM121_48)
    sm121_lm_prefill = [
        c for _, c in TUNING.choices(q_lm, SM121_48) if c.backend == "prefill"
    ]
    assert {c.prefill_evict_b for c in sm121_lm_prefill} == {None}

    # SM120 (96 MiB L2 -> transition band [24 MiB, 192 MiB]):
    # 32 MiB is inside band -> races (None, False) = 2x per tile; 16 MiB is below band -> 1x.
    q_32m = _q(max_rows=256, out_features=4096, in_features=4096)
    assert _assert_contract_invariants(q_32m, SM120_188) == GemvConfig(backend="torch")
    sm120_32m_prefill = [
        c for _, c in TUNING.choices(q_32m, SM120_188) if c.backend == "prefill"
    ]
    assert sm120_32m_prefill
    for tile in _PREFILL_TK128_TILES:
        assert {
            c.prefill_evict_b for c in sm120_32m_prefill if c.prefill_tile == tile
        } == {None, False}

    q_16m = _q(max_rows=256, out_features=2048, in_features=4096)
    assert _assert_contract_invariants(q_16m, SM120_188) == GemvConfig(backend="torch")
    sm120_16m_prefill = [
        c for _, c in TUNING.choices(q_16m, SM120_188) if c.backend == "prefill"
    ]
    assert sm120_16m_prefill
    assert {c.prefill_evict_b for c in sm120_16m_prefill} == {None}


def test_prefill_large_lowered_to_1024_on_sm120_plus_without_changing_defaults():
    for n in (1024, 2048, 4096):
        q = _q(max_rows=256, out_features=n, in_features=4096)
        for dev in (SM120_188, SM120_110, SM120_GC48, SM120_GC24):
            assert _assert_contract_invariants(q, dev) == GemvConfig(backend="torch")
            backends = {c.backend for _, c in TUNING.choices(q, dev)}
            assert {"prefill", "torch"} <= backends
        # SM103, SM89, and device=None keep the 8192 threshold.
        for dev in (SM103, SM89, None):
            assert _assert_contract_invariants(q, dev) == GemvConfig(backend="torch")
            backends = {c.backend for _, c in TUNING.choices(q, dev)}
            assert "prefill" not in backends


def test_tc_gemv_dsmem_validation_choices_and_memory_requirements(monkeypatch):
    q_m8 = _q(max_rows=8, out_features=512, in_features=2048)
    q_m16 = _q(max_rows=16, out_features=512, in_features=2048)

    for bad_backend in ("simt", "mma", "prefill", "torch"):
        with pytest.raises(ValueError, match="tc_gemv_dsmem"):
            TUNING.validate_config(
                q_m8, GemvConfig(backend=bad_backend, tc_gemv_dsmem=True), SM121_48
            )
    for bad_val in (0, 1, "yes"):
        with pytest.raises(ValueError, match="tc_gemv_dsmem"):
            TUNING.validate_config(
                q_m8,
                GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=bad_val),
                SM121_48,
            )
    for bad_sk in (1, 16):
        with pytest.raises(ValueError, match="tc_gemv_dsmem"):
            TUNING.validate_config(
                q_m8,
                GemvConfig(backend="tc", split_k=bad_sk, tc_gemv_dsmem=True),
                SM121_48,
            )
    q_small_k = _q(max_rows=8, out_features=1024, in_features=16)
    with pytest.raises(ValueError, match="tc_gemv_dsmem"):
        TUNING.validate_config(
            q_small_k,
            GemvConfig(backend="tc", split_k=1, tc_gemv_dsmem=False),
            SM121_48,
        )

    # SM121 (40/44/48 SMs) and SM120 (110/188/GC24 SMs) race tc_gemv_dsmem on split_k in (2, 4).
    for dev in (SM121_48, SM121_44, SM121_40, SM120_110, SM120_188, SM120_GC24):
        cfg8 = _assert_contract_invariants(q_m8, dev)
        assert cfg8.tc_gemv_dsmem is None
        tc8 = [c for _, c in TUNING.choices(q_m8, dev) if c.backend == "tc"]
        assert {c.tc_gemv_dsmem for c in tc8 if c.split_k == 1} == {None}
        if any(c.split_k == 2 for c in tc8):
            assert {c.tc_gemv_dsmem for c in tc8 if c.split_k == 2} == {
                None,
                False,
                True,
            }
        if any(c.split_k == 4 for c in tc8):
            assert {c.tc_gemv_dsmem for c in tc8 if c.split_k == 4} == {
                None,
                False,
                True,
            }
        if any(c.split_k == 8 for c in tc8):
            assert {c.tc_gemv_dsmem for c in tc8 if c.split_k == 8} == {None}

        # At M=16 (> 8), split_k=4 does not race DSMEM in default, while split_k=2 does.
        _assert_contract_invariants(q_m16, dev)
        tc16 = [c for _, c in TUNING.choices(q_m16, dev) if c.backend == "tc"]
        if any(c.split_k == 2 for c in tc16):
            assert {c.tc_gemv_dsmem for c in tc16 if c.split_k == 2} == {
                None,
                False,
                True,
            }
        if any(c.split_k == 4 for c in tc16):
            assert {c.tc_gemv_dsmem for c in tc16 if c.split_k == 4} == {None}

    # SM103, SM89, device=None, and partial stubs without sm_count keep tc_gemv_dsmem=(None,).
    for dev in (SM103, SM89, None, SimpleNamespace(compute_capability=(12, 0))):
        _assert_contract_invariants(q_m8, dev)
        for effort in ("off", "default", "audit"):
            tc_cands = [
                c
                for _, c in TUNING.choices(replace(q_m8, autotune_effort=effort), dev)
                if c.backend == "tc"
            ]
            if effort != "off":
                assert tc_cands
            assert all(c.tc_gemv_dsmem is None for c in tc_cands)

    # Memory requirements obey explicit tc_gemv_dsmem=True/False regardless of auto-DSMEM.
    decl = bf16_prep.plan(q_m8)
    dev_det = DetectedDevice(0, SM121_48)
    monkeypatch.setattr(bf16_tc, "tc_gemv_auto_dsmem", lambda *_a, **_kw: True)
    assert (
        decl._memory_requirements(
            GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=None), dev_det
        )
        == MemoryRequirements()
    )
    mem_forced_off = decl._memory_requirements(
        GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=False), dev_det
    )
    assert mem_forced_off.scratch_nbytes > 0

    monkeypatch.setattr(bf16_tc, "tc_gemv_auto_dsmem", lambda *_a, **_kw: False)
    assert (
        decl._memory_requirements(
            GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=True), dev_det
        )
        == MemoryRequirements()
    )
    mem_auto_off = decl._memory_requirements(
        GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=None), dev_det
    )
    assert mem_auto_off.scratch_nbytes == mem_forced_off.scratch_nbytes


def test_tc_split_k_candidates_scale_for_40_44_48_sm121_and_green_contexts():
    q_router = _q(max_rows=8, out_features=384, in_features=5120)  # 24 n_blocks

    # 48-SM SM121: 4*48=192 -> sk=8 (192 CTAs) fits.
    # 44-SM / 40-SM SM121: 4*SM=176/160 -> sk=4 (96 CTAs) fits, sk=8 (192 CTAs) pruned.
    splits_48 = _tc_split_k_candidates(q_router, SM121_48)
    splits_44 = _tc_split_k_candidates(q_router, SM121_44)
    splits_40 = _tc_split_k_candidates(q_router, SM121_40)
    assert {2, 4, 8} <= set(splits_48)
    assert {2, 4} <= set(splits_44) and 8 not in splits_44
    assert {2, 4} <= set(splits_40) and 8 not in splits_40

    # 24-SM green context: n_blocks=24 fills 24 SMs -> sk=1 included; max_ctas=96 -> sk=4 (96) fits, sk=8 (192) pruned.
    splits_gc24 = _tc_split_k_candidates(q_router, SM121_GC24)
    assert 1 in splits_gc24
    assert 4 in splits_gc24
    assert 8 not in splits_gc24

    # 16-SM green context at N=128 (8 n_blocks): min_ctas=16 allows sk=2 (16 CTAs), max_ctas=64 prunes sk=16 (128 CTAs).
    q_narrow = _q(max_rows=8, out_features=128, in_features=4096)
    splits_gc16 = _tc_split_k_candidates(q_narrow, SM121_GC16)
    assert 2 in splits_gc16
    assert 8 in splits_gc16
    assert 16 not in splits_gc16

    # Verify full contract invariants across every device variant and representative shapes.
    devices = (
        SM121_48,
        SM121_44,
        SM121_40,
        SM121_GC24,
        SM121_GC16,
        SM120_188,
        SM120_110,
        SM120_GC48,
        SM120_GC24,
        SM103,
        None,
    )
    for dev in devices:
        for m, n, k in (
            (1, 384, 5120),
            (8, 512, 2048),
            (16, 2048, 5120),
            (64, 2048, 5120),
            (256, 2048, 5120),
        ):
            _assert_contract_invariants(
                _q(max_rows=m, out_features=n, in_features=k), dev
            )


def test_prefill_evict_b_cuda_parity_and_cudagraph_replay(tmp_path):
    device = require_b12x()
    detected = detect_device(device)
    torch.manual_seed(0)
    m, n, k = 256, 2048, 5120  # 20 MiB weight matrix (in SM121 L2 transition band)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    ref = torch.matmul(x.float(), w.float().T)
    tile = (64, 64, 128, 4, 2)

    q = bf16_gemv.query_from_call(x, w)
    expected_auto = detected.identity.compute_capability == (12, 1)

    for evict_opt, expected_resolved in (
        (None, expected_auto),
        (False, False),
        (True, True),
    ):
        cfg = GemvConfig(
            backend="prefill", prefill_tile=tile, prefill_evict_b=evict_opt
        )
        plan = bf16_gemv.plan(q, override=cfg)
        out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=0,
            cache_dir=tmp_path / f"prefill_evict_{evict_opt}",
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"prefill-evict-{evict_opt}",
                        prepare_call=lambda state, out=out: state.prepare_call(
                            x, w, out=out
                        ),
                    ),
                )
            )
            state = require_prepared(plan, "gemm.bf16_gemv", x.device)
            assert state.launcher.evict_b is expected_resolved

            # Eager parity from NaN-initialized output.
            bf16_gemv.mm(x, w, plan=plan, out=out)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out.float(), ref, atol=1.5, rtol=2e-2)

            # CUDA graph capture and steady-state replay with zero allocations.
            out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                bf16_gemv.mm(x, w, plan=plan, out=out)
            torch.cuda.synchronize(device)
            out.fill_(float("nan"))
            alloc_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out.float(), ref, atol=1.5, rtol=2e-2)


def test_tc_gemv_dsmem_cuda_parity_and_cudagraph_replay(tmp_path):
    device = require_b12x()
    detected = detect_device(device)
    if detected.identity.compute_capability[0] < 12:
        pytest.skip("SM120+ required for tc_gemv_dsmem parity")

    torch.manual_seed(1)
    m, n, k = 8, 512, 2048
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    ref = torch.matmul(x.float(), w.float().T)
    q = bf16_gemv.query_from_call(x, w)

    for dsmem_opt in (False, True):
        cfg = GemvConfig(backend="tc", split_k=2, tc_gemv_dsmem=dsmem_opt)
        plan = bf16_gemv.plan(q, override=cfg)
        out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=0,
            cache_dir=tmp_path / f"tc_dsmem_{dsmem_opt}",
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"tc-dsmem-{dsmem_opt}",
                        prepare_call=lambda state, out=out: state.prepare_call(
                            x, w, out=out
                        ),
                    ),
                )
            )
            state = require_prepared(plan, "gemm.bf16_gemv", x.device)
            assert state.launcher.use_dsmem is dsmem_opt
            if dsmem_opt:
                assert state.required_workspace == 0
                ws = None
            else:
                assert state.required_workspace > 0
                ws = torch.empty(
                    state.required_workspace, device=device, dtype=torch.uint8
                )
            call_flags = state.allocate_persistent_flags()

            # Eager parity from NaN-initialized output.
            bf16_gemv.mm(x, w, plan=plan, out=out, workspace=ws, flags=call_flags)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=2e-2)

            # CUDA graph capture and replay with zero steady-state allocations.
            out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                bf16_gemv.mm(x, w, plan=plan, out=out, workspace=ws, flags=call_flags)
            torch.cuda.synchronize(device)
            out.fill_(float("nan"))
            alloc_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=2e-2)


def test_live_preparation_session_autotune_races_prefill_evict_b_and_tc_dsmem(tmp_path):
    device = require_b12x()
    detected = detect_device(device)
    if detected.identity.compute_capability[0] < 12:
        pytest.skip("SM120+ required for live prefill_evict_b / tc_gemv_dsmem race")

    # 1. Live autotune race for prefill_evict_b in the L2 transition band.
    # Use 20 MiB on SM121 (24 MiB L2) or 32 MiB on SM120 (96 MiB L2).
    m_p, n_p, k_p = (
        (256, 2048, 5120)
        if detected.identity.compute_capability == (12, 1)
        else (256, 4096, 4096)
    )
    torch.manual_seed(2)
    x_p = torch.randn((m_p, k_p), device=device, dtype=torch.bfloat16)
    w_p = torch.randn((n_p, k_p), device=device, dtype=torch.bfloat16)
    ref_p = torch.matmul(x_p.float(), w_p.float().T)
    q_p = replace(bf16_gemv.query_from_call(x_p, w_p), autotune_effort="default")
    prefill_candidates = [c for _, c in TUNING.choices(q_p, detected)]
    assert any(
        c.backend == "prefill" and c.prefill_evict_b is None for c in prefill_candidates
    )
    assert any(
        c.backend == "prefill" and c.prefill_evict_b is False
        for c in prefill_candidates
    )

    def _make_call(state, src_t, w_t, out_t):
        binding = state.bind(src_t, w_t, out=out_t)
        return PreparedCall(
            run=binding.run,
            output=out_t,
            produce=lambda: None,
            owners=(binding,),
        )

    plan_p = bf16_gemv.plan(q_p)
    out_p = torch.full((m_p, n_p), float("nan"), device=device, dtype=torch.bfloat16)
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path / "live_race_prefill",
    ) as session:
        result_p = session.prepare(
            (
                plan_p.request(
                    name="bf16-prefill-evict-race",
                    prepare_call=lambda state: _make_call(state, x_p, w_p, out_p),
                    benchmark_call=lambda state: _make_call(state, x_p, w_p, out_p),
                ),
            )
        )
        assert result_p.cache_hits == 0
        assert result_p.benchmarked_candidates == len(prefill_candidates)
        assert plan_p.selection.config in prefill_candidates
        bf16_gemv.mm(x_p, w_p, plan=plan_p, out=out_p)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_p).all()
        torch.testing.assert_close(out_p.float(), ref_p, atol=1.5, rtol=2e-2)

    # 2. Live autotune race for tc_gemv_dsmem on split_k=2.
    m_t, n_t, k_t = 8, 512, 2048
    x_t = torch.randn((m_t, k_t), device=device, dtype=torch.bfloat16)
    w_t = torch.randn((n_t, k_t), device=device, dtype=torch.bfloat16)
    ref_t = torch.matmul(x_t.float(), w_t.float().T)
    q_t = replace(bf16_gemv.query_from_call(x_t, w_t), autotune_effort="default")
    tc_candidates = [c for _, c in TUNING.choices(q_t, detected)]
    assert any(
        c.backend == "tc" and c.split_k == 2 and c.tc_gemv_dsmem is False
        for c in tc_candidates
    )
    assert any(
        c.backend == "tc" and c.split_k == 2 and c.tc_gemv_dsmem is True
        for c in tc_candidates
    )

    plan_t = bf16_gemv.plan(q_t)
    out_t = torch.full((m_t, n_t), float("nan"), device=device, dtype=torch.bfloat16)
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path / "live_race_tc",
    ) as session:
        result_t = session.prepare(
            (
                plan_t.request(
                    name="bf16-tc-dsmem-race",
                    prepare_call=lambda state: _make_call(state, x_t, w_t, out_t),
                    benchmark_call=lambda state: _make_call(state, x_t, w_t, out_t),
                ),
            )
        )
        assert result_t.cache_hits == 0
        assert result_t.benchmarked_candidates == len(tc_candidates)
        assert plan_t.selection.config in tc_candidates
        bf16_gemv.mm(x_t, w_t, plan=plan_t, out=out_t)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_t).all()
        torch.testing.assert_close(out_t.float(), ref_t, atol=1.0, rtol=2e-2)


def test_offline_compile_workers_match_live_prefill_evict_b_on_gpu(tmp_path):
    device = require_b12x()
    detected = detect_device(device)
    torch.manual_seed(3)
    m, n, k = 128, 2048, 5120  # 20 MiB: auto evict_b=True on SM121, False on SM120
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    ref = torch.matmul(x.float(), w.float().T)
    q = bf16_gemv.query_from_call(x, w)
    cfg = GemvConfig(
        backend="prefill",
        prefill_tile=(64, 64, 128, 4, 2),
        prefill_evict_b=None,
    )
    plan = bf16_gemv.plan(q, override=cfg)
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    expected_evict = detected.identity.compute_capability == (12, 1)

    with PreparationSession(
        device=device,
        autotune=False,
        compile_workers=2,
        cache_dir=tmp_path / "offline_workers_evict_b",
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="offline-worker-prefill-evict",
                    prepare_call=lambda state: state.prepare_call(x, w, out=out),
                ),
            )
        )
        state = require_prepared(plan, "gemm.bf16_gemv", x.device)
        assert state.launcher.evict_b is expected_evict
        bf16_gemv.mm(x, w, plan=plan, out=out)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), ref, atol=1.5, rtol=2e-2)
