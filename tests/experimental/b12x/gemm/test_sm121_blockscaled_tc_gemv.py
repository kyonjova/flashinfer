"""SM121 (GB10) blockscaled TC-GEMV default-path CUDA-graph GPU parity tests."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected_sk",
    [
        ("mxfp8", 17, 512, 4096, 2),
        ("mxfp8", 24, 1024, 4096, 1),
        ("mxfp8", 28, 2560, 5120, 1),
        ("mxfp8", 4, 8192, 1536, 4),
        ("mxfp8", 8, 4096, 6144, 4),
        ("mxfp8", 32, 4096, 4096, 2),
        ("nvfp4", 1, 5120, 5120, 1),
        ("nvfp4", 4, 4096, 4096, 1),
        ("nvfp4", 8, 6144, 4096, 1),
    ],
)
def test_sm121_blockscaled_tc_gemv_default_cuda_graph_parity(
    recipe, m, n, k, expected_sk
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(7100 + m * 17 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = make_workspace(source, weight, activation_mode=activation_mode, out=out)
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == expected_sk

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for step in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_sm121_mxfp8_tc_gemv_paired_k_and_m32_defaults() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_contiguous=True,
            autotune_effort="default",
        )

    def _check(
        m: int,
        n: int,
        k: int,
        exp_sk: int,
        exp_warps: int,
        exp_tile_n: int = 16,
    ) -> None:
        q = _q(m, n, k)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg == BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=exp_tile_n,
            tile_k=64,
            split_k=exp_sk,
            mma_warps=exp_warps,
            a16_backend="tc_gemv",
        )
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), sm121)}
        assert off == {cfg}

    # Even chunks_per_warp (pair_steps alignment) across K=512, 1536, 3072, 5120, 6144, 7168.
    _check(4, 16384, 512, 1, 4)
    _check(1, 1024, 1536, 1, 4)
    _check(1, 2048, 1536, 4, 4)
    _check(8, 8192, 1536, 4, 4)
    _check(24, 8192, 1536, 1, 4)
    _check(32, 8192, 1536, 1, 4)
    _check(4, 8192, 3072, 2, 4)
    _check(8, 8192, 5120, 2, 4)
    _check(1, 4096, 6144, 4, 4)
    _check(16, 4096, 6144, 4, 4)
    _check(8, 8192, 7168, 2, 4)
    # Sub-wave TP=4 shared-expert gate-up (N=1152, K=5120 -> tile_n=32, sk=1, warps=8),
    # narrow-N high-K decode (N in {1536, 1792}, K=5120 -> tile_n=16, sk=1, warps=8),
    # wide K=2048 sk=2 (N=5120, K=2048 -> warps=8), and short-K wide N>=8192 (K=1280 -> warps=8).
    _check(8, 1152, 5120, 1, 8, exp_tile_n=32)
    _check(8, 1536, 5120, 1, 8)
    _check(8, 1792, 5120, 1, 8)
    _check(8, 5120, 2048, 2, 8)
    _check(8, 8192, 1280, 1, 8)
    # Power-of-two multiples with chunks_per_split % 16 == 0 retain warps=8.
    _check(1, 4096, 4096, 4, 8)
    _check(8, 4096, 8192, 4, 8)
    _check(32, 4096, 4096, 2, 8)
    _check(32, 12288, 4096, 2, 8)
    _check(32, 2048, 4096, 1, 8)

    # Below N=2048 or K=1536 at M=32, or above M=32, SM121 stays on quantized.
    for m, n, k in (
        (32, 1024, 4096),
        (32, 4096, 1024),
        (33, 4096, 4096),
        (48, 4096, 4096),
    ):
        q = _q(m, n, k)
        assert TUNING.default_config(q, sm121) == BlockscaledConfig(mode="quantized")

    # SM120 defaults remain unchanged.
    q_sm120 = _q(4, 8192, 1536)
    assert TUNING.default_config(q_sm120, sm120) == BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=8,
        a16_backend="tc_gemv",
    )
    assert TUNING.default_config(_q(32, 8192, 4096), sm120) == BlockscaledConfig(
        mode="quantized"
    )


def test_sm121_nvfp4_tc_gemv_chunk_k_and_warp_defaults() -> None:
    """SM121 NVFP4 TC-GEMV selects tile_n=64 for non-1024 K / short K=1024 and warps=8 on chunk_k=64."""
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

    def _q(
        m: int,
        n: int,
        k: int,
        *,
        activation_mode: str = "a16",
        activation_scale_available: bool = False,
        workspace_nbytes: int | None = None,
    ) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="nvfp4",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            activation_mode=activation_mode,
            activation_scale_available=activation_scale_available,
            workspace_nbytes=workspace_nbytes,
            autotune_effort="default",
        )

    def _assert_contract(
        q: BlockscaledQuery, dev: DeviceIdentity | None, expected: BlockscaledConfig
    ) -> None:
        cfg = TUNING.default_config(q, dev)
        assert cfg == expected, (q, dev, cfg, expected)
        if dev is not None and dev.compute_capability in ((12, 0), (12, 1)):
            TUNING.validate_config(q, cfg, dev)
            TUNING.parameter_space(q, dev).validate(TUNING.config_payload(cfg))
            choices = {c for _, c in TUNING.choices(q, dev)}
            assert cfg in choices
            off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), dev)}
            assert off == {cfg}

    def _tc(tile_n: int, split_k: int, warps: int) -> BlockscaledConfig:
        return BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=tile_n,
            tile_k=64,
            split_k=split_k,
            mma_warps=warps,
            a16_backend="tc_gemv",
        )

    # Rule 1A: non-1024-multiple K (512..7680) uses tile_n=64 to keep chunk_k=256.
    for m, n, k, exp_sk in (
        (1, 1024, 1536, 2),
        (8, 2048, 1536, 2),
        (1, 4096, 1536, 1),
        (1, 1024, 2560, 2),
        (8, 2560, 2560, 2),
        (1, 3072, 2560, 1),
        (8, 4096, 2560, 1),
        (8, 8256, 2560, 1),
        (1, 16384, 2560, 1),
        (1, 24576, 2560, 1),
        (16, 24576, 2560, 1),
        (16, 32768, 2560, 1),
        (16, 65536, 2560, 1),
        (1, 4096, 512, 1),
        (8, 4096, 768, 1),
        (4, 4096, 1280, 1),
        (8, 4096, 1792, 1),
        (8, 1024, 3584, 2),
        (8, 4096, 3584, 1),
        (4, 4096, 6656, 1),
        (8, 4096, 7680, 1),
        # Short K=1024 wide-N (3072 <= N <= 16384, M <= 8).
        (1, 3072, 1024, 1),
        (8, 4096, 1024, 1),
        (8, 8192, 1024, 1),
        (8, 16384, 1024, 1),
    ):
        _assert_contract(_q(m, n, k), sm121, _tc(64, exp_sk, 4))

    # Auto mode with activation scale at M <= 8 inherits the same SM121 TC-GEMV defaults.
    _assert_contract(
        _q(4, 4096, 2560, activation_mode="auto", activation_scale_available=True),
        sm121,
        _tc(64, 1, 4),
    )

    # Zero caller workspace falls back to split_k=1 and still selects tile_n=64 for K >= 1536.
    _assert_contract(_q(4, 1536, 2560, workspace_nbytes=0), sm121, _tc(64, 1, 4))
    _assert_contract(_q(8, 2560, 2560, workspace_nbytes=0), sm121, _tc(64, 1, 4))
    # Short K < 1536 with N < 3072 stays on tile_n=16 even under zero workspace.
    _assert_contract(_q(4, 1024, 512, workspace_nbytes=0), sm121, _tc(16, 1, 4))

    # Rule 1B: narrow-N / K=1280 chunk_k=64 fallback uses mma_warps=8 for M <= 16.
    for m, n, k, exp_sk in (
        (1, 256, 1280, 2),
        (8, 640, 1280, 2),
        (1, 256, 1536, 2),
        (16, 512, 1536, 2),
        (1, 128, 2560, 2),
        (8, 320, 2560, 2),
        (12, 512, 2560, 2),
        (16, 640, 2560, 2),
        (8, 640, 3584, 2),
        (1, 1024, 1280, 1),
        (8, 2048, 1280, 1),
    ):
        _assert_contract(_q(m, n, k), sm121, _tc(16, exp_sk, 8))

    # Negative boundaries on SM121 remain unchanged.
    _assert_contract(_q(1, 1024, 512), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 2048, 512), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 2048, 1024), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 24576, 1024), sm121, _tc(32, 1, 4))
    _assert_contract(_q(1, 4096, 4096), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 5120, 5120), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 24576, 4096), sm121, _tc(32, 1, 8))
    _assert_contract(_q(1, 151936, 2560), sm121, _tc(32, 1, 4))
    _assert_contract(_q(17, 640, 2560), sm121, _tc(16, 2, 4))
    _assert_contract(_q(32, 640, 2560), sm121, _tc(16, 2, 4))
    _assert_contract(_q(8, 4096, 1408), sm121, _tc(16, 1, 4))

    # SM120, SM103, and device=None defaults remain unchanged.
    _assert_contract(_q(1, 4096, 2560), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 8256, 2560), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 4096, 1024), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 640, 2560), sm120, _tc(16, 2, 4))
    _assert_contract(_q(1, 2048, 1280), sm120, _tc(16, 1, 4))
    _assert_contract(_q(1, 24576, 2560), sm120, _tc(64, 1, 4))
    assert TUNING.default_config(_q(4, 4096, 2560), sm103) == BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=128, tile_k=64, split_k=4
    )
    assert TUNING.default_config(_q(4, 4096, 2560), None) == BlockscaledConfig(
        mode="a16", tile_n=64, tile_k=64, split_k=1
    )

    # Fast parameter-space validation across a wide SM121/SM120 grid.
    for dev in (sm121, sm120):
        for m in (1, 4, 8, 12, 16, 17, 24, 32, 48, 64):
            for n in (256, 512, 640, 1024, 1536, 2048, 3072, 4096, 8256, 24576, 65536):
                if m > 32 and n < 1024:
                    continue
                for k in (512, 1024, 1280, 1536, 2048, 2560, 3584, 4096, 5120, 7680):
                    for ws in (None, 0):
                        q = _q(m, n, k, workspace_nbytes=ws)
                        cfg = TUNING.default_config(q, dev)
                        TUNING.validate_config(q, cfg, dev)
                        TUNING.parameter_space(q, dev).validate(
                            TUNING.config_payload(cfg)
                        )


def test_sm121_mxfp8_tc_gemv_small_n_split_k1_defaults() -> None:
    """SM121 MXFP8 TC-GEMV keeps split_k=1 on small-N K=2048 and unpaired-v4 K in {2560, 3584}."""
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_contiguous=True,
            autotune_effort="default",
        )

    def _check(
        q: BlockscaledQuery,
        dev: DeviceIdentity,
        exp_sk: int,
        exp_warps: int,
        exp_tile_n: int = 16,
    ) -> None:
        cfg = TUNING.default_config(q, dev)
        TUNING.validate_config(q, cfg, dev)
        assert cfg == BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=exp_tile_n,
            tile_k=64,
            split_k=exp_sk,
            mma_warps=exp_warps,
            a16_backend="tc_gemv",
        )
        choices = {c for _, c in TUNING.choices(q, dev)}
        assert cfg in choices
        off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), dev)}
        assert off == {cfg}

    # K=2048, N <= 2048, M <= 16: split_k=1 retains warps=8 without split-K overhead.
    for m in (1, 8, 16):
        for n in (1024, 1536, 2048):
            _check(_q(m, n, 2048), sm121, 1, 8)

    # K in {2560, 3584}, N <= 3072, M <= 16: split_k=1 preserves even v8 pairs on 4 warps.
    for k in (2560, 3584):
        for m in (1, 8, 16):
            for n in (1024, 1536, 2048, 2560, 3072):
                _check(_q(m, n, k), sm121, 1, 4)

    # Sub-wave 1024 <= N < 1536 high-K selects tile_n=32, split_k=1, warps=8;
    # N >= 2048 high-K and non-16-chunk boundaries retain split_k=2 / split_k=4.
    _check(_q(8, 2560, 2048), sm121, 2, 4)
    _check(_q(8, 3072, 2048), sm121, 2, 4)
    _check(_q(8, 4096, 2048), sm121, 2, 8)
    _check(_q(8, 4096, 2560), sm121, 2, 4)
    _check(_q(24, 4096, 2560), sm121, 2, 4)
    _check(_q(32, 4096, 2560), sm121, 2, 4)
    _check(_q(8, 4096, 3584), sm121, 2, 4)
    _check(_q(8, 1024, 3072), sm121, 2, 4)
    _check(_q(8, 1024, 4096), sm121, 1, 8, exp_tile_n=32)
    _check(_q(8, 1024, 5120), sm121, 1, 8, exp_tile_n=32)
    _check(_q(8, 2048, 4096), sm121, 4, 8)
    _check(_q(8, 2048, 5120), sm121, 2, 4)

    # SM120 and device=None remain unchanged.
    _check(_q(8, 1024, 2048), sm120, 1, 8)
    _check(_q(8, 1024, 2560), sm120, 1, 8)
    assert TUNING.default_config(_q(8, 1024, 2560), None) == BlockscaledConfig(
        mode="quantized"
    )


@pytest.mark.parametrize(
    "recipe,m,n,k,ws_zero,exp_tn,exp_sk,exp_warps",
    [
        ("nvfp4", 4, 2048, 2560, False, 64, 2, 4),
        ("nvfp4", 8, 4096, 2560, False, 64, 1, 4),
        ("nvfp4", 16, 24576, 2560, False, 64, 1, 4),
        ("nvfp4", 4, 4096, 1024, False, 64, 1, 4),
        ("nvfp4", 4, 1536, 2560, True, 64, 1, 4),
        ("nvfp4", 8, 640, 2560, False, 16, 2, 8),
        ("nvfp4", 4, 2048, 1280, False, 16, 1, 8),
        ("mxfp8", 8, 1024, 2048, False, 16, 1, 8),
        ("mxfp8", 16, 2048, 2560, False, 16, 1, 4),
        ("mxfp8", 4, 1536, 3584, False, 16, 1, 4),
    ],
)
def test_sm121_blockscaled_tc_gemv_tuned_defaults_cuda_graph_parity(
    recipe, m, n, k, ws_zero, exp_tn, exp_sk, exp_warps
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(8300 + m * 31 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = (
        torch.empty(0, device=device, dtype=torch.uint8)
        if ws_zero
        else make_workspace(source, weight, activation_mode=activation_mode, out=out)
    )
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == exp_tn
        assert cfg.split_k == exp_sk
        assert cfg.mma_warps == exp_warps

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 tuned blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for _ in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_mxfp8_tc_gemv_swiglu_workspace_accounting_deducts_activation_staging() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._mxfp8_tc_gemv import mxfp8_tc_gemv_workspace_bytes
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledQuery,
        TUNING,
        mxfp8_a16_tc_gemv_splits,
    )
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    # Exact #348 geometry: split_k=4 needs 263,168 B plus 24,576 B SwiGLU staging = 287,744 B.
    split4_bytes = mxfp8_tc_gemv_workspace_bytes(8, 2048, 4, 16)
    activation_bytes = ((8 * 1536 * 2 + 255) // 256) * 256
    assert split4_bytes == 263168
    assert activation_bytes == 24576

    base = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=1536,
        padded_in_features=1536,
        out_features=2048,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        workspace_form="provided",
        workspace_nbytes=split4_bytes,
        autotune_effort="off",
    )

    # At workspace_nbytes=263,168, split_k=4 cannot fit alongside SwiGLU staging.
    assert 4 not in mxfp8_a16_tc_gemv_splits(base, 16, device=sm121)
    assert 4 not in mxfp8_a16_tc_gemv_splits(base, 16, device=sm120)
    for effort in ("off", "default", "audit"):
        q = replace(base, autotune_effort=effort)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == 1
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        assert all(c.split_k != 4 for c in choices if c.a16_backend == "tc_gemv")
        if effort == "off":
            assert choices == {cfg}

    # One byte short of activation_bytes + split4_bytes still excludes split_k=4.
    q_short = replace(base, workspace_nbytes=activation_bytes + split4_bytes - 1)
    assert TUNING.default_config(q_short, sm121).split_k == 1
    TUNING.validate_config(q_short, TUNING.default_config(q_short, sm121), sm121)

    # Exact combined budget admits split_k=4 cleanly.
    q_exact = replace(base, workspace_nbytes=activation_bytes + split4_bytes)
    cfg_exact = TUNING.default_config(q_exact, sm121)
    TUNING.validate_config(q_exact, cfg_exact, sm121)
    assert cfg_exact.split_k == 4
    assert cfg_exact in {c for _, c in TUNING.choices(q_exact, sm121)}

    # Identity activation (0 B staging) retains split_k=4 at workspace_nbytes=263,168.
    q_ident = replace(base, source_activation="identity")
    cfg_ident = TUNING.default_config(q_ident, sm121)
    TUNING.validate_config(q_ident, cfg_ident, sm121)
    assert cfg_ident.split_k == 4


def test_sm121_mxfp8_tc_gemv_swiglu_provided_workspace_cuda_graph_parity() -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(34801)
    m, n, k = 8, 2048, 1536
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn(m, 2 * k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.full((263168,), 255, device=device, dtype=torch.uint8)

    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == 1

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 mxfp8 tc_gemv swiglu tight workspace"):
            with torch.cuda.graph(graph):
                blockscaled.mm(
                    source,
                    weight,
                    out=out,
                    workspace=ws,
                    plan=plan,
                )
            try:
                for _ in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    gate, up = source[:, :k].float(), source[:, k:].float()
                    silu = (gate * torch.sigmoid(gate)).to(torch.bfloat16).float()
                    act = (silu * up).to(torch.bfloat16).float()
                    ref = act @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_sm121_mxfp8_tc_gemv_warps2_candidates_and_evict_v4_tail_loads() -> None:
    """SM121 tile_n=16 retains warps=8 candidates, exposes warps=2 when chunks_per_split%8==4, and uses evict-first v4 loads."""
    import inspect

    from b12x.gemm.blockscaled import _mxfp8_tc_gemv
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc_gemv
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    def _tc_choices(q: BlockscaledQuery, dev: DeviceIdentity) -> set[tuple[int, int]]:
        return {
            (cfg.split_k, cfg.mma_warps)
            for _, cfg in TUNING.choices(q, dev)
            if cfg.mode == "a16" and cfg.a16_backend == "tc_gemv" and cfg.tile_n == 16
        }

    # K=5120 (80 chunks): SM121 retains sk=2 warps=8 and warps=4, sk=1 warps=8,
    # and exposes sk=4 warps=2 (chunks_per_split=20, % 4 == 0 and % 8 != 0).
    for n in (1152, 1792):
        q_5120 = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=8,
            in_features=5120,
            padded_in_features=5120,
            out_features=n,
            source_contiguous=True,
        )
        choices_121 = _tc_choices(q_5120, sm121)
        assert (2, 8) in choices_121
        assert (2, 4) in choices_121
        assert (1, 8) in choices_121
        assert (4, 2) in choices_121
        assert (2, 8) in _tc_choices(q_5120, sm120)

    # K=1280 (20 chunks): sk=1 gives chunks_per_split=20 (% 4 == 0, % 8 != 0),
    # so SM121 includes warps=2, warps=4, and warps=8 (eff_w8=5 -> cpw=4 even).
    q_1280 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=1280,
        padded_in_features=1280,
        out_features=8192,
        source_contiguous=True,
    )
    choices_1280 = _tc_choices(q_1280, sm121)
    assert (1, 2) in choices_1280
    assert (1, 4) in choices_1280
    assert (1, 8) in choices_1280
    assert (1, 2) not in _tc_choices(q_1280, sm120)
    assert (1, 8) not in _tc_choices(q_1280, sm120)

    # K=1536 (24 chunks): SM121 retains warps=8 alongside warps=4.
    q_1536 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=1536,
        padded_in_features=1536,
        out_features=25600,
        source_contiguous=True,
    )
    assert (1, 8) in _tc_choices(q_1536, sm121)
    assert (1, 4) in _tc_choices(q_1536, sm121)

    # Tail and tile_n=32 loads use non-side-effecting evict-first v4 intrinsics.
    v4_ro_src = inspect.getsource(_mxfp8_tc_gemv._ld_global_nc_evict_v4_u32_ro)
    assert "ld.global.nc.L1::evict_first.v4.u32" in v4_ro_src
    assert "has_side_effects=False" in v4_ro_src
    assert "ld_global_cs_v4_u32" not in inspect.getsource(_mxfp8_tc_gemv)
    assert "ld_global_cs_v4_u32" not in inspect.getsource(wo_tc_gemv)


def test_mxfp8_tc_gemv_alignment_validation_and_decode_parity() -> None:
    """Validate weight/output alignment guards and pipelined/vectorized epilogue parity."""
    from b12x.gemm.blockscaled._a16 import scale_storage
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        compile_mxfp8_tc_gemv,
        compile_mxfp8_tc_gemv_rope,
        mxfp8_tc_gemv_flags_bytes,
        mxfp8_tc_gemv_partials_bytes,
    )

    device = require_b12x()
    ordinal = int(device.index or 0)

    # Alignment validation at the launch boundary for paired 256-bit weights and 128-bit outputs.
    n_al, k_al = 64, 512
    fn_al = compile_mxfp8_tc_gemv(
        ordinal, n_al, k_al, k_al, 8, 1, 2, 16, use_pdl=False, use_dsmem=False
    )
    weight_al, decoded_al, _ = make_weight("mxfp8", n_al, k_al)
    scales_al = scale_storage(weight_al.weight.scale_mma, n_al, k_al, 32)
    x_al = torch.randn(4, k_al, device=device, dtype=torch.bfloat16) * 0.25
    out_al = torch.empty((4, n_al), device=device, dtype=torch.bfloat16)

    w_backing = torch.empty(n_al * k_al + 16, device=device, dtype=torch.uint8)
    w_misaligned = w_backing[16:].view(n_al, k_al).view(torch.float8_e4m3fn)
    assert w_misaligned.data_ptr() % 32 == 16
    with pytest.raises(ValueError, match="32-byte-aligned weight storage"):
        fn_al(x_al, w_misaligned, scales_al, out_al, None, None, None)

    o_backing = torch.empty(4 * n_al + 1, device=device, dtype=torch.bfloat16)
    o_misaligned = o_backing[1:].view(4, n_al)
    assert o_misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned output storage"):
        fn_al(x_al, weight_al.weight.values, scales_al, o_misaligned, None, None, None)

    # Scalar output fallback when n % 8 != 0 handles non-16B-aligned row strides.
    n_odd = 20
    fn_odd = compile_mxfp8_tc_gemv(
        ordinal, n_odd, k_al, k_al, 8, 1, 2, 16, use_pdl=False, use_dsmem=False
    )
    weight_odd, decoded_odd, _ = make_weight("mxfp8", n_odd, k_al)
    scales_odd = scale_storage(weight_odd.weight.scale_mma, n_odd, k_al, 32)
    o_odd = torch.empty((4, n_odd), device=device, dtype=torch.bfloat16)
    fn_odd(x_al, weight_odd.weight.values, scales_odd, o_odd, None, None, None)
    torch.cuda.synchronize()
    assert_close(o_odd, x_al.float() @ decoded_odd.T)

    # Parity across representative decode shapes covering pipelined psteps, half-SMEM reduction,
    # vectorized STG.128, tail loops (K=576/640), DSMEM and non-DSMEM split-K, and M=1,4,7,8,16.
    cases = [
        (1792, 5120, 5120, 2, 4, False),
        (1792, 5120, 5120, 1, 8, False),
        (8192, 1280, 1280, 1, 2, False),
        (8192, 1280, 1280, 1, 4, False),
        (5120, 2048, 2048, 1, 8, False),
        (5120, 2048, 2048, 2, 8, True),
        (1152, 5120, 5120, 2, 4, True),
        (5120, 576, 640, 1, 4, False),
    ]
    for idx, (n, in_f, pad_k, sk, warps, use_dsmem) in enumerate(cases):
        torch.manual_seed(9100 + idx * 31)
        weight, decoded, _ = make_weight("mxfp8", n, pad_k)
        scales = scale_storage(weight.weight.scale_mma, n, pad_k, 32)
        for m in (1, 4, 7, 8, 16):
            if m == 16 and (use_dsmem or n > 5120):
                continue
            fn = compile_mxfp8_tc_gemv(
                ordinal,
                n,
                in_f,
                pad_k,
                m,
                sk,
                warps,
                16,
                use_pdl=False,
                use_dsmem=use_dsmem,
            )
            src = torch.randn(m, in_f, device=device, dtype=torch.bfloat16) * 0.25
            out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
            sc = fl = None
            if sk > 1 and not use_dsmem:
                sc = torch.empty(
                    mxfp8_tc_gemv_partials_bytes(m, n, sk, 16) // 4,
                    device=device,
                    dtype=torch.float32,
                )
                fl = torch.zeros(
                    mxfp8_tc_gemv_flags_bytes(n, sk, 16) // 4,
                    device=device,
                    dtype=torch.uint32,
                )
            fn(src, weight.weight.values, scales, out, sc, fl, None)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            ref = src.float() @ decoded[:, :in_f].T
            assert_close(out, ref)

    # Fused Q-RoPE epilogue parity with vectorized STG.128 output store.
    n_rope, k_rope = 1024, 1280
    torch.manual_seed(9300)
    w_rope, d_rope, _ = make_weight("mxfp8", n_rope, k_rope)
    s_rope = scale_storage(w_rope.weight.scale_mma, n_rope, k_rope, 32)
    for m in (1, 7, 8):
        src = torch.randn(m, k_rope, device=device, dtype=torch.bfloat16) * 0.25
        angles = torch.randn(m, 32, device=device, dtype=torch.float32) * 0.5
        cs = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
        out = torch.empty((m, n_rope), device=device, dtype=torch.bfloat16)
        fn_rope = compile_mxfp8_tc_gemv_rope(
            ordinal,
            n_rope,
            k_rope,
            k_rope,
            m,
            1,
            2,
            16,
            head_dim=128,
            rope_dim=64,
            use_pdl=False,
            use_dsmem=False,
        )
        fn_rope(src, w_rope.weight.values, s_rope, out, cs, None, None, None)
        torch.cuda.synchronize()
        raw_ref = (src.float() @ d_rope.T).view(m, n_rope // 128, 128)
        nope = raw_ref[..., :64]
        r_ev = raw_ref[..., 64::2]
        r_od = raw_ref[..., 65::2]
        c_v = cs[:, None, :32]
        s_v = cs[:, None, 32:]
        rot = torch.empty_like(raw_ref[..., 64:])
        rot[..., 0::2] = r_ev * c_v - r_od * s_v
        rot[..., 1::2] = r_od * c_v + r_ev * s_v
        ref_rope = torch.cat([nope, rot], dim=-1).view(m, n_rope)
        assert_close(out, ref_rope)


def test_sm121_mxfp8_tc_gemv_exposes_non_dsmem_and_dsmem_splitk_candidates() -> None:
    """SM121 MXFP8 TC-GEMV exposes both non-DSMEM and DSMEM split-K candidates."""
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    for n in (1152, 1792):
        q = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=8,
            in_features=5120,
            padded_in_features=5120,
            out_features=n,
            source_contiguous=True,
        )
        default_cfg = TUNING.default_config(q, sm121)
        def_set = {c for _, c in TUNING.choices(q, sm121)}
        aud_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), sm121)
        }
        assert default_cfg in def_set
        assert def_set <= aud_set
        for sk in (2, 4):
            assert any(
                c.a16_backend == "tc_gemv"
                and c.tile_n == 16
                and c.split_k == sk
                and c.tc_gemv_dsmem is False
                for c in def_set
            )
            assert any(
                c.a16_backend == "tc_gemv"
                and c.tile_n == 16
                and c.split_k == sk
                and c.tc_gemv_dsmem is None
                for c in def_set
            )
            assert any(
                c.a16_backend == "tc_gemv"
                and c.tile_n == 16
                and c.split_k == sk
                and c.tc_gemv_dsmem is True
                for c in aud_set
            )
        assert all(
            c.tc_gemv_dsmem is None
            for c in def_set
            if c.a16_backend == "tc_gemv" and c.split_k == 1
        )
        # SM120 does not expand tc_gemv_dsmem candidates.
        sm120_set = {c for _, c in TUNING.choices(q, sm120)}
        assert all(c.tc_gemv_dsmem is None for c in sm120_set)

        # Reject invalid tc_gemv_dsmem combinations.
        for bad in (
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=8,
                a16_backend="tc_gemv",
                tc_gemv_dsmem=False,
            ),
            BlockscaledConfig(mode="quantized", tc_gemv_dsmem=False),
        ):
            with pytest.raises(ValueError):
                TUNING.validate_config(q, bad, sm121)


def test_sm121_mxfp8_tc_gemv_non_dsmem_splitk_override_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Materializing tc_gemv_dsmem=False compiles and runs non-DSMEM split-K on GPU."""
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import mxfp8_tc_gemv_workspace_bytes
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig

    device = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    torch.manual_seed(9600)
    m, n, k = 8, 1152, 5120
    weight, decoded, _ = make_weight("mxfp8", n, k)
    src = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, 2, 16), device=device, dtype=torch.uint8
    )
    override = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=2,
        mma_warps=4,
        a16_backend="tc_gemv",
        tc_gemv_dsmem=False,
    )
    with prepared_execution(
        src, weight, activation_mode="a16", out=out, workspace=ws, config=override
    ) as (_, plan):
        state = plan.prepared.state
        assert getattr(state.programs["gemm"], "use_dsmem", True) is False
        blockscaled.mm(src, weight, out=out, workspace=ws, plan=plan)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        assert_close(out, src.float() @ decoded.T)


def test_mxfp8_tc_gemv_dynamic_smem_helper_matches_kernels() -> None:
    """Shared dynamic SMEM helper matches MXFP8 and WO-A kernel allocations."""
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        MXFP8MultiRowTCGemvKernel,
        mxfp8_tc_gemv_dynamic_smem_bytes,
    )
    from b12x.gemm.wo_projection._tc_gemv import GroupedWoaTCGemvKernel

    assert mxfp8_tc_gemv_dynamic_smem_bytes(8, 8, 1) == 2048
    assert mxfp8_tc_gemv_dynamic_smem_bytes(8, 16, 1) == 8192
    assert mxfp8_tc_gemv_dynamic_smem_bytes(4, 8, 1) == 1024
    assert mxfp8_tc_gemv_dynamic_smem_bytes(4, 8, 2) == 4096

    for warps in (2, 4, 8):
        for max_rows in (1, 8, 16):
            max_m_tiles = (max_rows + 7) // 8
            for n_per_cta in (16, 32):
                n_tiles = n_per_cta // 16
                kern = MXFP8MultiRowTCGemvKernel(
                    n=256,
                    in_features=1024,
                    padded_k=1024,
                    max_m_tiles=max_m_tiles,
                    split_k=1,
                    warps=warps,
                    n_per_cta=n_per_cta,
                )
                assert kern.dynamic_smem_bytes == mxfp8_tc_gemv_dynamic_smem_bytes(
                    warps, max_rows, n_tiles
                )
            woa = GroupedWoaTCGemvKernel(
                groups=2,
                rank=64,
                group_width=1024,
                max_m_tiles=max_m_tiles,
                split_k=1,
                warps=warps,
            )
            assert woa.dynamic_smem_bytes == mxfp8_tc_gemv_dynamic_smem_bytes(
                warps, max_rows, 1
            )


def test_mxfp8_tc_gemv_single_wave_dsmem_validation_uses_actual_smem_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-wave DSMEM validation queries actual kernel dynamic SMEM for M<=8 and M=16."""
    from b12x._lib.utils import dsmem as dsmem_mod
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as bs_tc
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    device = require_b12x()
    ordinal = int(device.index or 0)
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    active_sms = dsmem_mod.get_active_sm_count(ordinal)
    n_blocks = active_sms // 2 + 1
    n_cols = n_blocks * 16

    observed: list[tuple[str, int, int, bool]] = []
    real_validate = dsmem_mod.validate_launcher_dsmem_cluster

    def _spy_validate(launcher, **kwargs):
        ok = real_validate(launcher, **kwargs)
        observed.append(
            (
                kwargs["dynamic_smem_bytes"],
                getattr(launcher, "dynamic_smem_bytes", -1),
                kwargs["grid_x"],
                ok,
            )
        )
        return ok

    monkeypatch.setattr(bs_tc, "validate_launcher_dsmem_cluster", _spy_validate)
    monkeypatch.setattr(wo_tc, "validate_launcher_dsmem_cluster", _spy_validate)

    for max_rows, expected_smem in ((8, 2048), (16, 8192)):
        observed.clear()
        fn = bs_tc.compile_mxfp8_tc_gemv(
            ordinal, n_cols, 2048, 2048, max_rows, 2, 8, 16, use_pdl=False
        )
        assert fn.use_dsmem is True
        assert fn.dynamic_smem_bytes == expected_smem
        assert observed == [(expected_smem, expected_smem, n_blocks, True)]

        observed.clear()
        fn_rope = bs_tc.compile_mxfp8_tc_gemv_rope(
            ordinal,
            max(128, ((n_cols + 127) // 128) * 128),
            2048,
            2048,
            max_rows,
            2,
            8,
            16,
            head_dim=128,
            rope_dim=64,
            use_pdl=False,
        )
        assert fn_rope.dynamic_smem_bytes == expected_smem
        if fn_rope.use_dsmem:
            assert observed and observed[-1][0] == expected_smem
            assert observed[-1][1] == expected_smem

        observed.clear()
        fn_woa = wo_tc.compile_grouped_woa_tc_gemv(
            ordinal,
            1,
            n_cols,
            4096,
            max_rows,
            2,
            8,
            fuse_inv_rope=True,
            use_pdl=False,
        )
        assert fn_woa.use_dsmem is True
        assert fn_woa.dynamic_smem_bytes == expected_smem
        assert observed == [(expected_smem, expected_smem, n_blocks, True)]


def test_sm121_audit_dsmem_true_sm_count_gating_and_candidate_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit DSMEM True candidates respect sm_count >= split_k and occupancy failures raise CandidateResourceIneligibleError."""
    from types import SimpleNamespace

    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as bs_tc
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.preparation import DeviceIdentity
    from b12x.preparation.types import CandidateResourceIneligibleError

    q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=1152,
        source_contiguous=True,
        autotune_effort="audit",
    )
    sm121_2sm = DeviceIdentity("nvidia", (12, 1), 2, "Synthetic SM121 2SM")
    choices_2sm = {c for _, c in TUNING.choices(q, sm121_2sm)}
    assert any(
        c.a16_backend == "tc_gemv" and c.split_k == 2 and c.tc_gemv_dsmem is True
        for c in choices_2sm
    )
    assert not any(
        c.a16_backend == "tc_gemv" and c.split_k == 4 and c.tc_gemv_dsmem is True
        for c in choices_2sm
    )
    sm121_1sm = DeviceIdentity("nvidia", (12, 1), 1, "Synthetic SM121 1SM")
    choices_1sm = {c for _, c in TUNING.choices(q, sm121_1sm)}
    assert not any(
        c.a16_backend == "tc_gemv" and c.tc_gemv_dsmem is True for c in choices_1sm
    )

    dummy = SimpleNamespace(use_dsmem=True, dynamic_smem_bytes=2048)
    monkeypatch.setattr(bs_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: True)
    monkeypatch.setattr(wo_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        bs_tc, "_compile_mxfp8_tc_gemv_cached", lambda *_a, **_kw: dummy
    )
    monkeypatch.setattr(
        bs_tc, "_compile_mxfp8_tc_gemv_rope_cached", lambda *_a, **_kw: dummy
    )
    monkeypatch.setattr(
        wo_tc, "_compile_grouped_woa_tc_gemv_cached", lambda *_a, **_kw: dummy
    )
    monkeypatch.setattr(
        bs_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        wo_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )

    with pytest.raises(CandidateResourceIneligibleError, match="cannot launch"):
        bs_tc.compile_mxfp8_tc_gemv(
            0, 1152, 5120, 5120, 8, 4, 4, 16, use_pdl=False, use_dsmem=True
        )
    with pytest.raises(CandidateResourceIneligibleError, match="cannot launch"):
        bs_tc.compile_mxfp8_tc_gemv_rope(
            0,
            1024,
            5120,
            5120,
            8,
            4,
            4,
            16,
            head_dim=128,
            rope_dim=64,
            use_pdl=False,
            use_dsmem=True,
        )
    with pytest.raises(CandidateResourceIneligibleError, match="cannot launch"):
        wo_tc.compile_grouped_woa_tc_gemv(
            0, 2, 1024, 4096, 8, 4, 4, use_pdl=False, use_dsmem=True
        )
