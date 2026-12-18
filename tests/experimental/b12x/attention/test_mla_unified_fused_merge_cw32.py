"""Unit and SM120/SM121 CUDA tests for UnifiedDecodeKernel fused merge, BI=32 (cw32)
split-KV wave balancing, and FP32 dual-output BF16 TC-GEMV.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.mla import kernel as mla_kernel
from b12x.attention._shared.mla.smem import SM120_SMEM_CARVEOUT_BYTES, make_smem_layout
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)
from b12x.gemm import bf16_gemv


def _is_sm12x_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


sm12x_required = pytest.mark.skipif(
    not _is_sm12x_cuda(), reason="requires SM120/SM121 Blackwell CUDA device"
)


def _dummy_workspace(
    *,
    rows: int,
    heads: int = 16,
    max_chunks: int = 54,
    device: torch.device | str = "cpu",
) -> SimpleNamespace:
    return SimpleNamespace(
        max_chunks_per_row=max_chunks,
        num_chunks_value=max_chunks,
        tmp_output=torch.empty(
            (rows, heads, max_chunks, 512), dtype=torch.bfloat16, device=device
        ),
        tmp_lse=torch.empty(
            (rows, heads, max_chunks), dtype=torch.float32, device=device
        ),
        output_buffer=torch.empty(
            (rows, heads, 512), dtype=torch.bfloat16, device=device
        ),
        final_lse=torch.empty((rows, heads), dtype=torch.float32, device=device),
        num_chunks_ptr=torch.tensor([max_chunks], dtype=torch.int32, device=device),
    )


def _dsv41_bf16_traits():
    return make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )


def test_cw32_smem_budgets_fit_sm12x_carveout() -> None:
    t_cw64 = _dsv41_bf16_traits()
    t_cw32_2b = replace(t_cw64, bi=32, kv_bufs=2)
    t_cw32_1b = replace(t_cw64, bi=32, kv_bufs=1)
    l64 = make_smem_layout(t_cw64)
    l32_2b = make_smem_layout(t_cw32_2b)
    l32_1b = make_smem_layout(t_cw32_1b)

    assert l64.total_bytes <= SM120_SMEM_CARVEOUT_BYTES
    assert l32_2b.total_bytes < 64 * 1024
    assert l32_1b.total_bytes * 2 <= SM120_SMEM_CARVEOUT_BYTES
    # S7 coalesced staging reuses kv_fp8_addr (16 heads * 512 * 2 B = 16 KiB).
    assert l32_1b.kv_fp8_buf_bytes >= 16 * 512 * 2


def test_48sm_cw32_and_fused_merge_launch_planning() -> None:
    traits = _dsv41_bf16_traits()
    swa_cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    idx_cache = torch.empty((8, 64 * 288), dtype=torch.uint8)

    def plan_dual(rows: int, sm_count: int = 48):
        q = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
        si = torch.zeros((rows, 128), dtype=torch.int32)
        ii = torch.zeros((rows, 512), dtype=torch.int32)
        ws = _dummy_workspace(rows=rows, heads=16, max_chunks=54)
        return mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            indexed_k_cache=idx_cache,
            indexed_indices=ii,
            indexed_page_size=64,
            workspace=ws,
            swa_page_size=64,
            sm_count=sm_count,
            v41_compute_mode="bf16",
            traits_override=traits,
        )

    # M=1,2 on 48 SMs: cw32 doubles splits (20 chunks) to halve per-CTA KV work.
    for rows in (1, 2):
        launch = plan_dual(rows, sm_count=48)
        assert launch.cand_window == 32
        assert launch.num_chunks == 20
        assert launch.num_splits == 20
        assert launch.unified_fused_merge is False

    # M=4 on 48 SMs: cw64 already fills 40/48 SMs at 1 chunk/CTA.
    l4 = plan_dual(4, sm_count=48)
    assert l4.cand_window == 64
    assert l4.num_splits == 10
    assert l4.unified_fused_merge is False

    # M=5..8 on 48 SMs: cw32 fills idle SMs in 1 wave instead of collapsing to S=5.
    expected_cw32 = {5: 9, 6: 8, 7: 6, 8: 6}
    for rows, exp_splits in expected_cw32.items():
        launch = plan_dual(rows, sm_count=48)
        assert launch.cand_window == 32
        assert launch.kv_bufs == 2
        assert launch.num_chunks == 20
        assert launch.num_splits == exp_splits
        assert launch.balanced_splits is True
        assert rows * launch.num_splits <= 48
        assert launch.unified_fused_merge is False

    # M=9..12 on 48 SMs: cw64 with S=4..5 keeps parallel merge on small-SM GPUs (<= 64 SMs).
    for rows in (9, 10, 12):
        launch = plan_dual(rows, sm_count=48)
        assert launch.cand_window == 64
        assert 2 <= launch.num_splits <= 5
        assert launch.unified_fused_merge is False

    # SWA-only (2 cw64 chunks, S=2) at M=4..8 on 48 SMs keeps parallel merge by default,
    # while explicit fused_merge=True opt-in remains supported on any SM count.
    for rows in (4, 5, 6, 7, 8):
        q = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
        si = torch.zeros((rows, 128), dtype=torch.int32)
        ws = _dummy_workspace(rows=rows, heads=16, max_chunks=16)
        launch_swa = mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="bf16",
            traits_override=traits,
        )
        assert launch_swa.cand_window == 64
        assert launch_swa.num_splits == 2
        assert launch_swa.unified_fused_merge is False

        launch_swa_optin = mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="bf16",
            traits_override=traits,
            fused_merge=True,
        )
        assert launch_swa_optin.cand_window == 64
        assert launch_swa_optin.num_splits == 2
        assert launch_swa_optin.unified_fused_merge is True

    # Default policy keeps fused merge off across all SM counts (including > 64 SMs).
    launch_large_sm = plan_dual(40, sm_count=188)
    assert launch_large_sm.cand_window == 64
    assert 2 <= launch_large_sm.num_splits <= 5
    assert launch_large_sm.unified_fused_merge is False

    # SWA-only S=2 on > 64 SMs keeps parallel merge by default; explicit opt-in works.
    q4 = torch.empty((4, 16, 512), dtype=torch.bfloat16)
    si4 = torch.zeros((4, 128), dtype=torch.int32)
    ws4 = _dummy_workspace(rows=4, heads=16, max_chunks=16)
    launch_swa_large = mla_kernel.prepare_unified_decode_launch(
        q_all=q4,
        q_alignment=16,
        swa_k_cache=swa_cache,
        swa_indices=si4,
        workspace=ws4,
        swa_page_size=64,
        sm_count=188,
        v41_compute_mode="bf16",
        traits_override=traits,
    )
    assert launch_swa_large.cand_window == 64
    assert launch_swa_large.num_splits == 2
    assert launch_swa_large.unified_fused_merge is False

    for sm_val in (None, 34, 48, 64, 65, 188):
        assert (
            mla_kernel.should_use_unified_fused_merge(
                model_type=int(mla_kernel.ModelType.DSV41),
                num_splits=2,
                direct_output=False,
                return_lse=False,
                sm_count=sm_val,
            )
            is False
        )


def test_unified_fused_merge_and_cw32_validation_errors() -> None:
    traits = _dsv41_bf16_traits()
    swa_cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    q = torch.empty((4, 16, 512), dtype=torch.bfloat16)
    si = torch.zeros((4, 128), dtype=torch.int32)
    ws = _dummy_workspace(rows=4, heads=16, max_chunks=54)

    with pytest.raises(ValueError, match="cand_window must be 64 or 32"):
        mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="bf16",
            traits_override=traits,
            cand_window=16,
        )

    with pytest.raises(ValueError, match="only supported for DSV4.1 BF16"):
        mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="fp8",
            traits_override=traits,
            cand_window=32,
        )

    si_33 = torch.zeros((4, 33 * 64), dtype=torch.int32)
    with pytest.raises(ValueError, match="2 <= num_splits <= 32"):
        mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si_33,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="bf16",
            traits_override=traits,
            forced_num_splits=33,
            fused_merge=True,
        )

    # Explicit fused_merge=True must be rejected when num_splits == 1 (direct_output).
    with pytest.raises(ValueError, match="2 <= num_splits <= 32"):
        mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            q_alignment=16,
            swa_k_cache=swa_cache,
            swa_indices=si,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            v41_compute_mode="bf16",
            traits_override=traits,
            forced_num_splits=1,
            fused_merge=True,
        )

    # kv_bufs validation must run up front across cw64, cw32, and auto fallback.
    for bad_bufs in (0, 3):
        for cw_opt in (None, 64, 32):
            with pytest.raises(ValueError, match="kv_bufs must be 1 or 2"):
                mla_kernel.prepare_unified_decode_launch(
                    q_all=q,
                    q_alignment=16,
                    swa_k_cache=swa_cache,
                    swa_indices=si,
                    workspace=ws,
                    swa_page_size=64,
                    sm_count=48,
                    v41_compute_mode="bf16",
                    traits_override=traits,
                    cand_window=cw_opt,
                    kv_bufs=bad_bufs,
                )

    # kv_bufs=1 must be rejected on explicit cw64 and on auto fallback to cw64.
    for cw_opt in (64, None):
        with pytest.raises(
            ValueError, match="kv_bufs=1 is only supported with cand_window=32"
        ):
            mla_kernel.prepare_unified_decode_launch(
                q_all=q,
                q_alignment=16,
                swa_k_cache=swa_cache,
                swa_indices=si,
                workspace=ws,
                swa_page_size=64,
                sm_count=48,
                v41_compute_mode="bf16",
                traits_override=traits,
                cand_window=cw_opt,
                kv_bufs=1,
            )

    # DSV4 packed H8 SMEM layout stays in-bounds with kv_bufs=1 (matches L.kv_bufs * kv_fp8_buf).
    t_dsv4_1b = replace(
        make_unified_traits(ModelType.DSV4, ComputeMode.FP8, ScaleFormat.UE8M0_BYTE),
        kv_bufs=1,
    )
    l_dsv4_1b = make_smem_layout(t_dsv4_1b)
    packed_span = int(l_dsv4_1b.kv_bufs) * int(
        t_dsv4_1b.bi
    ) * mla_kernel._DSV4_PACKED_SMEM_STRIDE + int(l_dsv4_1b.kv_bufs) * int(
        l_dsv4_1b.kv_sc_buf_bytes
    )
    assert l_dsv4_1b.kv_fp8_off + packed_span <= l_dsv4_1b.mbar_off

    # fused_merge requires d_v == 512.
    t_bad_dv = replace(traits, d_v=256)
    with pytest.raises(ValueError, match="d_v == 512"):
        mla_kernel.UnifiedDecodeKernel(
            t_bad_dv,
            make_smem_layout(traits),
            page_block_size=64,
            chunks_per_split=1,
            h_blocks=1,
            num_splits=2,
            num_heads=16,
            q_head_dim=512,
            topk=128,
            extra_topk=0,
            q_stride=(16 * 512, 512, 1),
            swa_indices_stride0=128,
            extra_indices_stride0=0,
            mid_out_stride=(16 * 2 * 256, 2 * 256, 256, 1),
            mid_lse_stride=(16 * 2, 2, 1),
            fused_merge=True,
            output_stride=(16 * 256, 256, 1),
        )

    # fused_merge with return_lse=True must require workspace.final_lse rather
    # than dynamically allocating a launch-time tensor.
    ws_no_lse = _dummy_workspace(rows=4, heads=16, max_chunks=54)
    ws_no_lse.final_lse = None
    with pytest.raises(RuntimeError, match="missing final_lse"):
        mla_kernel.run_unified_decode(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=si,
            swa_topk_lengths=torch.full((4,), 128, dtype=torch.int32),
            workspace=ws_no_lse,
            sm_scale=1.0,
            swa_page_size=64,
            v41_compute_mode="bf16",
            traits_override=traits,
            forced_num_splits=2,
            fused_merge=True,
            return_lse=True,
        )


@pytest.mark.parametrize("use_fake_tensors", [False, True])
def test_sparse_mla_decode_grid_flat_launch_zero_width_main_cpu(
    monkeypatch: pytest.MonkeyPatch, use_fake_tensors: bool
) -> None:
    """Zero-width-main dual-cache decode (swa_indices shape (rows, 0)) must pack
    valid launch arguments for both default fused_merge=False and fused_merge=True,
    including non-contiguous mid_lse views and FakeTensor preparation mode."""
    from contextlib import nullcontext

    from b12x._lib.compile_plan import compile_only_launches
    from torch._subclasses.fake_tensor import FakeTensorMode

    rows, heads, num_splits, extra_topk = 2, 16, 2, 128
    orig_to_cute = mla_kernel._to_cute
    recorded_tensors: list[tuple[torch.Tensor, object, int]] = []
    recorded_calls: list[tuple[object, tuple]] = []

    def _recording_to_cute(x, dtype, align=16, dynamic_layout=False):
        recorded_tensors.append((x, dtype, align))
        return orig_to_cute(x, dtype, align=align, dynamic_layout=dynamic_layout)

    def _recording_run_compiled(prepared, args):
        recorded_calls.append((prepared, args))

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(mla_kernel, "_to_cute", _recording_to_cute)
    monkeypatch.setattr(mla_kernel, "run_compiled", _recording_run_compiled)

    fake_ctx = FakeTensorMode() if use_fake_tensors else nullcontext()
    compile_ctx = compile_only_launches() if use_fake_tensors else nullcontext()

    with compile_ctx, fake_ctx:
        q_all = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
        kv_flat = torch.empty((2 * 64 * 528,), dtype=torch.uint8)
        swa_indices = torch.empty((rows, 0), dtype=torch.int32)
        mid_out = torch.empty((rows, heads, num_splits, 512), dtype=torch.bfloat16)
        # Non-contiguous mid_lse slice verifies as_strided((1,), (1,)).view(int32).
        mid_lse_backing = torch.empty(
            (rows, heads, num_splits * 2), dtype=torch.float32
        )
        mid_lse = mid_lse_backing[:, :, ::2]
        assert not mid_lse.is_contiguous()
        swa_len_t = torch.zeros((rows,), dtype=torch.int32)
        extra_kv_flat = torch.empty((4 * 64 * 288,), dtype=torch.uint8)
        extra_indices_t = torch.zeros((rows, extra_topk), dtype=torch.int32)
        extra_len_t = torch.full((rows,), extra_topk, dtype=torch.int32)
        final_out = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
        final_lse = torch.empty((rows, heads), dtype=torch.float32)
        arrive_elems = rows * mla_kernel._UNIFIED_FUSED_MERGE_ARRIVE_STRIDE
        split_arrive = torch.zeros((arrive_elems,), dtype=torch.int32)

        common_kw = dict(
            q_all=q_all,
            kv_flat=kv_flat,
            swa_indices=swa_indices,
            mid_out=mid_out,
            mid_lse=mid_lse,
            swa_len_t=swa_len_t,
            extra_kv_flat=extra_kv_flat,
            extra_indices_t=extra_indices_t,
            extra_len_t=extra_len_t,
            sm_scale=512**-0.5,
            latent_scale=1.0,
            model_type=int(ModelType.DSV41),
            compute_mode=int(ComputeMode.BF16),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            swa_page_size=64,
            topk=0,
            extra_topk=extra_topk,
            num_main_chunks=0,
            num_splits=num_splits,
            chunks_per_split=1,
            stride_kv_block=64 * 528,
            pbs_extra=64,
            stride_extra_kv_block=64 * 288,
            grid_h_blocks=1,
            valid_hpb=16,
            head_block_offset=0,
            has_extra=True,
            per_token_len=True,
            vector_q_override=True if use_fake_tensors else None,
            total_h_blocks=1,
            _prepared=object(),
        )

        # Default fused_merge=False path must not view zero-width swa_indices as (1,).
        recorded_tensors.clear()
        recorded_calls.clear()
        mla_kernel._sparse_mla_decode_grid_flat_launch(**common_kw)
        assert len(recorded_calls) == 1
        final_lse_tensor, _, _ = recorded_tensors[-2]
        arrive_tensor, _, arrive_align = recorded_tensors[-1]
        assert arrive_tensor.shape == (1,)
        assert arrive_tensor.stride() == (1,)
        assert arrive_tensor.dtype == torch.int32
        assert arrive_align == 4
        if not use_fake_tensors:
            assert arrive_tensor.data_ptr() == final_lse_tensor.data_ptr()
            assert arrive_tensor.data_ptr() == mid_lse.data_ptr()

        # Explicit fused_merge=True path with write_lse=False and write_lse=True.
        for write_lse in (False, True):
            recorded_tensors.clear()
            recorded_calls.clear()
            mla_kernel._sparse_mla_decode_grid_flat_launch(
                **common_kw,
                fused_merge=True,
                write_lse=write_lse,
                final_out=final_out,
                final_lse=final_lse if write_lse else None,
                split_arrive=split_arrive,
            )
            assert len(recorded_calls) == 1
            out_tensor, _, _ = recorded_tensors[-3]
            lse_tensor, _, _ = recorded_tensors[-2]
            arrive_tensor, _, arrive_align = recorded_tensors[-1]
            assert out_tensor is final_out
            assert arrive_tensor.shape == (arrive_elems,)
            assert arrive_tensor.dtype == torch.int32
            assert arrive_align == 4
            if write_lse:
                assert lse_tensor is final_lse
            else:
                assert lse_tensor.shape == (1,)
                assert lse_tensor.dtype == torch.float32
            if not use_fake_tensors:
                assert arrive_tensor.data_ptr() == split_arrive.data_ptr()
                if not write_lse:
                    assert lse_tensor.data_ptr() == mid_lse.data_ptr()


def test_dual_tc_split_k_wave_selection_and_empty_row_dtype_guards() -> None:
    assert bf16_gemv.DUAL_TC_SUPPORTS_FP32_OUT_A is True
    # Backward-compatible default when sm_count is omitted.
    assert bf16_gemv.dual_tc_split_k(512, 512, 5120, 8) == 8
    # 64 N-blocks already saturate 34-SM and 48-SM GPUs without split-K overhead.
    assert bf16_gemv.dual_tc_split_k(512, 512, 5120, 8, sm_count=48) == 1
    assert bf16_gemv.dual_tc_split_k(512, 512, 5120, 8, sm_count=34) == 1
    # Larger GPUs split K within one wave.
    assert bf16_gemv.dual_tc_split_k(512, 512, 5120, 8, sm_count=188) == 2

    # Dtype validation must run even when x.shape[0] == 0.
    x0 = torch.empty((0, 64), dtype=torch.bfloat16)
    wa = torch.empty((16, 64), dtype=torch.bfloat16)
    wb = torch.empty((16, 64), dtype=torch.bfloat16)
    sc = torch.empty((1,), dtype=torch.float32)
    fl = torch.empty((1,), dtype=torch.uint32)
    with pytest.raises(TypeError, match="out_a must be bfloat16 or float32"):
        bf16_gemv.bf16_dual_gemv_out(
            x0,
            wa,
            wb,
            torch.empty((0, 16), dtype=torch.float16),
            torch.empty((0, 16), dtype=torch.float32),
            sc,
            fl,
            max_rows=1,
            split_k=1,
        )
    with pytest.raises(TypeError, match="out_b must be float32"):
        bf16_gemv.bf16_dual_gemv_out(
            x0,
            wa,
            wb,
            torch.empty((0, 16), dtype=torch.float32),
            torch.empty((0, 16), dtype=torch.bfloat16),
            sc,
            fl,
            max_rows=1,
            split_k=1,
        )


def _make_dsv41_caches(device: torch.device):
    swa_cache = torch.empty((128, 64, 528), dtype=torch.uint8, device=device)
    swa_cache[..., :512] = torch.randint(
        0x20, 0x58, (128, 64, 512), dtype=torch.uint8, device=device
    )
    swa_cache[..., 512:] = 127
    idx_cache = torch.empty((256, 64, 288), dtype=torch.uint8, device=device)
    idx_cache[..., :256] = torch.randint(
        0x11, 0x66, (256, 64, 256), dtype=torch.uint8, device=device
    )
    idx_cache[..., 256:] = 0x38
    return swa_cache, idx_cache


@sm12x_required
@pytest.mark.parametrize(
    "rows,cw,kv_bufs,splits",
    [
        (1, 64, 2, 10),
        (4, 64, 2, 5),
        (5, 64, 2, 4),
        (5, 32, 2, 9),
        (6, 32, 2, 8),
        (7, 32, 2, 6),
        (5, 32, 1, 9),
        (8, 32, 2, 6),
    ],
)
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize("lse_scale", ["base2", "natural"])
@torch.no_grad()
def test_unified_fused_merge_matches_separate_merge_output_and_lse(
    rows: int,
    cw: int,
    kv_bufs: int,
    splits: int,
    with_sink: bool,
    lse_scale: str,
) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(1000 + rows * 31 + cw + splits)
    swa_cache, idx_cache = _make_dsv41_caches(device)
    q = torch.randn((rows, 16, 512), dtype=torch.bfloat16, device=device) * 0.5
    si = torch.randint(0, 128 * 64, (rows, 128), dtype=torch.int32, device=device)
    ii = torch.randint(0, 256 * 64, (rows, 512), dtype=torch.int32, device=device)
    sl = torch.full((rows,), 128, dtype=torch.int32, device=device)
    il = torch.full((rows,), 512, dtype=torch.int32, device=device)
    sink = (
        torch.randn((16,), dtype=torch.float32, device=device) * 0.5
        if with_sink
        else None
    )
    ws = _dummy_workspace(rows=rows, heads=16, max_chunks=54, device=device)
    out_sep = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)
    out_fm = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)

    common = dict(
        q_all=q,
        swa_k_cache=swa_cache,
        swa_indices=si,
        indexed_k_cache=idx_cache,
        indexed_indices=ii,
        indexed_page_size=64,
        workspace=ws,
        swa_page_size=64,
        sm_count=48,
        attn_sink=sink,
        v41_compute_mode="bf16",
        model_type_override=ModelType.DSV41,
        scale_format_override=ScaleFormat.NVFP4_E4M3,
        forced_num_splits=splits,
        cand_window=cw,
        kv_bufs=kv_bufs,
        return_lse=True,
    )
    prep_sep = mla_kernel.prepare_unified_decode_launch(**common, fused_merge=False)
    prep_fm = mla_kernel.prepare_unified_decode_launch(**common, fused_merge=True)
    run_kw = dict(
        q_all=q,
        swa_k_cache=swa_cache,
        swa_indices=si,
        swa_topk_lengths=sl,
        indexed_k_cache=idx_cache,
        indexed_indices=ii,
        indexed_topk_lengths=il,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        attn_sink=sink,
        return_lse=True,
        lse_scale=lse_scale,
        v41_compute_mode="bf16",
    )
    comp_sep = mla_kernel.compile_unified_decode_launch(
        prepared=prep_sep, out=out_sep, **run_kw
    )
    comp_fm = mla_kernel.compile_unified_decode_launch(
        prepared=prep_fm, out=out_fm, **run_kw
    )
    assert comp_sep.merge_program is not None
    assert comp_fm.merge_program is None

    arr = mla_kernel.shared_unified_split_arrive(device, min_slots=rows)
    res_sep, lse_sep = mla_kernel.run_prepared_unified_decode(
        prepared=comp_sep, out=out_sep, **run_kw
    )
    lse_sep = lse_sep.clone()
    res_fm, lse_fm = mla_kernel.run_prepared_unified_decode(
        prepared=comp_fm, out=out_fm, split_arrive=arr, **run_kw
    )
    torch.cuda.synchronize()

    assert torch.equal(
        arr[: rows * 4], torch.zeros(rows * 4, dtype=torch.int32, device=device)
    )
    torch.testing.assert_close(res_fm.float(), res_sep.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse_fm, lse_sep, rtol=1e-3, atol=1e-3)


@sm12x_required
@pytest.mark.parametrize("with_sink", [False, True])
@torch.no_grad()
def test_unified_fused_merge_handles_empty_and_partial_splits_with_poisoned_mid_out(
    with_sink: bool,
) -> None:
    """Empty splits skip mid_out writes; poisoned NaNs in mid_out must never leak."""
    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    swa_cache, idx_cache = _make_dsv41_caches(device)
    rows = 4
    q = torch.randn((rows, 16, 512), dtype=torch.bfloat16, device=device) * 0.5
    si = torch.randint(0, 128 * 64, (rows, 128), dtype=torch.int32, device=device)
    ii = torch.randint(0, 256 * 64, (rows, 512), dtype=torch.int32, device=device)
    # Row 0: empty (0, 0), Row 1: short SWA only (19, 0), Row 2: partial dual (65, 45), Row 3: full (128, 512)
    sl = torch.tensor([0, 19, 65, 128], dtype=torch.int32, device=device)
    il = torch.tensor([0, 0, 45, 512], dtype=torch.int32, device=device)
    sink = (
        torch.randn((16,), dtype=torch.float32, device=device) * 0.5
        if with_sink
        else None
    )
    ws = _dummy_workspace(rows=rows, heads=16, max_chunks=54, device=device)
    out_sep = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)
    out_fm = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)

    for cw, splits in ((64, 5), (32, 8)):
        prep_sep = mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=si,
            indexed_k_cache=idx_cache,
            indexed_indices=ii,
            indexed_page_size=64,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            attn_sink=sink,
            v41_compute_mode="bf16",
            model_type_override=ModelType.DSV41,
            scale_format_override=ScaleFormat.NVFP4_E4M3,
            forced_num_splits=splits,
            cand_window=cw,
            kv_bufs=2,
            return_lse=True,
            fused_merge=False,
        )
        prep_fm = mla_kernel.prepare_unified_decode_launch(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=si,
            indexed_k_cache=idx_cache,
            indexed_indices=ii,
            indexed_page_size=64,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            attn_sink=sink,
            v41_compute_mode="bf16",
            model_type_override=ModelType.DSV41,
            scale_format_override=ScaleFormat.NVFP4_E4M3,
            forced_num_splits=splits,
            cand_window=cw,
            kv_bufs=2,
            return_lse=True,
            fused_merge=True,
        )
        run_kw = dict(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=si,
            swa_topk_lengths=sl,
            indexed_k_cache=idx_cache,
            indexed_indices=ii,
            indexed_topk_lengths=il,
            indexed_page_size=64,
            workspace=ws,
            sm_scale=512**-0.5,
            swa_page_size=64,
            attn_sink=sink,
            return_lse=True,
            lse_scale="base2",
            v41_compute_mode="bf16",
        )
        comp_sep = mla_kernel.compile_unified_decode_launch(
            prepared=prep_sep, out=out_sep, **run_kw
        )
        comp_fm = mla_kernel.compile_unified_decode_launch(
            prepared=prep_fm, out=out_fm, **run_kw
        )
        arr = mla_kernel.shared_unified_split_arrive(device, min_slots=rows)

        ws.tmp_output.fill_(float("nan"))
        _, lse_sep = mla_kernel.run_prepared_unified_decode(
            prepared=comp_sep, out=out_sep, **run_kw
        )
        lse_sep = lse_sep.clone()
        ws.tmp_output.fill_(float("nan"))
        _, lse_fm = mla_kernel.run_prepared_unified_decode(
            prepared=comp_fm, out=out_fm, split_arrive=arr, **run_kw
        )
        torch.cuda.synchronize()

        assert torch.isfinite(out_fm).all()
        assert torch.equal(out_fm[0], torch.zeros_like(out_fm[0]))
        torch.testing.assert_close(
            out_fm.float(), out_sep.float(), rtol=1e-2, atol=1e-2
        )
        if with_sink:
            torch.testing.assert_close(lse_fm, lse_sep, rtol=1e-3, atol=1e-3)
        else:
            assert torch.isneginf(lse_fm[0]).all()
            torch.testing.assert_close(lse_fm[1:], lse_sep[1:], rtol=1e-3, atol=1e-3)
        assert arr[: rows * 4].eq(0).all()


@sm12x_required
@pytest.mark.parametrize("cw,splits", [(64, 5), (32, 9)])
@torch.no_grad()
def test_unified_fused_merge_cuda_graph_60_replays_zero_alloc_and_counter_reset(
    cw: int, splits: int
) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(3030 + cw)
    rows = 5
    swa_cache, idx_cache = _make_dsv41_caches(device)
    q = torch.randn((rows, 16, 512), dtype=torch.bfloat16, device=device) * 0.5
    si = torch.randint(0, 128 * 64, (rows, 128), dtype=torch.int32, device=device)
    ii = torch.randint(0, 256 * 64, (rows, 512), dtype=torch.int32, device=device)
    sl = torch.full((rows,), 128, dtype=torch.int32, device=device)
    il = torch.full((rows,), 512, dtype=torch.int32, device=device)
    sink = torch.randn((16,), dtype=torch.float32, device=device) * 0.5
    ws = _dummy_workspace(rows=rows, heads=16, max_chunks=54, device=device)
    out_sep = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)
    out_fm = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)

    common = dict(
        q_all=q,
        swa_k_cache=swa_cache,
        swa_indices=si,
        indexed_k_cache=idx_cache,
        indexed_indices=ii,
        indexed_page_size=64,
        workspace=ws,
        swa_page_size=64,
        sm_count=48,
        attn_sink=sink,
        v41_compute_mode="bf16",
        model_type_override=ModelType.DSV41,
        scale_format_override=ScaleFormat.NVFP4_E4M3,
        forced_num_splits=splits,
        cand_window=cw,
        kv_bufs=2,
    )
    run_kw = dict(
        q_all=q,
        swa_k_cache=swa_cache,
        swa_indices=si,
        swa_topk_lengths=sl,
        indexed_k_cache=idx_cache,
        indexed_indices=ii,
        indexed_topk_lengths=il,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        attn_sink=sink,
        v41_compute_mode="bf16",
    )
    comp_sep = mla_kernel.compile_unified_decode_launch(
        prepared=mla_kernel.prepare_unified_decode_launch(**common, fused_merge=False),
        out=out_sep,
        **run_kw,
    )
    comp_fm = mla_kernel.compile_unified_decode_launch(
        prepared=mla_kernel.prepare_unified_decode_launch(**common, fused_merge=True),
        out=out_fm,
        **run_kw,
    )
    arr = mla_kernel.shared_unified_split_arrive(device, min_slots=rows)

    # Warmup outside capture.
    mla_kernel.run_prepared_unified_decode(
        prepared=comp_fm, out=out_fm, split_arrive=arr, **run_kw
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mla_kernel.run_prepared_unified_decode(
            prepared=comp_fm, out=out_fm, split_arrive=arr, **run_kw
        )
    torch.cuda.synchronize()

    try:
        for block_idx in range(4):
            q.mul_(-1.0)
            torch.cuda.synchronize()
            before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
            for _ in range(15):
                graph.replay()
            torch.cuda.synchronize()
            after_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
            assert after_alloc == before_alloc
            assert arr[: rows * 4].eq(0).all()
            mla_kernel.run_prepared_unified_decode(
                prepared=comp_sep, out=out_sep, **run_kw
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out_fm.float(), out_sep.float(), rtol=1e-2, atol=1e-2
            )
    finally:
        graph.reset()


@sm12x_required
@pytest.mark.parametrize("rows", [1, 4, 5, 7, 8])
@pytest.mark.parametrize("split_k", [1, 2, 4])
@torch.no_grad()
def test_dual_bf16_tc_gemv_fp32_out_a_parity_and_graph_replay(
    rows: int, split_k: int
) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(4040 + rows * 17 + split_k)
    n_a, n_b, k = 512, 512, 5120
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.125
    w_a = torch.randn((n_a, k), dtype=torch.bfloat16, device=device) * 0.125
    w_b = torch.randn((n_b, k), dtype=torch.bfloat16, device=device) * 0.125
    out_a = torch.empty((rows, n_a), dtype=torch.float32, device=device)
    out_b = torch.empty((rows, n_b), dtype=torch.float32, device=device)
    scratch = torch.empty(
        (bf16_gemv.dual_tc_scratch_numel(n_a, n_b, rows, split_k),),
        dtype=torch.float32,
        device=device,
    )
    flags = torch.zeros(
        (bf16_gemv.dual_tc_flags_numel(n_a, n_b),),
        dtype=torch.uint32,
        device=device,
    )

    bf16_gemv.compile_dual_tc_projection(0, rows, split_k, n_a, n_b, k, out_a_fp32=True)
    bf16_gemv.bf16_dual_gemv_out(
        x, w_a, w_b, out_a, out_b, scratch, flags, rows, split_k
    )
    torch.cuda.synchronize()

    ref_a = (x.double() @ w_a.double().T).float()
    ref_b = (x.double() @ w_b.double().T).float()
    torch.testing.assert_close(out_a, ref_a, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(out_b, ref_b, rtol=1e-3, atol=2e-3)
    assert int(flags.sum().item()) == 0

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bf16_gemv.bf16_dual_gemv_out(
            x, w_a, w_b, out_a, out_b, scratch, flags, rows, split_k
        )
    torch.cuda.synchronize()
    try:
        before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(20):
            x.neg_()
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
        assert int(flags.sum().item()) == 0
        torch.testing.assert_close(
            out_a, (x.double() @ w_a.double().T).float(), rtol=1e-3, atol=2e-3
        )
        torch.testing.assert_close(
            out_b, (x.double() @ w_b.double().T).float(), rtol=1e-3, atol=2e-3
        )
    finally:
        graph.reset()
