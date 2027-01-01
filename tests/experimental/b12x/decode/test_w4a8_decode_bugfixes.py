"""Regression tests for W4A8 decode megakernel coherence, epoch wraparound, and quantizer invariants."""

from __future__ import annotations

import ast
import pathlib
import struct

import pytest
import torch

_DECODE_DIR = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "decode"
)


def _read_decode_source(filename: str) -> str:
    return (_DECODE_DIR / filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CPU AST / source invariant checks
# ---------------------------------------------------------------------------


def test_w4a8_scratch_scale_loads_use_coherent_ld_global_u32() -> None:
    """Intra-kernel-written scratch scales must use coherent ld_global_u32 (not ld_global_nc_u32)."""
    src = _read_decode_source("_w4a8_layer.py")
    tree = ast.parse(src)

    nc_scratch_hits: list[tuple[int, str, str]] = []
    nc_weight_count = 0
    coherent_scratch_count = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        arg0 = ast.unparse(node.args[0]) if node.args else ""
        if "ld_global_nc" in name:
            if "sf_row" in arg0 or "y_ffn_sf" in arg0 or "moe_inter_sf" in arg0:
                nc_scratch_hits.append((node.lineno, name, arg0))
            elif any(
                tok in arg0
                for tok in (
                    "w13_rp",
                    "w2_rp",
                    "w13_sfb",
                    "w2_sfb",
                    "csf_base",
                    "codes_grp",
                    "src_rec_base",
                    "vo_base",
                    "base_addr",
                    "base_grp",
                )
            ):
                nc_weight_count += 1
        elif name == "ld_global_u32" and "sf_row" in arg0:
            coherent_scratch_count += 1

    assert not nc_scratch_hits, (
        f"Found non-coherent ld_global_nc* loads on intra-kernel scratch scales: {nc_scratch_hits}"
    )
    assert coherent_scratch_count >= 17, (
        f"Expected >= 17 coherent ld_global_u32 scratch scale loads, found {coherent_scratch_count}"
    )
    assert nc_weight_count > 0, "Read-only weight/CSF loads should retain ld_global_nc*"


def test_shared_expert_smallm_splitk_uses_acq_rel_atomic() -> None:
    """_shared_expert_fc1_mxfp8_smallm_cta must use acq_rel (not release-only) on split-K arrive."""
    src = _read_decode_source("_w4a8_layer.py")
    tree = ast.parse(src)

    target_fn = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_shared_expert_fc1_mxfp8_smallm_cta"
        ):
            target_fn = node
            break
    assert target_fn is not None

    release_only: list[int] = []
    acq_rel: list[int] = []
    for node in ast.walk(target_fn):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name == "_atomic_add_release_gpu_i32":
                release_only.append(node.lineno)
            elif name == "_atomic_add_acq_rel_gpu_i32":
                acq_rel.append(node.lineno)

    assert not release_only, (
        f"Found release-only atomic in _shared_expert_fc1_mxfp8_smallm_cta at lines {release_only}"
    )
    assert len(acq_rel) >= 1, (
        "Expected _atomic_add_acq_rel_gpu_i32 in _shared_expert_fc1_mxfp8_smallm_cta"
    )


def test_router_sqrtsoftplus_fastmath_and_mxfp8_min_amax_invariants() -> None:
    """All _wo_router.py sqrtsoftplus paths use fastmath=False and internal MXFP8 quantizers floor amax >= 1e-4."""
    router_src = _read_decode_source("_wo_router.py")
    router_tree = ast.parse(router_src)

    fastmath_true_lines: list[int] = []
    for node in ast.walk(router_tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "fastmath"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    fastmath_true_lines.append(node.lineno)
    assert not fastmath_true_lines, (
        f"Found fastmath=True in _wo_router.py at lines {fastmath_true_lines}"
    )

    # Verify every internal MXFP8 quantizer enforces the 1e-4 amax floor.
    for filename, expected_min_floors in (
        ("_w4a8_layer.py", 3),
        ("_midm_ops.py", 1),
        ("_wo_router.py", 2),
    ):
        src = _read_decode_source(filename)
        count = src.count("Float32(1e-4)")
        assert count >= expected_min_floors, (
            f"Expected >= {expected_min_floors} Float32(1e-4) amax floors in {filename}, found {count}"
        )

    mhc_src = _read_decode_source("_mhc_norm.py")
    assert "min_amax: cutlass.Constexpr[float] = 1e-4" in mhc_src


# ---------------------------------------------------------------------------
# SM120 CUDA regression tests: ep24 wraparound & 31-bit epoch rollover
# ---------------------------------------------------------------------------


def _read_i32_from_scratch(scratch: torch.Tensor, byte_off: int) -> int:
    raw = bytes(scratch[byte_off : byte_off + 4].cpu().tolist())
    return struct.unpack("<i", raw)[0]


def _write_i32_to_scratch(scratch: torch.Tensor, byte_off: int, value: int) -> None:
    raw = struct.pack("<i", int(value))
    scratch[byte_off : byte_off + 4] = torch.tensor(
        list(raw), dtype=torch.uint8, device=scratch.device
    )


def _read_u32_slice_from_scratch(
    scratch: torch.Tensor, byte_off: int, count: int
) -> list[int]:
    raw = bytes(scratch[byte_off : byte_off + count * 4].cpu().tolist())
    return list(struct.unpack(f"<{count}I", raw))


def _write_u32_slice_to_scratch(
    scratch: torch.Tensor, byte_off: int, values: list[int]
) -> None:
    raw = struct.pack(f"<{len(values)}I", *[int(v) & 0xFFFFFFFF for v in values])
    scratch[byte_off : byte_off + len(values) * 4] = torch.tensor(
        list(raw), dtype=torch.uint8, device=scratch.device
    )


@pytest.mark.parametrize(
    ("m", "max_tokens", "ffn_only"),
    [
        (16, 16, False),  # SmallM full-layer overlapped drain (rows=16 > 8)
        (16, 16, True),  # SmallM FFN-only overlapped drain
        (32, 64, False),  # MidM full-layer overlapped drain
    ],
)
def test_w4a8_overlapped_drain_ep24_wraparound_and_epoch_rollover_cuda(
    m: int, max_tokens: int, ffn_only: bool
) -> None:
    """Verify use_p4_overlapped_drain survives 24-bit ep24 wraparound and 31-bit epoch rollover."""
    from b12x.decode import (
        compile_w4a8_decode_layer,
        init_w4a8_decode_scratch,
    )
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )

    from .test_w4a8_decode_layer import _build_synthetic_layer_inputs, _require_sm120

    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    inter_local = 768
    experts = 64
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 256
    num_tiles = hidden_size // 256

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
        has_token_scale=not ffn_only,
    )
    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        ffn_only=ffn_only,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        has_token_scale=not ffn_only,
        score_func="sqrtsoftplus",
    )
    layout = runner.layout
    scratch = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=device)
    init_w4a8_decode_scratch(scratch, layout)

    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    attn_in = (
        torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
        if ffn_only
        else d["attn_out"]
    )

    def _run_once():
        resid_out = torch.empty_like(d["resid_in"])
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
        kwargs = dict(
            attn_out=attn_in,
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )
        if not ffn_only:
            kwargs.update(
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                token_scale=d["token_scale"],
            )
        runner(**kwargs)
        torch.cuda.synchronize(device)
        return resid_out, next_y_norm, next_y_fp8, next_pre_mix

    # 1. Baseline at epoch 0 -> 1.
    ref_resid, ref_norm, ref_fp8, ref_pre = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 1
    ready_off = layout.ffn_dag_ctrl_off + 13 * 128
    ready_words = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    # Confirm use_p4_overlapped_drain actually ran and populated all tiles with non-zero ep24.
    expected_ep1 = (1 & 0x003FFFFF) | 0x00400000
    assert all((w >> 8) == expected_ep1 for w in ready_words), (
        f"Expected overlapped drain ready-tile tag 0x{expected_ep1:06x}, got {[hex(w) for w in ready_words]}"
    )
    assert sorted(w & 0xFF for w in ready_words) == list(range(num_tiles))

    # 2. Seed epoch_word_off = 0x00FFFFFF with zeroed ready-tile slots (exact 2^24 wraparound bug).
    init_w4a8_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x00FFFFFF)
    r_wrap0, n_wrap0, f_wrap0, p_wrap0 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000000
    ready_wrap0 = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    expected_ep_wrap0 = (0x01000000 & 0x003FFFFF) | 0x00400000
    assert expected_ep_wrap0 != 0
    assert all((w >> 8) == expected_ep_wrap0 for w in ready_wrap0)
    assert sorted(w & 0xFF for w in ready_wrap0) == list(range(num_tiles))
    assert torch.equal(r_wrap0, ref_resid)
    assert torch.equal(n_wrap0, ref_norm)
    assert torch.equal(f_wrap0, ref_fp8)
    assert torch.equal(p_wrap0, ref_pre)

    # 3. Continue across 0x01000000 -> 0x01000001.
    r_wrap1, n_wrap1, f_wrap1, p_wrap1 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000001
    ready_wrap1 = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    expected_ep_wrap1 = (0x01000001 & 0x003FFFFF) | 0x00400000
    assert all((w >> 8) == expected_ep_wrap1 for w in ready_wrap1)
    assert sorted(w & 0xFF for w in ready_wrap1) == list(range(num_tiles))
    assert torch.equal(r_wrap1, ref_resid)
    assert torch.equal(n_wrap1, ref_norm)

    # 4. Pre-poison every ready-tile slot with colliding stale (expected_ep_wrap0 << 8) | 0
    #    at epoch_word_off = 0x00FFFFFF; Phase 1/FFN-only clear must scrub stale tags before Phase 4.
    init_w4a8_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x00FFFFFF)
    _write_u32_slice_to_scratch(
        scratch, ready_off, [(expected_ep_wrap0 << 8) | 0] * num_tiles
    )
    r_stale, n_stale, f_stale, p_stale = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000000
    ready_stale = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    assert all((w >> 8) == expected_ep_wrap0 for w in ready_stale)
    assert sorted(w & 0xFF for w in ready_stale) == list(range(num_tiles))
    assert torch.equal(r_stale, ref_resid)
    assert torch.equal(n_stale, ref_norm)
    assert torch.equal(f_stale, ref_fp8)
    assert torch.equal(p_stale, ref_pre)

    # 5. Seed 31-bit rollover epoch_word_off = 0x7FFFFFFE with stale sense=1 words;
    #    must cooperatively zero sync_bytes, run cleanly at epoch 1, then advance 1 -> 2.
    init_w4a8_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x7FFFFFFE)
    _write_i32_to_scratch(scratch, layout.epoch_word_off + 256, 0x7FFFFFFE)
    for slot in range(12):
        _write_i32_to_scratch(scratch, layout.sync_sense_off + slot * 128, 1)
    for slot in (1, 3, 4, 9):
        _write_i32_to_scratch(scratch, layout.ffn_dag_ctrl_off + slot * 128, 1)
    r_roll1, n_roll1, f_roll1, p_roll1 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 1
    assert torch.equal(r_roll1, ref_resid)
    assert torch.equal(n_roll1, ref_norm)
    assert torch.equal(f_roll1, ref_fp8)
    assert torch.equal(p_roll1, ref_pre)

    r_roll2, n_roll2, _, _ = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 2
    assert torch.equal(r_roll2, ref_resid)
    assert torch.equal(n_roll2, ref_norm)
