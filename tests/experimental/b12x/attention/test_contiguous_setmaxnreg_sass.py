"""Regression tests for ContiguousAttentionForwardKernel setmaxnreg, mbarrier, and zero-spill paths."""

from __future__ import annotations

import glob
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest
import torch

from b12x.attention._shared.contiguous.named_barrier import NamedBarrierFwd

from ..conftest import require_b12x as require_sm120


def _require_cuda_backend() -> torch.device:
    device = require_sm120()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    return device


def _extract_embedded_cubins(obj_path: str, out_dir: str) -> list[str]:
    obj = Path(obj_path)
    data = obj.read_bytes()
    cubins: list[str] = []
    pos = 4
    while True:
        idx = data.find(b"\x7fELF\x02\x01\x01", pos)
        if idx < 0:
            break
        if idx + 64 <= len(data):
            e_machine = struct.unpack_from("<H", data, idx + 18)[0]
            if e_machine == 190:
                e_phoff = struct.unpack_from("<Q", data, idx + 32)[0]
                e_shoff = struct.unpack_from("<Q", data, idx + 40)[0]
                e_phentsize = struct.unpack_from("<H", data, idx + 54)[0]
                e_phnum = struct.unpack_from("<H", data, idx + 56)[0]
                e_shentsize = struct.unpack_from("<H", data, idx + 58)[0]
                e_shnum = struct.unpack_from("<H", data, idx + 60)[0]
                size = 64
                if e_shoff and e_shnum:
                    size = max(size, e_shoff + e_shentsize * e_shnum)
                    for s in range(e_shnum):
                        off = idx + e_shoff + s * e_shentsize
                        if off + 40 <= len(data):
                            sh_type = struct.unpack_from("<I", data, off + 4)[0]
                            sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                            if sh_type != 8:
                                size = max(size, sh_off + sh_sz)
                if e_phoff and e_phnum:
                    size = max(size, e_phoff + e_phentsize * e_phnum)
                    for p in range(e_phnum):
                        off = idx + e_phoff + p * e_phentsize
                        if off + 40 <= len(data):
                            p_off, _, _, p_filesz = struct.unpack_from(
                                "<QQQQ", data, off + 8
                            )
                            size = max(size, p_off + p_filesz)
                end = min(len(data), idx + size)
                cubin_path = Path(out_dir) / f"{obj.name}_{idx}.cubin"
                cubin_path.write_bytes(data[idx:end])
                cubins.append(str(cubin_path))
                pos = max(end, idx + 64)
                continue
        pos = idx + 4
    return cubins


def _reference_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    causal: bool,
    window: tuple[int, int] = (-1, -1),
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(
        (q.shape[0], q.shape[1], v.shape[-1]), device=q.device, dtype=q.dtype
    )
    lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
    off_q = cu_q.tolist()
    off_k = cu_k.tolist()
    scale = 1.0 / math.sqrt(q.shape[-1])
    for qs, qe, ks, ke in zip(
        off_q[:-1], off_q[1:], off_k[:-1], off_k[1:], strict=True
    ):
        if qe == qs:
            continue
        q_seq = q[qs:qe].double()
        k_seq = k[ks:ke].double()
        v_seq = v[ks:ke].double()
        if q_seq.shape[1] != k_seq.shape[1]:
            groups = q_seq.shape[1] // k_seq.shape[1]
            k_seq = k_seq.repeat_interleave(groups, dim=1)
            v_seq = v_seq.repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * scale
        len_q = qe - qs
        len_k = ke - ks
        q_pos = torch.arange(len_q, device=q.device)[:, None]
        k_pos = torch.arange(len_k, device=q.device)[None, :]
        anchor = q_pos + (len_k - len_q)
        keep = torch.ones((len_q, len_k), dtype=torch.bool, device=q.device)
        if causal:
            keep &= k_pos <= anchor
        if window[0] != -1:
            keep &= k_pos >= anchor - window[0]
        if window[1] != -1:
            keep &= k_pos <= anchor + window[1]
        scores = scores.masked_fill(~keep.unsqueeze(0), -torch.inf)
        if sinks is not None:
            sink_col = sinks.double().view(-1, 1, 1).expand(-1, len_q, 1)
            scores_with_sink = torch.cat((scores, sink_col), dim=-1)
            lse[:, qs:qe] = torch.logsumexp(scores_with_sink, dim=-1).float()
            probs = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
        else:
            lse[:, qs:qe] = torch.logsumexp(scores, dim=-1).float()
            probs = torch.softmax(scores, dim=-1)
        out[qs:qe] = torch.einsum("hqk,khd->qhd", probs, v_seq).to(q.dtype)
    return out, lse


@pytest.mark.cpu_only
def test_named_barrier_regalloc_is_distinct_and_valid():
    values = [int(member) for member in NamedBarrierFwd]
    assert len(values) == len(set(values))
    reg_alloc = int(NamedBarrierFwd.RegAlloc)
    assert 1 <= reg_alloc <= 15
    assert reg_alloc not in {
        0,
        int(NamedBarrierFwd.Epilogue),
        int(NamedBarrierFwd.PFull),
        int(NamedBarrierFwd.PEmpty),
        int(NamedBarrierFwd.KVConvert),
    }


@pytest.mark.parametrize(
    "tile_n,expect_zero_stack",
    [
        (128, True),
        (64, False),
    ],
)
def test_contiguous_forward_sass_no_nanosleep_and_gated_setmaxnreg(
    tmp_path, monkeypatch, tile_n, expect_zero_stack
):
    _require_cuda_backend()
    if shutil.which("cuobjdump") is None or shutil.which("nvdisasm") is None:
        pytest.skip("cuobjdump and nvdisasm are required for SASS inspection")

    from b12x._lib import compiler as b12x_compiler
    from b12x.attention._shared.contiguous import api as contig_api

    cache_dir = tmp_path / "b12x_cache"
    cubin_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    cubin_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    # Clear in-memory caches so the compiled object is written into tmp_path.
    contig_api._compile_varlen_attention.cache_clear()
    with b12x_compiler._MEMORY_CACHE_LOCK:
        b12x_compiler._MEMORY_CACHE.clear()
    contig_api._compile_varlen_attention(
        q_shape=(2048, 32, 128),
        k_shape=(2048, 8, 128),
        v_shape=(2048, 8, 128),
        cu_seqlens_q_shape=(2,),
        cu_seqlens_k_shape=(2,),
        dtype=torch.bfloat16,
        causal=True,
        window_size_left=-1,
        window_size_right=-1,
        has_attention_sink_bias=False,
        max_seqlen_q=2048,
        max_seqlen_k=2048,
        tile_m=128,
        tile_n=tile_n,
    )

    objs = sorted(glob.glob(str(cache_dir / "**" / "*.o"), recursive=True))
    assert objs, "expected compiled CuTeDSL object in temporary cache directory"
    cubins: list[str] = []
    for obj in objs:
        cubins.extend(_extract_embedded_cubins(obj, str(cubin_dir)))
    assert cubins, "expected embedded SM120 cubin in compiled object"

    reg_bar_hex = f"0x{int(NamedBarrierFwd.RegAlloc):x}"
    for cubin in cubins:
        res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
        sass = subprocess.check_output(["nvdisasm", cubin], text=True)

        assert "NANOSLEEP.SYNCS" not in sass
        dealloc_matches = list(re.finditer(r"USETMAXREG\.DEALLOC\b", sass))
        try_alloc_matches = list(re.finditer(r"USETMAXREG\.TRY_ALLOC\b", sass))
        assert dealloc_matches, "expected producer USETMAXREG.DEALLOC"
        assert try_alloc_matches, "expected consumer USETMAXREG.TRY_ALLOC"

        for m in dealloc_matches:
            post_dealloc_window = sass[m.start() : m.start() + 600]
            assert re.search(
                rf"BAR\.ARV(?:\.\w+)*\s+{reg_bar_hex}\b", post_dealloc_window
            ), (
                "producer must arrive on NamedBarrierFwd.RegAlloc after USETMAXREG.DEALLOC"
            )
        for m in try_alloc_matches:
            pre_try_window = sass[max(0, m.start() - 600) : m.start()]
            assert re.search(
                rf"BAR\.SYNC(?:\.\w+)*\s+{reg_bar_hex}\b", pre_try_window
            ), (
                "consumer must sync on NamedBarrierFwd.RegAlloc before every USETMAXREG.TRY_ALLOC"
            )

        m_loc = re.search(r"LOCAL:(\d+)", res)
        assert m_loc is not None and int(m_loc.group(1)) == 0
        if expect_zero_stack:
            m_stk = re.search(r"STACK:(\d+)", res)
            assert m_stk is not None and int(m_stk.group(1)) == 0
            assert not re.search(r"\bLDL(?:\.\w+)*\b", sass)
            assert not re.search(r"\bSTL(?:\.\w+)*\b", sass)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "q_heads,kv_heads,window,with_sink",
    [
        (32, 8, (-1, -1), False),
        (8, 8, (-1, -1), False),
        (16, 4, (64, 0), True),
    ],
)
def test_contiguous_split_n_tile128_varlen_parity(
    causal, dtype, q_heads, kv_heads, window, with_sink
):
    """Verify numerical parity for tile=(128, 128), head_dim=128 split_n path."""
    device = _require_cuda_backend()
    import cutlass
    import cutlass.cute as cute

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.attention._shared.contiguous import api as contig_api

    torch.manual_seed(156)
    q_lengths = [1, 33, 65, 129, 193]
    k_lengths = [17, 64, 128, 193, 257] if not causal else [1, 33, 65, 129, 193]
    total_q = sum(q_lengths)
    total_k = sum(k_lengths)
    head_dim = 128

    q = torch.randn((total_q, q_heads, head_dim), device=device, dtype=dtype)
    k = torch.randn((total_k, kv_heads, head_dim), device=device, dtype=dtype)
    v = torch.randn((total_k, kv_heads, head_dim), device=device, dtype=dtype)
    cu_q = torch.tensor(
        [0, *torch.tensor(q_lengths).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(k_lengths).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )
    sinks = (
        torch.linspace(-0.25, 0.5, q_heads, device=device, dtype=torch.float32)
        if with_sink
        else None
    )
    sink_buf = (
        sinks
        if sinks is not None
        else contig_api._attention_sink_placeholder(device.index or 0)
    )
    out = torch.full(
        (total_q, q_heads, head_dim), float("nan"), device=device, dtype=dtype
    )
    lse = torch.full(
        (q_heads, total_q), float("nan"), device=device, dtype=torch.float32
    )

    compiled = contig_api._compile_varlen_attention(
        q_shape=tuple(q.shape),
        k_shape=tuple(k.shape),
        v_shape=tuple(v.shape),
        cu_seqlens_q_shape=tuple(cu_q.shape),
        cu_seqlens_k_shape=tuple(cu_k.shape),
        dtype=dtype,
        causal=causal,
        window_size_left=window[0],
        window_size_right=window[1],
        has_attention_sink_bias=with_sink,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
        tile_m=128,
        tile_n=128,
    )

    cdtype = cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float16
    compiled(
        make_ptr(cdtype, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cdtype, k.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cdtype, v.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cdtype, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            cutlass.Float32, lse.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Int32, cu_k.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Float32,
            sink_buf.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        1.0 / math.sqrt(head_dim),
        cutlass.Int32(total_q),
        cutlass.Int32(total_k),
        cutlass.Int32(len(q_lengths)),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    ref_out, ref_lse = _reference_varlen(
        q, k, v, cu_q, cu_k, causal=causal, window=window, sinks=sinks
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(lse, ref_lse, atol=3e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "causal,q_len,k_len,window",
    [
        # Multi-tile causal with pre-window overhang and right tail.
        (True, 4, 200, (100, 0)),
        # Bidirectional sliding window with pre-left overhang and post-right tail.
        (False, 4, 200, (50, 30)),
    ],
)
def test_contiguous_split_n_tile128_poisoned_v_sliding_window_and_tail(
    causal, q_len, k_len, window
):
    """Verify split_n=True tile=(128, 128) zeros out-of-window and tail V lanes in registers."""
    device = _require_cuda_backend()
    import cutlass
    import cutlass.cute as cute

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.attention._shared.contiguous import api as contig_api

    torch.manual_seed(20270101 + q_len + k_len + window[0])
    q_heads, kv_heads, head_dim = 16, 4, 128
    # Append a second sequence so TMA reads past sequence 0's tail hit real packed V memory.
    tail_seq_len = 96
    total_q = q_len + tail_seq_len
    total_k = k_len + tail_seq_len

    q = (
        torch.randn((total_q, q_heads, head_dim), device=device, dtype=torch.bfloat16)
        * 0.2
    )
    k = (
        torch.randn((total_k, kv_heads, head_dim), device=device, dtype=torch.bfloat16)
        * 0.2
    )
    v = (
        torch.randn((total_k, kv_heads, head_dim), device=device, dtype=torch.bfloat16)
        * 0.2
    )
    cu_q = torch.tensor([0, q_len, total_q], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, k_len, total_k], device=device, dtype=torch.int32)
    sink_buf = contig_api._attention_sink_placeholder(device.index or 0)
    out = torch.empty((total_q, q_heads, head_dim), device=device, dtype=torch.bfloat16)
    lse = torch.empty((q_heads, total_q), device=device, dtype=torch.float32)

    offset = k_len - q_len
    earliest_win = max(0, offset - window[0])
    latest_win_excl = min(
        k_len,
        q_len + offset if causal else q_len + offset + window[1],
    )
    unattended_seq0 = list(range(0, earliest_win)) + list(range(latest_win_excl, k_len))
    assert unattended_seq0, "case must expose unattended KV rows inside sequence 0"
    for t in unattended_seq0:
        v[t].zero_()
    v[k_len:].zero_()
    clean_v = v.clone()

    compiled = contig_api._compile_varlen_attention(
        q_shape=tuple(q.shape),
        k_shape=tuple(k.shape),
        v_shape=tuple(v.shape),
        cu_seqlens_q_shape=tuple(cu_q.shape),
        cu_seqlens_k_shape=tuple(cu_k.shape),
        dtype=torch.bfloat16,
        causal=causal,
        window_size_left=window[0],
        window_size_right=window[1],
        has_attention_sink_bias=False,
        max_seqlen_q=max(q_len, tail_seq_len),
        max_seqlen_k=max(k_len, tail_seq_len),
        tile_m=128,
        tile_n=128,
    )

    def _run() -> None:
        compiled(
            make_ptr(
                cutlass.BFloat16, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.BFloat16, k.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.BFloat16, v.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.BFloat16,
                out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32, lse.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Int32, cu_k.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Int32, cu_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Float32,
                sink_buf.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            1.0 / math.sqrt(head_dim),
            cutlass.Int32(total_q),
            cutlass.Int32(total_k),
            cutlass.Int32(2),
            current_cuda_stream(),
        )
        torch.cuda.synchronize(device)

    _run()
    clean_seq0 = out[:q_len].clone()
    assert bool(torch.isfinite(clean_seq0).all().item())
    ref_out, _ = _reference_varlen(
        q[:q_len],
        k[:k_len],
        clean_v[:k_len],
        torch.tensor([0, q_len], device=device, dtype=torch.int32),
        torch.tensor([0, k_len], device=device, dtype=torch.int32),
        causal=causal,
        window=window,
    )
    torch.testing.assert_close(
        clean_seq0.float(), ref_out.float(), atol=2e-2, rtol=1e-2
    )

    # Poison unattended rows in sequence 0 AND sequence 1 (beyond seq 0's tail).
    for poison in (float("nan"), float("inf"), -float("inf")):
        v.copy_(clean_v)
        for t in unattended_seq0:
            if math.isnan(poison):
                v[t].view(torch.uint16).fill_(0x7FC0)
            else:
                v[t].fill_(poison)
        if math.isnan(poison):
            v[k_len:].view(torch.uint16).fill_(0x7FC0)
        else:
            v[k_len:].fill_(poison)
        _run()
        assert bool(torch.isfinite(out[:q_len]).all().item()), (
            f"split_n tile=(128, 128) leaked poisoned V ({poison}) into seq 0 output"
        )
        assert torch.equal(out[:q_len], clean_seq0), (
            f"split_n tile=(128, 128) drifted under poisoned V ({poison})"
        )

    # Positive control: poisoning an attended V row must propagate NaN into seq 0 output.
    v.copy_(clean_v)
    v[earliest_win].view(torch.uint16).fill_(0x7FC0)
    _run()
    assert bool(torch.isnan(out[:q_len]).any().item())
