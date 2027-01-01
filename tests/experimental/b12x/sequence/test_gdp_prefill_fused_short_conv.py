"""CPU contract, reference, and SM12x CUDA parity/graph tests for fused short_conv + gdp_prefill."""

from __future__ import annotations

import ast
import pathlib
from contextlib import ExitStack
from contextvars import ContextVar

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
)
from b12x.sequence import gdp_prefill, short_conv
from b12x.sequence.gdp_prefill._cute_kernels import (
    _CommitConvStateKernel,
    _PrepareKernel,
    _RecurrenceKernel,
    compile_prefill_kernels,
    run_prefill,
)
from b12x.sequence.gdp_prefill._impl import _bind, _materialize_layout
from b12x.sequence.gdp_prefill._preparation import _caps_from_query, _query_from_caps
from b12x.sequence.gdp_prefill._tuning import (
    CONV_KERNEL_SIZE,
    CONV_STATE_LENGTH,
    KEY_HEAD_DIM,
    SM121_WINDOW_BYTES_BUDGET,
    TUNING,
    VALUE_HEAD_DIM,
    GdpPrefillConfig,
    GdpPrefillQuery,
    RecordLayout,
    recurrence_shared_bytes,
)

from ..conftest import require_b12x

_case_resources: ContextVar[ExitStack] = ContextVar("gdp_fused_conv_case_resources")

_KERNEL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdp_prefill"
    / "_cute_kernels.py"
)

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")


@pytest.fixture(autouse=True)
def _prepared_case_lifetime():
    with ExitStack() as resources:
        token = _case_resources.set(resources)
        try:
            yield
        finally:
            _case_resources.reset(token)


def _randn(
    shape: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    scale: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return (
        torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
        .mul_(scale)
        .to(dtype)
        .contiguous()
    )


def _make_fused_inputs(
    *,
    device: torch.device | str,
    seq_lens: list[int],
    heads: int,
    num_householder: int = 3,
    max_tokens: int | None = None,
    max_seqs: int | None = None,
    max_state_slots: int = 16,
    conv_state_width: int = 6,
    packed_padding: int = 1280,
    initial_slots: list[int] | None = None,
    final_slots: list[int] | None = None,
    conv_slots: list[int] | None = None,
    conv_fresh: list[bool] | None = None,
    with_bias: bool = False,
    weight_dtype: torch.dtype = torch.bfloat16,
    indices_dtype: torch.dtype = torch.int64,
    seed: int = 2026,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=device).manual_seed(seed)
    live_tokens = sum(seq_lens)
    total_tokens = max(live_tokens, max_tokens or live_tokens, 1)
    live_seqs = len(seq_lens)
    seq_cap = max(live_seqs, max_seqs or live_seqs, 1)

    cu = [0]
    for sl in seq_lens:
        cu.append(cu[-1] + sl)
    while len(cu) < seq_cap + 1:
        cu.append(cu[-1])

    q_dim = heads * KEY_HEAD_DIM
    k_dim = heads * num_householder * KEY_HEAD_DIM
    v_dim = heads * num_householder * VALUE_HEAD_DIM
    conv_dim = q_dim + k_dim + v_dim

    raw_backing = _randn(
        (total_tokens, conv_dim + packed_padding),
        device=device,
        scale=0.35,
        generator=gen,
    )
    q = raw_backing[:, :q_dim].view(total_tokens, heads, KEY_HEAD_DIM)
    k = raw_backing[:, q_dim : q_dim + k_dim].view(
        total_tokens, heads, num_householder, KEY_HEAD_DIM
    )
    v = raw_backing[:, q_dim + k_dim : conv_dim].view(
        total_tokens, heads, num_householder, VALUE_HEAD_DIM
    )

    a = _randn((total_tokens, heads), device=device, scale=0.45, generator=gen)
    b = _randn(
        (total_tokens, heads, num_householder),
        device=device,
        scale=0.65,
        generator=gen,
    )
    A_log = (
        torch.randn((heads,), device=device, dtype=torch.float32, generator=gen) * 0.5
        - 2.0
    ).contiguous()
    dt_bias = (
        torch.randn((heads,), device=device, dtype=torch.float32, generator=gen) * 0.3
        - 1.0
    ).contiguous()

    conv_weight = _randn(
        (conv_dim, CONV_KERNEL_SIZE),
        device=device,
        dtype=weight_dtype,
        scale=0.3,
        generator=gen,
    )
    conv_bias = (
        _randn((conv_dim,), device=device, dtype=weight_dtype, scale=0.1, generator=gen)
        if with_bias
        else None
    )
    conv_state = _randn(
        (max_state_slots, conv_dim, conv_state_width),
        device=device,
        dtype=torch.bfloat16,
        scale=0.3,
        generator=gen,
    )
    recurrent_state = _randn(
        (max_state_slots, heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        device=device,
        dtype=torch.float32,
        scale=0.15,
        generator=gen,
    )

    init_list = (
        list(initial_slots)
        if initial_slots is not None
        else [i % max_state_slots for i in range(seq_cap)]
    )
    while len(init_list) < seq_cap:
        init_list.append(-1)
    final_list = list(final_slots) if final_slots is not None else list(init_list)
    while len(final_list) < seq_cap:
        final_list.append(-1)
    c_slots = list(conv_slots) if conv_slots is not None else list(final_list)
    while len(c_slots) < seq_cap:
        c_slots.append(-1)
    c_fresh = list(conv_fresh) if conv_fresh is not None else [False] * seq_cap
    while len(c_fresh) < seq_cap:
        c_fresh.append(True)

    return {
        "raw_backing": raw_backing,
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": recurrent_state,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "initial_state_indices": torch.tensor(
            init_list, dtype=indices_dtype, device=device
        ),
        "final_state_indices": torch.tensor(
            final_list, dtype=indices_dtype, device=device
        ),
        "num_seqs": torch.tensor([live_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([live_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (total_tokens, heads, VALUE_HEAD_DIM),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        ),
        "conv_weight": conv_weight,
        "conv_bias": conv_bias,
        "conv_state": conv_state,
        "conv_state_indices": torch.tensor(c_slots, dtype=indices_dtype, device=device),
        "conv_state_is_fresh": torch.tensor(c_fresh, dtype=torch.bool, device=device),
    }


def _bind_kwargs(
    tensors: dict[str, torch.Tensor | None],
) -> dict[str, torch.Tensor | None]:
    return {k: v for k, v in tensors.items() if k != "raw_backing"}


def _prepare(
    caps: gdp_prefill.Caps,
    tensors: dict[str, torch.Tensor | None],
    *,
    override: GdpPrefillConfig | None = None,
):
    b_args = _bind_kwargs(tensors)
    declaration = gdp_prefill.plan(
        caps,
        invocation=gdp_prefill.invocation_from_tensors(**b_args),
        override=override,
    )
    orig_state = tensors["recurrent_state"].clone()
    orig_conv = (
        tensors["conv_state"].clone() if tensors.get("conv_state") is not None else None
    )
    orig_out = tensors["output"].clone()

    def restore():
        tensors["recurrent_state"].copy_(orig_state)
        if orig_conv is not None and tensors.get("conv_state") is not None:
            tensors["conv_state"].copy_(orig_conv)
        tensors["output"].copy_(orig_out)

    def prepare_call(state):
        if "scratch" not in b_args:
            (spec,) = state.layout.scratch_specs()
            b_args["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            tensors["scratch"] = b_args["scratch"]
        binding = state.bind(**b_args)
        return PreparedCall(run=lambda: state.run(binding), restore=restore)

    resources = _case_resources.get()
    session = resources.enter_context(
        PreparationSession(device=caps.device, autotune=False, compile_workers=0)
    )
    request = declaration.request(name="gdp_prefill_fused", prepare_call=prepare_call)
    resources.enter_context(session.prepare((request,)))
    return declaration, gdp_prefill.bind(declaration, **b_args)


# ---------------------------------------------------------------------------
# CPU Contract, Zero-Extra-SMEM, AST, and Reference Oracle Tests
# ---------------------------------------------------------------------------


def test_cpu_fused_short_conv_query_caps_and_zero_extra_smem_invariants() -> None:
    assert TUNING.query_schema_version == 23
    assert TUNING.candidate_contract_version == 4
    assert CONV_KERNEL_SIZE == 4
    assert CONV_STATE_LENGTH == 3

    # Caps validation & conv_dim
    caps = gdp_prefill.Caps(
        device=torch.device("cuda", 0),
        max_tokens=8192,
        max_seqs=4,
        max_state_slots=16,
        heads=20,
        num_householder=3,
        fuse_short_conv=True,
        conv_round_before_silu=False,
    )
    assert caps.conv_dim == 14080
    with pytest.raises(ValueError, match="conv_kernel_size"):
        gdp_prefill.Caps(
            device=torch.device("cuda", 0),
            max_tokens=64,
            max_seqs=1,
            max_state_slots=4,
            heads=4,
            fuse_short_conv=True,
            conv_kernel_size=3,
        )

    # invocation_from_tensors preserves exact unfused keys when conv_weight/bias are omitted.
    a = torch.zeros((4, 2), dtype=torch.bfloat16)
    b = torch.zeros((4, 2, 3), dtype=torch.bfloat16)
    idx = torch.zeros((1,), dtype=torch.int64)
    inv_unfused = gdp_prefill.invocation_from_tensors(
        a=a, b=b, initial_state_indices=idx
    )
    assert "conv_weight_dtype" not in inv_unfused
    assert "conv_bias_dtype" not in inv_unfused

    cw = torch.zeros((2 * (128 + 3 * 192), 4), dtype=torch.bfloat16)
    cb = torch.zeros((2 * (128 + 3 * 192),), dtype=torch.float32)
    inv_fused = gdp_prefill.invocation_from_tensors(
        a=a, b=b, initial_state_indices=idx, conv_weight=cw, conv_bias=cb
    )
    assert inv_fused["conv_weight_dtype"] == "bfloat16"
    assert inv_fused["conv_bias_dtype"] == "float32"

    # Query roundtrip & validation
    q = _query_from_caps(caps, inv_fused)
    assert q.fuse_short_conv is True
    assert "conv_kernel_size" not in GdpPrefillQuery.__dataclass_fields__
    assert q.conv_weight_dtype == "bfloat16"
    assert q.conv_bias_dtype == "float32"
    TUNING.validate_query(q, _SM121)
    assert _caps_from_query(q, 0) == caps

    # DetectedDevice SM121 wt=19 (8 MiB budget) and SM120 defaults hold identically for fused queries.
    q_b1 = GdpPrefillQuery(
        heads=20,
        num_householder=3,
        max_tokens=8192,
        max_seqs=1,
        fuse_short_conv=True,
    )
    cfg_sm121 = TUNING.default_config(q_b1, DetectedDevice(0, _SM121))
    assert cfg_sm121.window_tiles == 19
    assert (
        cfg_sm121.window_tiles * 20 * RecordLayout.for_householder(3).record_bytes
        <= SM121_WINDOW_BYTES_BUDGET
    )
    assert TUNING.default_config(q_b1, DetectedDevice(0, _SM120)).v_split == 16

    with pytest.raises(ValueError, match="conv_weight_dtype"):
        TUNING.validate_query(
            GdpPrefillQuery(
                heads=4,
                num_householder=3,
                max_tokens=16,
                max_seqs=1,
                fuse_short_conv=True,
                conv_weight_dtype="float16",
            ),
            _SM121,
        )

    # Zero-extra-SMEM invariant for H=3 and H=4 (s_L holds >= 19x128 BF16 = 4,864 B = 1,216 f32s).
    for h in (3, 4):
        assert RecordLayout.for_householder(h).tri_blocks * 256 >= 19 * 64
    assert recurrence_shared_bytes(3, 32, 2, 19) < 70 * 1024

    # Kernel constructors accept fused flags cleanly on CPU.
    for flag in (False, True):
        prepk = _PrepareKernel(
            heads=20,
            num_householder=3,
            tiles_capacity=512,
            window_tiles=19,
            qk_l2norm=True,
            fused_gate=True,
            use_pdl=flag,
            fuse_short_conv=True,
            has_conv_bias=flag,
            conv_weight_is_bf16=not flag,
            conv_round_before_silu=flag,
        )
        rk = _RecurrenceKernel(
            heads=20,
            num_householder=3,
            tiles_capacity=512,
            window_tiles=19,
            rows=4,
            v_split=32,
            stages=2,
            checkpoint_export=False,
            null_state_index=0,
            use_pdl=flag,
            fuse_short_conv=True,
            has_conv_bias=flag,
            conv_weight_is_bf16=not flag,
            conv_round_before_silu=flag,
        )
        ck = _CommitConvStateKernel(
            heads=20,
            num_householder=3,
            max_seqs=4,
            use_pdl=flag,
        )
        assert prepk.fuse_short_conv is True and prepk.use_pdl is flag
        assert rk.fuse_short_conv is True and rk.use_pdl is flag
        assert ck.conv_dim == 14080 and ck.use_pdl is flag


def test_cpu_fused_kernel_ast_ptx_and_pdl_invariants(monkeypatch) -> None:
    src = _KERNEL_PATH.read_text(encoding="utf-8")
    assert "ld_global_nc_v2_u32" in src
    assert "st_global_cs_v4_u32" in src
    assert "ex2.approx.ftz.f32" in src
    assert "rcp_approx_ftz" in src
    tree = ast.parse(src, filename=str(_KERNEL_PATH))
    commit_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_CommitConvStateKernel"
    )
    commit_kernel = next(
        m
        for m in commit_cls.body
        if isinstance(m, ast.FunctionDef) and m.name == "kernel"
    )
    # First statement in _CommitConvStateKernel.kernel must wait and signal PDL dependents.
    first_stmt_src = ast.unparse(commit_kernel.body[0])
    assert "griddepcontrol_wait" in first_stmt_src
    assert "griddepcontrol_launch_dependents" in first_stmt_src
    assert first_stmt_src.index("griddepcontrol_wait") < first_stmt_src.index(
        "griddepcontrol_launch_dependents"
    )

    # Blocker 1 regression guard: unfused compile normalizes conv_w_type and
    # conv_idx_type so compile ABI matches the normalized cache key.
    from b12x.sequence.gdp_prefill import _cute_kernels as ck_mod

    seen_args = []

    def _fake_compile(kernel_obj, *args, compile_spec):
        seen_args.append((type(kernel_obj).__name__, args, compile_spec))
        return lambda *a: None

    monkeypatch.setattr(ck_mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(ck_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(ck_mod, "attach_programs", lambda fn, raw: fn)
    ck_mod.clear_caches()
    try:
        caps_u = gdp_prefill.Caps(
            device=torch.device("cuda", 0),
            max_tokens=32,
            max_seqs=2,
            max_state_slots=4,
            heads=4,
            num_householder=3,
            fuse_short_conv=False,
        )
        layout_u = _materialize_layout(
            caps_u,
            GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=2),
        )
        q_fp32_unfused = GdpPrefillQuery(
            heads=4,
            num_householder=3,
            max_tokens=32,
            max_seqs=2,
            max_state_slots=4,
            fuse_short_conv=False,
            conv_weight_dtype="float32",
            state_indices_dtype="int64",
        )
        compile_prefill_kernels(layout_u, q_fp32_unfused, 0, use_pdl=False)
        prep_entry = next(x for x in seen_args if x[0] == "_PrepareKernel")
        rec_entry = next(x for x in seen_args if x[0] == "_RecurrenceKernel")
        # conv_weight dummy pointer is BFloat16 (not Float32) when fuse_short_conv=False.
        assert prep_entry[1][11].dtype is ck_mod.BFloat16
        assert prep_entry[1][14].dtype is ck_mod.Int32
        assert rec_entry[1][13].dtype is ck_mod.BFloat16
    finally:
        ck_mod.clear_caches()


def test_cpu_fused_reference_qlen_lt3_fresh_and_continuation() -> None:
    heads = 2
    H = 3
    seq_lens = [0, 1, 2, 3, 19]
    tensors = _make_fused_inputs(
        device="cpu",
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=8,
        conv_state_width=6,
        initial_slots=[1, 2, 3, -1, 4],
        final_slots=[1, 2, 3, 5, 4],
        conv_slots=[1, 2, 3, -1, 4],
        conv_fresh=[False, False, False, True, True],
        seed=77,
    )
    orig_conv = tensors["conv_state"].clone()
    out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["num_seqs"],
        tensors["num_tokens"],
        conv_weight=tensors["conv_weight"],
        conv_state=tensors["conv_state"],
        conv_state_indices=tensors["conv_state_indices"],
        conv_state_is_fresh=tensors["conv_state_is_fresh"],
        final_state_indices=tensors["final_state_indices"],
    )
    assert out.shape == (sum(seq_lens), heads, VALUE_HEAD_DIM)
    # q_len=0 (slot 1) and negative conv_slot (-1) leave conv_state untouched.
    assert torch.equal(tensors["conv_state"][1], orig_conv[1])
    # q_len=1, fresh=False (slot 2): shifts [h1, h2, tok0] and zeroes tail 3..5.
    q_dim = heads * KEY_HEAD_DIM
    assert torch.equal(tensors["conv_state"][2, :q_dim, 0], orig_conv[2, :q_dim, 1])
    assert torch.equal(tensors["conv_state"][2, :q_dim, 1], orig_conv[2, :q_dim, 2])
    assert torch.equal(
        tensors["conv_state"][2, :q_dim, 2], tensors["q"][0].reshape(q_dim)
    )
    assert torch.equal(
        tensors["conv_state"][2, :, 3:],
        torch.zeros_like(tensors["conv_state"][2, :, 3:]),
    )
    # q_len=2, fresh=False (slot 3): shifts [h2, tok0, tok1].
    assert torch.equal(tensors["conv_state"][3, :q_dim, 0], orig_conv[3, :q_dim, 2])
    assert torch.equal(
        tensors["conv_state"][3, :q_dim, 1], tensors["q"][1].reshape(q_dim)
    )
    assert torch.equal(
        tensors["conv_state"][3, :q_dim, 2], tensors["q"][2].reshape(q_dim)
    )

    # Chunked continuation [1, 2, 19] matches unchunked [22] on CPU reference.
    full = _make_fused_inputs(
        device="cpu",
        seq_lens=[22],
        heads=heads,
        num_householder=H,
        max_state_slots=4,
        conv_state_width=6,
        initial_slots=[1],
        final_slots=[1],
        conv_slots=[1],
        conv_fresh=[False],
        seed=88,
    )
    full_rec = full["recurrent_state"].clone()
    full_conv = full["conv_state"].clone()
    full_out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        full["q"],
        full["k"],
        full["v"],
        full["a"],
        full["b"],
        full["A_log"],
        full["dt_bias"],
        full_rec,
        full["cu_seqlens"],
        full["initial_state_indices"],
        full["num_seqs"],
        full["num_tokens"],
        conv_weight=full["conv_weight"],
        conv_state=full_conv,
        conv_state_indices=full["conv_state_indices"],
        conv_state_is_fresh=full["conv_state_is_fresh"],
        final_state_indices=full["final_state_indices"],
    )
    chunk_rec = full["recurrent_state"].clone()
    chunk_conv = full["conv_state"].clone()
    outs = []
    pos = 0
    for sl in (1, 2, 19):
        outs.append(
            gdp_prefill.reference.fused_short_conv_prefill_gdp(
                full["q"][pos : pos + sl],
                full["k"][pos : pos + sl],
                full["v"][pos : pos + sl],
                full["a"][pos : pos + sl],
                full["b"][pos : pos + sl],
                full["A_log"],
                full["dt_bias"],
                chunk_rec,
                torch.tensor([0, sl], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int64),
                1,
                sl,
                conv_weight=full["conv_weight"],
                conv_state=chunk_conv,
                conv_state_indices=torch.tensor([1], dtype=torch.int64),
                conv_state_is_fresh=torch.tensor([False], dtype=torch.bool),
                final_state_indices=torch.tensor([1], dtype=torch.int64),
            )
        )
        pos += sl
    torch.testing.assert_close(
        torch.cat(outs, dim=0).float(), full_out.float(), rtol=1e-2, atol=5e-4
    )
    torch.testing.assert_close(chunk_rec, full_rec, rtol=1e-6, atol=1e-6)
    assert torch.equal(chunk_conv, full_conv)

    # Blocker 2 CPU guard: null_state_index=0 treats conv_state_indices=[0, 0] as null
    # (zero history, leaves conv_state[0] untouched even with fresh=False and q_len > 0).
    null_t = _make_fused_inputs(
        device="cpu",
        seq_lens=[4, 5],
        heads=heads,
        num_householder=H,
        max_state_slots=4,
        conv_state_width=6,
        initial_slots=[0, 0],
        final_slots=[0, 0],
        conv_slots=[0, 0],
        conv_fresh=[False, False],
        seed=99,
    )
    null_t["conv_state"][0].fill_(7.5)
    orig_null_conv = null_t["conv_state"].clone()
    out_null0 = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        null_t["q"],
        null_t["k"],
        null_t["v"],
        null_t["a"],
        null_t["b"],
        null_t["A_log"],
        null_t["dt_bias"],
        null_t["recurrent_state"].clone(),
        null_t["cu_seqlens"],
        null_t["initial_state_indices"],
        null_t["num_seqs"],
        null_t["num_tokens"],
        conv_weight=null_t["conv_weight"],
        conv_state=null_t["conv_state"],
        conv_state_indices=null_t["conv_state_indices"],
        conv_state_is_fresh=null_t["conv_state_is_fresh"],
        final_state_indices=null_t["final_state_indices"],
        null_state_index=0,
    )
    assert torch.equal(null_t["conv_state"], orig_null_conv)
    # Must match explicit -1 null conv slots identically.
    out_neg1 = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        null_t["q"],
        null_t["k"],
        null_t["v"],
        null_t["a"],
        null_t["b"],
        null_t["A_log"],
        null_t["dt_bias"],
        null_t["recurrent_state"].clone(),
        null_t["cu_seqlens"],
        torch.tensor([-1, -1], dtype=torch.int64),
        null_t["num_seqs"],
        null_t["num_tokens"],
        conv_weight=null_t["conv_weight"],
        conv_state=orig_null_conv.clone(),
        conv_state_indices=torch.tensor([-1, -1], dtype=torch.int64),
        conv_state_is_fresh=null_t["conv_state_is_fresh"],
        final_state_indices=torch.tensor([-1, -1], dtype=torch.int64),
        null_state_index=0,
    )
    assert torch.equal(out_null0, out_neg1)


def test_cpu_bind_accepts_interleaved_state_pool_and_rejects_real_aliasing() -> None:
    """Interleaved per-slot state pools (e.g. Mistral5StatePool, slots >= 2) have
    intersecting bounding boxes across recurrent_state and conv_state even though
    every slot is byte-disjoint. Verify _bind accepts both orderings and multi-layer
    strides while still rejecting intra-slot and cross-slot aliasing."""
    from b12x.sequence.gdp_prefill._impl import (
        _bind,
        _materialize_layout,
        _tensors_overlap,
    )

    device = torch.device("cpu")
    slots = 4
    heads = 2
    H = 3
    conv_width = 6
    caps = gdp_prefill.Caps(
        device=torch.device("cuda", 0),
        max_tokens=32,
        max_seqs=2,
        max_state_slots=slots,
        heads=heads,
        num_householder=H,
        fuse_short_conv=True,
    )
    object.__setattr__(caps, "device", device)
    conv_dim = caps.conv_dim
    rec_elems = heads * VALUE_HEAD_DIM * KEY_HEAD_DIM
    rec_bytes = rec_elems * 4  # float32
    conv_elems = conv_dim * conv_width
    conv_bytes = conv_elems * 2  # bfloat16
    layer_bytes = ((rec_bytes + conv_bytes + 255) // 256) * 256

    tensors = _make_fused_inputs(
        device="cpu",
        seq_lens=[4, 5],
        heads=heads,
        num_householder=H,
        max_state_slots=slots,
        conv_state_width=conv_width,
        seed=777,
    )
    cfg = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=4)
    layout = _materialize_layout(caps, cfg)
    (scratch_spec,) = layout.scratch_specs()
    scratch = torch.empty(scratch_spec.shape, dtype=scratch_spec.dtype, device=device)

    def _bind_with(rec_view: torch.Tensor, conv_view: torch.Tensor):
        args = dict(tensors)
        args["recurrent_state"] = rec_view
        args["conv_state"] = conv_view
        args["scratch"] = scratch
        args.pop("raw_backing", None)
        return _bind(layout, **args)

    # Case 1: single-layer interleaved [slot, (recurrent_state, conv_state)]
    pool = torch.empty((slots, layer_bytes), dtype=torch.uint8)
    rec_interleaved = pool.view(torch.float32).as_strided(
        (slots, heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        (layer_bytes // 4, VALUE_HEAD_DIM * KEY_HEAD_DIM, KEY_HEAD_DIM, 1),
        storage_offset=0,
    )
    conv_interleaved = pool.view(torch.bfloat16).as_strided(
        (slots, conv_dim, conv_width),
        (layer_bytes // 2, conv_width, 1),
        storage_offset=rec_bytes // 2,
    )
    # Confirm bounding boxes DO overlap (the exact bug that broke Mistral5StatePool),
    # while _tensors_overlap and _bind recognize per-slot byte disjointness.
    from b12x.sequence._shared.tensors import overlaps as bbox_overlaps

    assert bbox_overlaps(rec_interleaved, conv_interleaved)
    assert not _tensors_overlap(rec_interleaved, conv_interleaved)
    binding = _bind_with(rec_interleaved, conv_interleaved)
    assert binding.recurrent_state.data_ptr() == rec_interleaved.data_ptr()
    assert binding.conv_state is not None
    assert binding.conv_state.data_ptr() == conv_interleaved.data_ptr()

    # Case 2: reversed intra-slot order [slot, (conv_state, recurrent_state)]
    # and multi-layer pool stride (3 layers per slot).
    multi_pool = torch.empty((slots, 3 * layer_bytes), dtype=torch.uint8)
    layer_off = layer_bytes
    conv_first = multi_pool.view(torch.bfloat16).as_strided(
        (slots, conv_dim, conv_width),
        ((3 * layer_bytes) // 2, conv_width, 1),
        storage_offset=layer_off // 2,
    )
    rec_second = multi_pool.view(torch.float32).as_strided(
        (slots, heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        ((3 * layer_bytes) // 4, VALUE_HEAD_DIM * KEY_HEAD_DIM, KEY_HEAD_DIM, 1),
        storage_offset=(layer_off + conv_bytes) // 4,
    )
    assert bbox_overlaps(rec_second, conv_first)
    assert not _tensors_overlap(rec_second, conv_first)
    _bind_with(rec_second, conv_first)

    # Case 3: intra-slot overlap (conv_state encroaches 2 bytes into recurrent_state) -> reject!
    conv_overlap_same = pool.view(torch.bfloat16).as_strided(
        (slots, conv_dim, conv_width),
        (layer_bytes // 2, conv_width, 1),
        storage_offset=(rec_bytes - 2) // 2,
    )
    assert _tensors_overlap(rec_interleaved, conv_overlap_same)
    with pytest.raises(ValueError, match="must not overlap"):
        _bind_with(rec_interleaved, conv_overlap_same)

    # Case 4: cross-slot aliasing (conv_state[0] aliases recurrent_state[1]) -> reject!
    big_pool = torch.empty((slots + 1, layer_bytes), dtype=torch.uint8)
    rec_base = big_pool.view(torch.float32).as_strided(
        (slots, heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        (layer_bytes // 4, VALUE_HEAD_DIM * KEY_HEAD_DIM, KEY_HEAD_DIM, 1),
        storage_offset=0,
    )
    conv_shifted_slot = big_pool.view(torch.bfloat16).as_strided(
        (slots, conv_dim, conv_width),
        (layer_bytes // 2, conv_width, 1),
        storage_offset=layer_bytes // 2,
    )
    assert _tensors_overlap(rec_base, conv_shifted_slot)
    with pytest.raises(ValueError, match="must not overlap"):
        _bind_with(rec_base, conv_shifted_slot)


# ---------------------------------------------------------------------------
# SM120 / SM121 CUDA Parity, Multi-Window, 3x-Poisoned Graph, and PDL Tests
# ---------------------------------------------------------------------------


def test_gpu_fused_short_conv_parity_varlen_qlen_lt3_and_fresh() -> None:
    """Fused short_conv + gdp_prefill matches reference & unfused short_conv+gdp_prefill."""
    require_b12x()
    device = torch.device("cuda")
    heads = 20
    H = 3
    seq_lens = [0, 1, 2, 3, 15, 16, 17, 65]
    live_tokens = sum(seq_lens)
    tensors = _make_fused_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_tokens=live_tokens + 29,
        max_seqs=len(seq_lens) + 2,
        max_state_slots=16,
        conv_state_width=6,
        packed_padding=1280,
        initial_slots=[1, 2, 3, 4, -1, 5, 6, 7],
        final_slots=[8, 2, 3, 9, 10, 11, 12, 13],
        conv_slots=[1, 2, 3, 4, 10, -1, 6, 7],
        conv_fresh=[False, False, False, True, True, False, False, True],
        seed=301,
    )
    ref_rec = tensors["recurrent_state"].clone()
    ref_conv = tensors["conv_state"].clone()
    ref_out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        ref_rec,
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["num_seqs"],
        tensors["num_tokens"],
        conv_weight=tensors["conv_weight"],
        conv_state=ref_conv,
        conv_state_indices=tensors["conv_state_indices"],
        conv_state_is_fresh=tensors["conv_state_is_fresh"],
        final_state_indices=tensors["final_state_indices"],
    )

    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=live_tokens + 29,
        max_seqs=len(seq_lens) + 2,
        max_state_slots=16,
        heads=heads,
        num_householder=H,
        fuse_short_conv=True,
        conv_round_before_silu=False,
    )
    override = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=4)
    _, binding = _prepare(caps, tensors, override=override)
    tensors["output"].fill_(-9.0)
    orig_tail = tensors["output"][live_tokens:].clone()
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    cos = F.cosine_similarity(
        out[:live_tokens].float().reshape(1, -1),
        ref_out[:live_tokens].float().reshape(1, -1),
    ).item()
    assert cos > 0.99999, f"cosine similarity too low: {cos}"
    assert (
        out[:live_tokens].float() - ref_out[:live_tokens].float()
    ).abs().max().item() < 6e-3
    assert torch.equal(out[live_tokens:], orig_tail)
    assert torch.equal(tensors["conv_state"], ref_conv)
    assert (tensors["recurrent_state"] - ref_rec).abs().max().item() < 8e-3
    assert torch.equal(tensors["recurrent_state"][14], ref_rec[14])
    assert torch.equal(tensors["recurrent_state"][15], ref_rec[15])


def test_gpu_fused_matches_unfused_short_conv_plus_gdp_prefill() -> None:
    """Verify fused path matches b12x.sequence.short_conv + unfused gdp_prefill."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    H = 3
    seq_lens = [1, 2, 17, 64]
    T = sum(seq_lens)
    tensors = _make_fused_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=8,
        conv_state_width=6,
        packed_padding=768,
        initial_slots=[1, 2, -1, 3],
        final_slots=[4, 5, 6, 7],
        conv_slots=[1, 2, 6, 3],
        conv_fresh=[False, False, True, False],
        seed=404,
    )
    q_dim = heads * KEY_HEAD_DIM
    k_dim = heads * H * KEY_HEAD_DIM
    v_dim = heads * H * VALUE_HEAD_DIM
    conv_dim = q_dim + k_dim + v_dim

    # Run standalone b12x short_conv -> unfused gdp_prefill on cloned states.
    sc_state = tensors["conv_state"].clone()
    sc_out = torch.empty((T, conv_dim), dtype=torch.bfloat16, device=device)
    sc_args = {
        "x": tensors["raw_backing"][:, :conv_dim],
        "conv_weight": tensors["conv_weight"],
        "query_start_loc": tensors["cu_seqlens"],
        "state_slot_ids": tensors["conv_state_indices"],
        "state_is_fresh": tensors["conv_state_is_fresh"],
        "num_accepted_tokens": torch.ones(
            (len(seq_lens),), dtype=torch.int32, device=device
        ),
        "num_seqs": tensors["num_seqs"],
        "num_tokens": tensors["num_tokens"],
        "conv_state": sc_state,
        "out": sc_out,
    }
    sc_caps = short_conv.Caps(
        device=device,
        mode="prefill",
        channels=conv_dim,
        kernel_size=4,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=8,
        max_speculative_tokens=3,
        round_before_silu=False,
    )
    sc_plan = short_conv.plan(
        sc_caps, invocation=short_conv.invocation_from_tensors(**sc_args)
    )
    sc_resources = _case_resources.get()
    sc_sess = sc_resources.enter_context(
        PreparationSession(device=device, autotune=False, compile_workers=0)
    )

    sc_orig = sc_state.clone()

    def _sc_prep(st):
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in sc_plan.scratch_specs()
        }
        sc_args["scratch"] = scratch
        b = st.bind(plan=sc_plan, **sc_args)
        return PreparedCall(
            run=lambda: st.run(b),
            restore=lambda: sc_state.copy_(sc_orig),
        )

    sc_resources.enter_context(
        sc_sess.prepare((sc_plan.request(name="sc", prepare_call=_sc_prep),))
    )
    sc_state.copy_(sc_orig)
    sc_binding = short_conv.bind(sc_plan, **sc_args)
    short_conv.run(sc_binding)

    unfused_rec = tensors["recurrent_state"].clone()
    unfused_tensors = {
        "q": sc_out[:, :q_dim].view(T, heads, KEY_HEAD_DIM),
        "k": sc_out[:, q_dim : q_dim + k_dim].view(T, heads, H, KEY_HEAD_DIM),
        "v": sc_out[:, q_dim + k_dim :].view(T, heads, H, VALUE_HEAD_DIM),
        "a": tensors["a"],
        "b": tensors["b"],
        "A_log": tensors["A_log"],
        "dt_bias": tensors["dt_bias"],
        "recurrent_state": unfused_rec,
        "cu_seqlens": tensors["cu_seqlens"],
        "initial_state_indices": tensors["initial_state_indices"],
        "final_state_indices": tensors["final_state_indices"],
        "num_seqs": tensors["num_seqs"],
        "num_tokens": tensors["num_tokens"],
        "output": torch.empty(
            (T, heads, VALUE_HEAD_DIM), dtype=torch.bfloat16, device=device
        ),
    }
    unfused_caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=8,
        heads=heads,
        num_householder=H,
    )
    _, unfused_binding = _prepare(unfused_caps, unfused_tensors)
    unfused_out = gdp_prefill.run(unfused_binding)

    # Run fused short_conv + gdp_prefill.
    fused_caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=8,
        heads=heads,
        num_householder=H,
        fuse_short_conv=True,
        conv_round_before_silu=False,
    )
    _, fused_binding = _prepare(fused_caps, tensors)
    fused_out = gdp_prefill.run(fused_binding)
    torch.cuda.synchronize()

    cos = F.cosine_similarity(
        fused_out.float().reshape(1, -1), unfused_out.float().reshape(1, -1)
    ).item()
    assert cos > 0.999999, f"cos vs unfused={cos}"
    assert (fused_out.float() - unfused_out.float()).abs().max().item() < 2e-3
    assert (tensors["recurrent_state"] - unfused_rec).abs().max().item() < 2e-3
    assert torch.equal(tensors["conv_state"], sc_state)


@pytest.mark.parametrize("v_split", (16, 32, 64))
@pytest.mark.parametrize("num_householder", (1, 2, 3, 4))
def test_gpu_fused_short_conv_vsplit_and_householder_sweep(
    v_split: int, num_householder: int
) -> None:
    require_b12x()
    device = torch.device("cuda")
    heads = 6
    seq_lens = [1, 2, 35, 67]
    T = sum(seq_lens)
    tensors = _make_fused_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=num_householder,
        max_state_slots=12,
        conv_state_width=4,
        initial_slots=[1, 2, -1, 3],
        final_slots=[4, 5, 6, 7],
        conv_slots=[1, 2, 6, 3],
        conv_fresh=[False, True, True, False],
        with_bias=(v_split == 32),
        seed=500 + v_split + num_householder,
    )
    ref_rec = tensors["recurrent_state"].clone()
    ref_conv = tensors["conv_state"].clone()
    ref_out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        ref_rec,
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["num_seqs"],
        tensors["num_tokens"],
        conv_weight=tensors["conv_weight"],
        conv_bias=tensors["conv_bias"],
        conv_state=ref_conv,
        conv_state_indices=tensors["conv_state_indices"],
        conv_state_is_fresh=tensors["conv_state_is_fresh"],
        final_state_indices=tensors["final_state_indices"],
        conv_round_before_silu=(num_householder == 2),
    )

    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=12,
        heads=heads,
        num_householder=num_householder,
        fuse_short_conv=True,
        conv_round_before_silu=(num_householder == 2),
    )
    override = GdpPrefillConfig(
        backend="cutedsl", v_split=v_split, stages=2, window_tiles=3
    )
    _, binding = _prepare(caps, tensors, override=override)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_rec).abs().max().item() < 8e-3
    assert torch.equal(tensors["conv_state"], ref_conv)


def test_gpu_fused_short_conv_3x_poisoned_cuda_graph_zero_alloc() -> None:
    """Capture multi-window fused short_conv+gdp_prefill and replay 3x with poisoned scratch."""
    require_b12x()
    device = torch.device("cuda")
    heads = 20
    H = 3
    max_tokens = 256
    max_seqs = 4
    max_slots = 12

    tensors = _make_fused_inputs(
        device=device,
        seq_lens=[37, 64, 15],
        heads=heads,
        num_householder=H,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        conv_state_width=6,
        initial_slots=[1, 2, -1],
        final_slots=[4, 5, 6],
        conv_slots=[1, 2, 6],
        conv_fresh=[False, True, True],
        seed=701,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        heads=heads,
        num_householder=H,
        fuse_short_conv=True,
    )
    override = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=4)
    _, binding = _prepare(caps, tensors, override=override)
    assert binding._state.max_windows >= 4

    with kernel_resolution_guard():
        gdp_prefill.run(binding)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdp_prefill.run(binding)
        torch.cuda.synchronize()

        gen = torch.Generator(device=device).manual_seed(702)
        replay_cases = (
            ([1, 2, 95], [1, 2, -1], [4, 5, 6], [1, 2, 6], [False, False, True]),
            (
                [0, 17, 133, 2],
                [3, -1, 4, 5],
                [7, 8, 9, 10],
                [3, 8, 4, 5],
                [False, True, False, False],
            ),
            ([205], [2], [11], [2], [False]),
        )
        for seq_lens, init_s, final_s, conv_s, fresh_s in replay_cases:
            live = sum(seq_lens)
            cu = [0]
            for sl in seq_lens:
                cu.append(cu[-1] + sl)
            while len(cu) < max_seqs + 1:
                cu.append(cu[-1])

            tensors["raw_backing"].copy_(
                _randn(
                    tensors["raw_backing"].shape,
                    device=device,
                    scale=0.35,
                    generator=gen,
                )
            )
            tensors["a"].copy_(
                _randn(tensors["a"].shape, device=device, scale=0.45, generator=gen)
            )
            tensors["b"].copy_(
                _randn(tensors["b"].shape, device=device, scale=0.65, generator=gen)
            )
            tensors["recurrent_state"].copy_(
                _randn(
                    tensors["recurrent_state"].shape,
                    device=device,
                    dtype=torch.float32,
                    scale=0.15,
                    generator=gen,
                )
            )
            tensors["conv_state"].copy_(
                _randn(
                    tensors["conv_state"].shape,
                    device=device,
                    dtype=torch.bfloat16,
                    scale=0.3,
                    generator=gen,
                )
            )
            tensors["cu_seqlens"].copy_(
                torch.tensor(cu, dtype=torch.int32, device=device)
            )
            tensors["initial_state_indices"].copy_(
                torch.tensor(
                    init_s + [-1] * (max_seqs - len(init_s)),
                    dtype=torch.int64,
                    device=device,
                )
            )
            tensors["final_state_indices"].copy_(
                torch.tensor(
                    final_s + [-1] * (max_seqs - len(final_s)),
                    dtype=torch.int64,
                    device=device,
                )
            )
            tensors["conv_state_indices"].copy_(
                torch.tensor(
                    conv_s + [-1] * (max_seqs - len(conv_s)),
                    dtype=torch.int64,
                    device=device,
                )
            )
            tensors["conv_state_is_fresh"].copy_(
                torch.tensor(
                    fresh_s + [True] * (max_seqs - len(fresh_s)),
                    dtype=torch.bool,
                    device=device,
                )
            )
            tensors["num_seqs"].fill_(len(seq_lens))
            tensors["num_tokens"].fill_(live)
            tensors["scratch"].fill_(0xA5)
            tensors["output"].fill_(float("nan"))

            ref_rec = tensors["recurrent_state"].clone()
            ref_conv = tensors["conv_state"].clone()
            ref_out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
                tensors["q"],
                tensors["k"],
                tensors["v"],
                tensors["a"],
                tensors["b"],
                tensors["A_log"],
                tensors["dt_bias"],
                ref_rec,
                tensors["cu_seqlens"],
                tensors["initial_state_indices"],
                tensors["num_seqs"],
                tensors["num_tokens"],
                conv_weight=tensors["conv_weight"],
                conv_state=ref_conv,
                conv_state_indices=tensors["conv_state_indices"],
                conv_state_is_fresh=tensors["conv_state_is_fresh"],
                final_state_indices=tensors["final_state_indices"],
            )

            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before

            assert (
                tensors["output"][:live].float() - ref_out[:live].float()
            ).abs().max().item() < 6e-3
            assert (tensors["recurrent_state"] - ref_rec).abs().max().item() < 8e-3
            assert torch.equal(tensors["conv_state"], ref_conv)


def test_gpu_fused_short_conv_pdl_bitwise_parity() -> None:
    """Verify fused short_conv + gdp_prefill with use_pdl=True matches use_pdl=False bitwise."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    H = 3
    seq_lens = [1, 2, 17, 65, 99]
    T = sum(seq_lens)
    base = _make_fused_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=12,
        conv_state_width=6,
        initial_slots=[1, 2, -1, 3, 4],
        final_slots=[5, 6, 7, 8, 9],
        conv_slots=[1, 2, 7, 3, 4],
        conv_fresh=[False, False, True, False, True],
        seed=808,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=12,
        heads=heads,
        num_householder=H,
        fuse_short_conv=True,
    )
    b_args = _bind_kwargs(base)
    query = _query_from_caps(caps, gdp_prefill.invocation_from_tensors(**b_args))
    cfg = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=4)
    layout = _materialize_layout(caps, cfg)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    progs_off = compile_prefill_kernels(layout, query, ordinal, use_pdl=False)
    progs_on = compile_prefill_kernels(layout, query, ordinal, use_pdl=True)
    assert len(progs_off) == 4 and len(progs_on) == 4

    results = {}
    (spec,) = layout.scratch_specs()
    for flag, progs in ((False, progs_off), (True, progs_on)):
        run_t = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in b_args.items()
        }
        run_t["scratch"] = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        binding = _bind(layout, **run_t)
        run_prefill(
            binding,
            programs=progs,
            scale=KEY_HEAD_DIM**-0.5,
            eps=1e-6,
            decay_lower_bound=None,
            windows=layout.max_windows,
        )
        torch.cuda.synchronize()
        results[flag] = (
            run_t["output"],
            run_t["recurrent_state"],
            run_t["conv_state"],
        )

    assert torch.equal(results[True][0], results[False][0])
    assert torch.equal(results[True][1], results[False][1])
    assert torch.equal(results[True][2], results[False][2])


def test_gpu_fused_null_state_index_fp32_weight_unaligned_and_window_gt0_start() -> (
    None
):
    """Cover Caps.null_state_index=0 conv isolation, FP32 weights, unaligned strides,
    padded conv_state strides, int32 indices, and sequences starting in window > 0."""
    require_b12x()
    device = torch.device("cuda")
    heads = 4
    H = 3
    # 6 sequences with window_tiles=3 -> later sequences start at l_begin=0 in window >= 1.
    seq_lens = [1, 2, 19, 4, 21, 3]
    T = sum(seq_lens)
    tensors = _make_fused_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=10,
        conv_state_width=4,
        packed_padding=4,  # non-multiple-of-8 -> exercises unaligned q/k/v fallback
        initial_slots=[0, 0, 2, -1, 3, 4],
        final_slots=[0, 0, 5, 6, 7, 8],
        conv_slots=[0, 0, 2, -1, 3, 4],  # two live seqs routed to null_state_index=0!
        conv_fresh=[False, False, False, False, True, False],
        with_bias=True,
        weight_dtype=torch.float32,
        indices_dtype=torch.int32,
        seed=919,
    )
    # Padded conv_state channel/slot strides (stride(1) = 6 > width = 4, padded slot stride).
    conv_dim = tensors["conv_state"].shape[1]
    padded_cs_buf = _randn(
        (10, conv_dim * 6 + 32), device=device, dtype=torch.bfloat16, scale=0.3
    )
    padded_cs = padded_cs_buf[:, : conv_dim * 6].view(10, conv_dim, 6)[:, :, :4]
    padded_cs[0].fill_(11.25)  # sentinel in null slot 0 -> must stay untouched!
    tensors["conv_state"] = padded_cs

    ref_rec = tensors["recurrent_state"].clone()
    ref_conv = tensors["conv_state"].clone()
    ref_out = gdp_prefill.reference.fused_short_conv_prefill_gdp(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        ref_rec,
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["num_seqs"],
        tensors["num_tokens"],
        conv_weight=tensors["conv_weight"],
        conv_bias=tensors["conv_bias"],
        conv_state=ref_conv,
        conv_state_indices=tensors["conv_state_indices"],
        conv_state_is_fresh=tensors["conv_state_is_fresh"],
        final_state_indices=tensors["final_state_indices"],
        null_state_index=0,
    )

    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=10,
        heads=heads,
        num_householder=H,
        null_state_index=0,
        fuse_short_conv=True,
    )
    override = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=3)
    _, binding = _prepare(caps, tensors, override=override)
    assert binding._state.max_windows >= 3
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_rec).abs().max().item() < 8e-3
    assert torch.equal(tensors["conv_state"], ref_conv)
    assert torch.all(tensors["conv_state"][0] == 11.25)
