"""CPU / SM120-PTX verification for Fix 1: b12x MoE router & activation exact IEEE math."""

from __future__ import annotations

import ast
import inspect
import re

import numpy as np
import pytest
import triton
from triton.backends.compiler import GPUTarget

_FTZ_OPCODE_RE = re.compile(r"\b[a-z0-9_.]+\.ftz[a-z0-9_.]*\b")


def _compile_route_topk_sm120(
    *,
    score_func: str,
    block_e: int = 512,
    top_k: int = 6,
    topk_block: int = 8,
    renormalize: bool = True,
    has_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = True,
    logits_dtype: str = "*fp32",
    use_pdl: bool = True,
):
    from b12x.moe._shared.routing import _route_topk_triton_kernel

    src = triton.compiler.ASTSource(
        fn=_route_topk_triton_kernel,
        signature={
            "logits_ptr": logits_dtype,
            "topk_logits_ptr": "*fp32",
            "topk_ids_ptr": "*i32",
            "topk_weights_ptr": "*fp32",
            "correction_bias_ptr": "*fp32",
            "image_correction_bias_ptr": "*fp32",
            "image_mask_ptr": "*i1" if has_image_bias else "*fp32",
            "logits_row_stride": "i64",
            "topk_row_stride": "i64",
            "ids_row_stride": "i64",
            "weights_row_stride": "i64",
            "correction_bias_stride": "i64",
            "image_correction_bias_stride": "i64",
            "image_mask_stride": "i64",
            "routed_scaling_factor": "fp32",
            "num_experts": "i32",
            "num_valid_tokens_ptr": "*i32",
        },
        constexprs={
            "BLOCK_E": block_e,
            "TOP_K": top_k,
            "TOPK_BLOCK": topk_block,
            "RENORMALIZE": renormalize,
            "SCORE_FUNC": score_func,
            "HAS_CORRECTION_BIAS": has_bias,
            "HAS_IMAGE_BIAS": has_image_bias,
            "HAS_VALID_TOKENS": has_valid_tokens,
            "USE_PDL": use_pdl,
        },
    )
    return triton.compile(
        src,
        target=GPUTarget("cuda", 120, 32),
        options={
            "num_warps": 4 if block_e <= 512 else 8,
            "enable_reflect_ftz": False,
        },
    )


@pytest.mark.parametrize(
    "score_func,block_e,top_k,topk_block,has_bias,has_image_bias,renormalize,use_pdl",
    [
        (
            "sqrtsoftplus",
            512,
            6,
            8,
            True,
            False,
            True,
            True,
        ),  # DS4.1 Target E=384, K=6 (PDL producer)
        (
            "sqrtsoftplus",
            512,
            6,
            8,
            True,
            False,
            True,
            False,
        ),  # DS4.1 Target E=384, K=6 (no PDL)
        (
            "sqrtsoftplus",
            512,
            6,
            8,
            True,
            True,
            True,
            True,
        ),  # DS4.1 Target + Image Bias
        ("sqrtsoftplus", 128, 3, 4, True, False, True, True),  # DSpark Draft E=128, K=3
        ("sigmoid", 512, 6, 8, True, False, True, True),
        ("softmax", 512, 6, 8, True, False, True, True),
        (
            "softmax",
            512,
            6,
            8,
            True,
            False,
            False,
            False,
        ),  # Biased softmax, RENORMALIZE=False
        ("softmax", 512, 6, 8, False, False, True, True),
        ("sqrtsoftplus", 512, 6, 8, True, False, False, True),  # RENORMALIZE=False
    ],
)
def test_route_topk_triton_sm120_exact_ieee_and_ftz_off_cpu(
    score_func: str,
    block_e: int,
    top_k: int,
    topk_block: int,
    has_bias: bool,
    has_image_bias: bool,
    renormalize: bool,
    use_pdl: bool,
) -> None:
    """Real _route_topk_triton_kernel (FP32 logits) emits exact IEEE math, producer-only PDL, and zero non-ex2 FTZ."""
    compiled = _compile_route_topk_sm120(
        score_func=score_func,
        block_e=block_e,
        top_k=top_k,
        topk_block=topk_block,
        has_bias=has_bias,
        has_image_bias=has_image_bias,
        renormalize=renormalize,
        logits_dtype="*fp32",
        use_pdl=use_pdl,
    )
    ttir = compiled.asm["ttir"]
    ptx = compiled.asm["ptx"]

    # Producer-only PDL: must NOT enable consumer launch_pdl without gdc_wait!
    assert compiled.metadata.launch_pdl is False
    assert ("griddepcontrol.launch_dependents" in ptx) is use_pdl
    assert "sqrt.approx" not in ptx
    assert "div.full.f32" not in ptx

    # Every .ftz PTX instruction must be strictly range-reduced ex2.approx.ftz.f32.
    bad_ftz = {op for op in _FTZ_OPCODE_RE.findall(ptx) if op != "ex2.approx.ftz.f32"}
    assert not bad_ftz, f"Unexpected FTZ opcodes in PTX: {sorted(bad_ftz)}"

    assert "__nv_expf" in ttir
    assert (
        "0f3FB8AA3B" in ptx and "0f32A57060" in ptx
    )  # Cody-Waite log2(e) hi/lo in __nv_expf
    if score_func == "sqrtsoftplus":
        assert "__nv_log1pf" in ttir
        assert "sqrt.rn.f32" in ptx
    if renormalize or score_func == "sigmoid" or (score_func == "softmax" and has_bias):
        assert "div.rn.f32" in ptx
    if score_func == "softmax" and has_bias and not renormalize:
        # Biased softmax must not guard denom > 0.0 / scrub NaN to 0.0
        assert "setp.gt.f32" not in ptx


@pytest.mark.parametrize("activation", ["silu", "swigluoai_uninterleave", "geglu"])
def test_token_outer_gemm_route_pack_and_blockscaled_quantize_sm120_ptx_cpu(
    activation: str,
) -> None:
    """_token_outer._gemm, _token_outer._route_quant_pack, and blockscaled._quantize lower to exact IEEE PTX."""
    from b12x.gemm.blockscaled import _quantize as bs_quant
    from b12x.moe.fused_moe import _token_outer

    src_gemm = triton.compiler.ASTSource(
        fn=_token_outer._gemm,
        signature={
            "A": "*u8",
            "AS": "*u8",
            "AO": "*fp32",
            "W": "*u8",
            "WS": "*u8",
            "Alpha": "*fp32",
            "Rows": "*i32",
            "Counts": "*i32",
            "TaskExpert": "*i32",
            "TaskBegin": "*i32",
            "Y": "*bf16",
            "M": "i32",
        },
        constexprs={
            "K": 128,
            "N": 128,
            "TopK": 6,
            "Capacity": 128,
            "BM": 16,
            "BN": 64,
            "BK": 128,
            "FC1": True,
            "GateFirst": True,
            "Activation": activation,
            "Limit": None,
            "SiluAlpha": 1.702,
            "SiluBeta": 1.0,
            "ClampAfter": False,
        },
    )
    compiled_g = triton.compile(
        src_gemm,
        target=GPUTarget("cuda", 120, 32),
        options={
            "num_warps": 4,
            "enable_fp_fusion": False,
            "enable_reflect_ftz": False,
        },
    )
    assert "__nv_expf" in compiled_g.asm["ttir"]
    ptx_g = compiled_g.asm["ptx"]
    assert "0f3FB8AA3B" in ptx_g and "0f32A57060" in ptx_g
    assert "div.rn.f32" in ptx_g
    assert "div.full.f32" not in ptx_g
    assert not {
        op for op in _FTZ_OPCODE_RE.findall(ptx_g) if op != "ex2.approx.ftz.f32"
    }

    if activation == "silu":
        src_rqp = triton.compiler.ASTSource(
            fn=_token_outer._route_quant_pack,
            signature={
                "X": "*bf16",
                "Q": "*u8",
                "S": "*fp8e4nv",
                "Outer": "*fp32",
                "Logits": "*fp32",
                "Selected": "*fp32",
                "Ids": "*i32",
                "Weights": "*fp32",
                "Correction": "*fp32",
                "ImageBias": "*fp32",
                "ImageMask": "*i1",
                "LiveCount": "*i32",
                "Counts": "*i32",
                "Rows": "*i32",
                "Valid": "*u8",
            },
            constexprs={
                "K": 128,
                "E": 384,
                "TopK": 6,
                "Capacity": 128,
                "Score": "sqrtsoftplus",
                "Renormalize": True,
                "Scale": 1.0,
                "HasCorrection": True,
                "HasImageBias": False,
                "HasLiveCount": True,
            },
        )
        compiled_rqp = triton.compile(
            src_rqp,
            target=GPUTarget("cuda", 120, 32),
            options={
                "num_warps": 8,
                "enable_fp_fusion": False,
                "enable_reflect_ftz": False,
            },
        )
        assert "__nv_expf" in compiled_rqp.asm["ttir"]
        assert "__nv_log1pf" in compiled_rqp.asm["ttir"]
        ptx_rqp = compiled_rqp.asm["ptx"]
        assert "0f3FB8AA3B" in ptx_rqp and "0f32A57060" in ptx_rqp
        assert "sqrt.rn.f32" in ptx_rqp and "div.rn.f32" in ptx_rqp
        assert "sqrt.approx" not in ptx_rqp and "div.full.f32" not in ptx_rqp
        bad_rqp_ftz = {
            op
            for op in _FTZ_OPCODE_RE.findall(ptx_rqp)
            if op not in ("ex2.approx.ftz.f32", "rcp.approx.ftz.f32")
        }
        assert not bad_rqp_ftz, (
            f"Unexpected FTZ opcodes in _route_quant_pack: {sorted(bad_rqp_ftz)}"
        )

        for fp4_mode, group_sz in ((True, 16), (False, 32)):
            src_q = triton.compiler.ASTSource(
                fn=bs_quant._quantize,
                signature={
                    "X": "*bf16",
                    "Q": "*u8" if fp4_mode else "*fp8e4nv",
                    "S": "*u8",
                    "AG": "*fp32",
                    "WG": "*fp32",
                    "ALPHA": "*fp32",
                    "M": "i32",
                },
                constexprs={
                    "INPUT_K": 256,
                    "K": 256,
                    "FP4": fp4_mode,
                    "RECIPROCAL": False,
                    "GROUP": group_sz,
                    "CHUNKS": 4,
                    "SWIGLU": True,
                    "PAD_SCALE_ROWS": True,
                    "SWIGLU_LIMIT": None,
                    "ROUND_SILU": True,
                },
            )
            compiled_q = triton.compile(
                src_q,
                target=GPUTarget("cuda", 120, 32),
                options={
                    "num_warps": 4,
                    "enable_fp_fusion": False,
                    "enable_reflect_ftz": False,
                },
            )
            assert "__nv_expf" in compiled_q.asm["ttir"]
            ptx_q = compiled_q.asm["ptx"]
            assert "0f3FB8AA3B" in ptx_q and "0f32A57060" in ptx_q
            assert "div.rn.f32" in ptx_q
            assert "div.full.f32" not in ptx_q
            bad_q_ftz = {
                op for op in _FTZ_OPCODE_RE.findall(ptx_q) if op != "ex2.approx.ftz.f32"
            }
            assert not bad_q_ftz, (
                f"Unexpected FTZ opcodes in blockscaled._quantize: {sorted(bad_q_ftz)}"
            )


def test_router_and_activation_ast_invariants_cpu() -> None:
    """Forbid approximate Triton ops / raw float Div, verify CuTeDSL butterfly + spec v2, PDL safety, and _wo_router."""
    from b12x.decode import _wo_router
    from b12x.gemm.blockscaled import _quantize as bs_quant
    from b12x.gemm.blockscaled import api as bs_api
    from b12x.moe._shared import routing
    from b12x.moe.fused_moe import _preparation, _token_outer

    def _assert_no_approx_triton_ops(fn) -> None:
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("exp", "sqrt", "sigmoid", "rsqrt"):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "tl"
                    ):
                        raise AssertionError(
                            f"Approximate tl.{node.func.attr} forbidden in {fn.__name__}"
                        )
                    if (
                        isinstance(node.func.value, ast.Attribute)
                        and node.func.value.attr == "math"
                    ):
                        raise AssertionError(
                            f"Approximate tl.math.{node.func.attr} forbidden in {fn.__name__}"
                        )

    # 1. _route_topk_values: no approx ops, no raw `/`, and biased-softmax scores = tl.math.div_rn(exp_logits, denom)
    route_src = inspect.getsource(routing._route_topk_values.fn)
    route_tree = ast.parse(route_src)
    _assert_no_approx_triton_ops(routing._route_topk_values.fn)
    for node in ast.walk(route_tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(
                "Raw `/` division forbidden in _route_topk_values; use tl.math.div_rn"
            )
    biased_if = next(
        (
            n
            for n in ast.walk(route_tree)
            if isinstance(n, ast.If)
            and ast.unparse(n.test) == "HAS_CORRECTION_BIAS or HAS_IMAGE_BIAS"
        ),
        None,
    )
    assert biased_if is not None
    # AST-verify biased softmax assigns scores directly via tl.math.div_rn(exp_logits, denom)
    # with no nested reassignments or tl.where(..., 0.0) NaN-scrubbing guards anywhere in its body.
    biased_body_nodes = [node for stmt in biased_if.body for node in ast.walk(stmt)]
    scores_assigns = [
        st
        for st in biased_body_nodes
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == "scores"
    ]
    assert len(scores_assigns) == 1
    assert (
        ast.unparse(scores_assigns[0].value) == "tl.math.div_rn(exp_logits, denom)"
    ), (
        f"Biased softmax must compute scores directly without NaN->0.0 guard; got {ast.unparse(scores_assigns[0].value)}"
    )
    where_targets = [
        st.targets[0].id
        for st in biased_body_nodes
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and "tl.where" in ast.unparse(st.value)
    ]
    assert where_targets == ["exp_logits"], (
        f"Unexpected tl.where guards in biased softmax: {where_targets}"
    )

    # 2. _token_outer._gemm and blockscaled._quantize: no approx ops, SWIGLU activation uses div_rn (not raw /)
    _assert_no_approx_triton_ops(_token_outer._gemm.fn)
    _assert_no_approx_triton_ops(bs_quant._quantize.fn)
    quant_tree = ast.parse(inspect.getsource(bs_quant._quantize.fn))
    swiglu_if = next(
        (
            n
            for n in ast.walk(quant_tree)
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Name)
            and n.test.id == "SWIGLU"
        ),
        None,
    )
    assert swiglu_if is not None
    swiglu_src = ast.unparse(swiglu_if)
    assert "tl.math.div_rn" in swiglu_src and "libdevice.exp" in swiglu_src
    for node in ast.walk(swiglu_if):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(
                "Raw `/` division forbidden in blockscaled._quantize SWIGLU activation"
            )

    # 3. _WarpRouteTopK384K6Kernel: descending 4 >> stage SHFL.BFLY + KernelCompileSpec v2
    cute_src = inspect.getsource(routing._WarpRouteTopK384K6Kernel._route_valid_token)
    assert "offset=4 >> stage" in cute_src
    assert "offset=1 << stage" not in cute_src
    routing_mod_src = inspect.getsource(routing)
    assert (
        'KernelCompileSpec.from_key("moe.cute_route_topk_hist", 2, key)'
        in routing_mod_src
    )
    assert (
        'KernelCompileSpec.from_key("moe.cute_route_topk", 2, key)' in routing_mod_src
    )

    # Verify descending butterfly tree matches Triton 4 -> 2 -> 1 on counterexample [23, 21, 21, 21, 21, 21]
    logits = np.array([23.0, 21.0, 21.0, 21.0, 21.0, 21.0], dtype=np.float32)
    scores = np.sqrt(
        np.maximum(logits, np.float32(0.0)) + np.log1p(np.exp(-np.abs(logits)))
    ).astype(np.float32)
    lanes = np.zeros(8, dtype=np.float32)
    lanes[:6] = scores
    s = lanes.copy()
    for offset in (4, 2, 1):
        s = (s + s[np.arange(8) ^ offset]).astype(np.float32)
    expected = np.float32(
        np.float32(np.float32(scores[0] + scores[4]) + scores[2])
        + np.float32(np.float32(scores[1] + scores[5]) + scores[3])
    )
    assert s[0].view(np.uint32) == expected.view(np.uint32)

    # 4. Per-call-site AST check: enable_reflect_ftz=False at every target warmup/launch, NO launch_pdl on _route_topk_kernel
    prep_src = inspect.getsource(_preparation.compile_route_topk)
    assert "enable_reflect_ftz=False" in prep_src
    assert "launch_pdl" not in prep_src
    eager_src = inspect.getsource(routing.route_topk)
    assert "enable_reflect_ftz=False" in eager_src
    assert "launch_pdl" not in eager_src

    tok_compile_tree = ast.parse(inspect.getsource(_token_outer.compile_programs))
    warmup_ftz: dict[str, list[bool]] = {"_gemm": [], "_route_quant_pack": []}
    for node in ast.walk(tok_compile_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "warmup"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in warmup_ftz
        ):
            kw = next((k for k in node.keywords if k.arg == "enable_reflect_ftz"), None)
            warmup_ftz[node.func.value.id].append(
                bool(
                    kw is not None
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                )
            )
    for name, flags in warmup_ftz.items():
        assert flags and all(flags), (
            f"Every {name}.warmup call must pass enable_reflect_ftz=False: {flags}"
        )
    assert "enable_reflect_ftz=False" in inspect.getsource(bs_quant.launch)
    assert '"enable_reflect_ftz", False' in inspect.getsource(bs_api.quantize_warmup)

    # 5. _wo_router.py must not contain any fastmath=True calls
    wo_src = inspect.getsource(_wo_router)
    assert "fastmath=True" not in wo_src
