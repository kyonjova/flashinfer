# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession compilation and retained execution for fused QK-Norm/RoPE/NVFP4 KV writes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import from_dlpack

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import run_compiled
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._impl import (
    _check_no_illegal_aliasing,
    _check_tensor_layout,
    compile_fused_rope_nvfp4_kv_write,
    fused_rope_nvfp4_kv_operands,
)
from ._tuning import FusedRopeNvfp4KvQuery, TUNING


@program_cache(scope="preparation")
def compile_kernel(payload, ordinal):
    q = FusedRopeNvfp4KvQuery(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_rope_nvfp4_kv_write(
            num_q_heads=q.num_q_heads,
            num_kv_heads=q.num_kv_heads,
            head_dim=q.head_dim,
            rope_dim=q.rope_dim,
            page_size=q.page_size,
            rope_interleaved=q.rope_interleaved,
            has_qk_norm=q.has_qk_norm,
            norm_weight_bf16=q.norm_weight_bf16,
            norm_unit_offset=q.norm_unit_offset,
            kv_4o6_v=q.kv_4o6_v,
            use_pdl=q.use_pdl,
            device=ordinal,
        )


@dataclass(frozen=True)
class PreparedFusedRopeNvfp4Kv:
    query: FusedRopeNvfp4KvQuery
    device: torch.device
    program: object

    def run(
        self,
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_out: torch.Tensor,
        k_cache: torch.Tensor,
        k_scales: torch.Tensor,
        v_cache: torch.Tensor,
        v_scales: torch.Tensor,
        slot_mapping: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
        mscale: float = 1.0,
    ) -> None:
        q = self.query
        if (q_norm_weight is None) != (k_norm_weight is None):
            raise ValueError(
                "q_norm_weight and k_norm_weight must both be provided or both be None"
            )
        has_qk_norm = q_norm_weight is not None
        if has_qk_norm != q.has_qk_norm:
            raise ValueError(f"prepared has_qk_norm={q.has_qk_norm}, got {has_qk_norm}")
        if not math.isfinite(float(eps)) or float(eps) < 0.0:
            raise ValueError(f"eps must be finite and non-negative, got {eps!r}")
        if not math.isfinite(float(mscale)):
            raise ValueError(f"mscale must be finite, got {mscale!r}")

        tokens = int(query.shape[0])
        if (
            tuple(query.shape) != (tokens, q.num_q_heads, q.head_dim)
            or tuple(q_out.shape) != (tokens, q.num_q_heads, q.head_dim)
            or tuple(key.shape) != (tokens, q.num_kv_heads, q.head_dim)
            or tuple(value.shape) != (tokens, q.num_kv_heads, q.head_dim)
        ):
            raise ValueError("query/key/value/q_out shapes differ from preparation")
        pages = int(k_cache.shape[0])
        if (
            tuple(k_cache.shape)
            != (pages, q.page_size, q.num_kv_heads, q.head_dim // 2)
            or tuple(v_cache.shape)
            != (pages, q.page_size, q.num_kv_heads, q.head_dim // 2)
            or tuple(k_scales.shape)
            != (pages, q.page_size, q.num_kv_heads, q.head_dim // 16)
            or tuple(v_scales.shape)
            != (pages, q.page_size, q.num_kv_heads, q.head_dim // 16)
        ):
            raise ValueError("NVFP4 KV cache/scale shapes differ from preparation")
        if tuple(slot_mapping.shape) != (tokens,) or tuple(positions.shape) != (
            tokens,
        ):
            raise ValueError("slot_mapping and positions must have shape (tokens,)")
        if tuple(inv_freq.shape) != (q.rope_dim // 2,):
            raise ValueError(
                f"inv_freq shape {tuple(inv_freq.shape)} does not match ({q.rope_dim // 2},)"
            )

        _check_tensor_layout(
            "query",
            query,
            device=self.device,
            rank=3,
            align=16,
            dtypes=(torch.bfloat16,),
        )
        _check_tensor_layout(
            "key", key, device=self.device, rank=3, align=16, dtypes=(torch.bfloat16,)
        )
        _check_tensor_layout(
            "value",
            value,
            device=self.device,
            rank=3,
            align=16,
            dtypes=(torch.bfloat16,),
        )
        _check_tensor_layout(
            "q_out",
            q_out,
            device=self.device,
            rank=3,
            align=16,
            dtypes=(torch.bfloat16,),
        )
        _check_tensor_layout(
            "k_cache",
            k_cache,
            device=self.device,
            rank=4,
            align=8,
            dtypes=(torch.uint8,),
        )
        _check_tensor_layout(
            "v_cache",
            v_cache,
            device=self.device,
            rank=4,
            align=8,
            dtypes=(torch.uint8,),
        )
        _check_tensor_layout(
            "k_scales",
            k_scales,
            device=self.device,
            rank=4,
            align=1,
            dtypes=(torch.uint8, torch.float8_e4m3fn),
        )
        _check_tensor_layout(
            "v_scales",
            v_scales,
            device=self.device,
            rank=4,
            align=1,
            dtypes=(torch.uint8, torch.float8_e4m3fn),
        )
        _check_tensor_layout(
            "slot_mapping",
            slot_mapping,
            device=self.device,
            rank=1,
            align=8,
            dtypes=(torch.int64,),
        )
        _check_tensor_layout(
            "positions",
            positions,
            device=self.device,
            rank=1,
            align=8,
            dtypes=(torch.int64,),
        )
        _check_tensor_layout(
            "inv_freq",
            inv_freq,
            device=self.device,
            rank=1,
            align=4,
            dtypes=(torch.float32,),
        )
        if has_qk_norm:
            assert q_norm_weight is not None and k_norm_weight is not None
            w_dtypes = (torch.bfloat16,) if q.norm_weight_bf16 else (torch.float32,)
            if tuple(q_norm_weight.shape) != (q.head_dim,) or tuple(
                k_norm_weight.shape
            ) != (q.head_dim,):
                raise ValueError(
                    f"q_norm_weight/k_norm_weight must have shape ({q.head_dim},)"
                )
            _check_tensor_layout(
                "q_norm_weight",
                q_norm_weight,
                device=self.device,
                rank=1,
                align=16,
                dtypes=w_dtypes,
            )
            _check_tensor_layout(
                "k_norm_weight",
                k_norm_weight,
                device=self.device,
                rank=1,
                align=16,
                dtypes=w_dtypes,
            )

        _check_no_illegal_aliasing(
            query=query,
            key=key,
            value=value,
            q_out=q_out,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slot_mapping,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
        )

        if tokens == 0:
            return

        tensors = {
            "query": query,
            "key": key,
            "value": value,
            "q_out": q_out,
            "k_cache": k_cache,
            "k_scales": k_scales.view(torch.uint8),
            "v_cache": v_cache,
            "v_scales": v_scales.view(torch.uint8),
            "slot_mapping": slot_mapping,
            "positions": positions,
            "inv_freq": inv_freq,
            "q_norm_weight": q_norm_weight if has_qk_norm else inv_freq,
            "k_norm_weight": k_norm_weight if has_qk_norm else inv_freq,
        }
        ops = fused_rope_nvfp4_kv_operands(
            has_qk_norm=q.has_qk_norm,
            norm_weight_bf16=q.norm_weight_bf16,
        )
        dl_args = []
        for name, _, dtype, align in ops:
            tensor = tensors[name]
            converted = from_dlpack(tensor, assumed_align=align)
            converted.element_type = dtype
            dl_args.append(converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1))

        with torch.cuda.device(self.device):
            run_compiled(
                self.program,
                (
                    *dl_args,
                    Float32(eps),
                    Float32(mscale),
                    Int32(tokens),
                    current_cuda_stream(),
                ),
            )


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be fused_rope_nvfp4_kv.Caps")
    if invocation:
        raise ValueError(
            "fused QK-norm/RoPE/NVFP4 KV write declarations carry no invocation metadata"
        )
    has_qk_norm = bool(caps.has_qk_norm)
    query = FusedRopeNvfp4KvQuery(
        num_q_heads=caps.num_q_heads,
        num_kv_heads=caps.num_kv_heads,
        head_dim=caps.head_dim,
        rope_dim=caps.rope_dim,
        page_size=caps.page_size,
        rope_interleaved=bool(caps.rope_interleaved),
        has_qk_norm=has_qk_norm,
        norm_weight_bf16=bool(caps.norm_weight_bf16) if has_qk_norm else False,
        norm_unit_offset=bool(caps.norm_unit_offset) if has_qk_norm else False,
        kv_4o6_v=bool(caps.kv_4o6_v),
        use_pdl=bool(caps.use_pdl),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.fused_rope_nvfp4_kv._preparation:compile_kernel",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        program = compile_kernel(TUNING.encode_query(query), detected.ordinal)
        load_programs(program)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedFusedRopeNvfp4Kv(query, cuda_device, program),
            program,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
