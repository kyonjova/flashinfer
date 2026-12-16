# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession compilation and retained execution for SM120 fused MoE combine+norm."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from cutlass import BFloat16, Float32, Float64, Int32

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import run_compiled
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from .._fused_moe_combine_norm import (
    FusedMoeCombineResidualNormKernel,
    _pointer,
    _validate_tensor,
)
from ._tuning import FusedMoeCombineNormQuery, TUNING


def _torch_dtype_from_name(name: str) -> torch.dtype:
    return torch.float32 if name == "float32" else torch.bfloat16


def _kernel_key(q: FusedMoeCombineNormQuery) -> tuple[object, ...]:
    w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
    return (
        q.has_shared_expert,
        q.has_residual,
        q.hidden_size,
        q.top_k,
        q.norm_dtype,
        str(w_dtype),
        q.use_pdl,
        q.fast_math,
    )


@program_cache(scope="preparation")
def compile_combine_norm(payload, ordinal):
    q = FusedMoeCombineNormQuery(**dict(payload))
    kernel = FusedMoeCombineResidualNormKernel(
        q.hidden_size,
        q.top_k,
        norm_dtype=q.norm_dtype,
        use_pdl=q.use_pdl,
        fast_math=q.fast_math,
    )
    w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
    device = torch.device("cuda", int(ordinal))
    with torch.cuda.device(device):
        return kernel._compile(device, w_dtype, _kernel_key(q))


@dataclass(frozen=True)
class PreparedMoeCombineNorm:
    query: FusedMoeCombineNormQuery
    device: torch.device
    program: object

    def run(
        self,
        expert_outputs: torch.Tensor,
        unpermute_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        shared_expert: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> torch.Tensor:
        q = self.query
        if (shared_expert is not None) != q.has_shared_expert:
            raise ValueError(
                f"prepared has_shared_expert={q.has_shared_expert}, got {shared_expert is not None}"
            )
        if (residual is not None) != q.has_residual:
            raise ValueError(
                f"prepared has_residual={q.has_residual}, got {residual is not None}"
            )
        rows = int(unpermute_indices.shape[0]) if unpermute_indices.ndim == 2 else 0
        shape = (rows, q.top_k)
        _validate_tensor(
            unpermute_indices,
            "unpermute_indices",
            device=self.device,
            dtype=torch.int32,
            shape=shape,
        )
        _validate_tensor(
            expert_weights,
            "expert_weights",
            device=self.device,
            dtype=torch.float32,
            shape=shape,
        )
        _validate_tensor(
            expert_outputs,
            "expert_outputs",
            device=self.device,
            dtype=torch.bfloat16,
            shape=(rows * q.top_k, q.hidden_size),
        )
        _validate_tensor(
            output,
            "output",
            device=self.device,
            dtype=torch.bfloat16,
            shape=(rows, q.hidden_size),
        )
        if not 0 < rows * q.top_k < 2**31:
            raise ValueError("the routed row count must fit a positive signed int32")
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("eps must be finite and nonnegative")
        for tensor, name in ((shared_expert, "shared_expert"), (residual, "residual")):
            if tensor is not None:
                _validate_tensor(
                    tensor,
                    name,
                    device=self.device,
                    dtype=torch.bfloat16,
                    shape=(rows, q.hidden_size),
                )
        expected_w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
        if q.norm_dtype is None:
            if norm_weight is not None:
                raise ValueError("norm_weight requires norm_dtype='fp32' or 'fp64'")
        else:
            if norm_weight is None:
                raise ValueError("norm_weight is required when RMSNorm is enabled")
            _validate_tensor(
                norm_weight,
                "norm_weight",
                device=self.device,
                dtype=expected_w_dtype,
                shape=(q.hidden_size,),
            )

        for src in (
            expert_outputs,
            unpermute_indices,
            expert_weights,
            shared_expert,
            residual,
            norm_weight,
        ):
            if src is None or output.nbytes == 0 or src.nbytes == 0:
                continue
            start = output.data_ptr()
            end = start + output.nbytes
            src_start = src.data_ptr()
            src_end = src_start + src.nbytes
            if start < src_end and src_start < end:
                raise ValueError("output must not overlap an input")

        shared = output if shared_expert is None else shared_expert
        residual_tensor = output if residual is None else residual
        weight = output if norm_weight is None else norm_weight
        with torch.cuda.device(self.device):
            run_compiled(
                self.program,
                (
                    _pointer(expert_outputs, BFloat16),
                    _pointer(unpermute_indices, Int32),
                    _pointer(expert_weights, Float32),
                    _pointer(shared, BFloat16),
                    _pointer(residual_tensor, BFloat16),
                    _pointer(
                        weight,
                        Float32 if expected_w_dtype == torch.float32 else BFloat16,
                    ),
                    _pointer(output, BFloat16),
                    Int32(rows),
                    Float64(eps),
                    current_cuda_stream(),
                ),
            )
        return output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be moe.combine_norm.Caps")
    if invocation:
        raise ValueError("moe.combine_norm declarations carry no invocation metadata")
    norm_weight_dtype = (
        str(caps.norm_weight_dtype).removeprefix("torch.")
        if caps.norm_dtype is not None
        else "bfloat16"
    )
    query = FusedMoeCombineNormQuery(
        hidden_size=caps.hidden_size,
        top_k=caps.top_k,
        has_shared_expert=bool(caps.has_shared_expert),
        has_residual=bool(caps.has_residual),
        norm_dtype=caps.norm_dtype,
        norm_weight_dtype=norm_weight_dtype,
        use_pdl=bool(caps.use_pdl),
        fast_math=bool(caps.fast_math),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.moe.combine_norm._preparation:compile_combine_norm",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        program = compile_combine_norm(TUNING.encode_query(query), detected.ordinal)
        load_programs(program)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedMoeCombineNorm(query, cuda_device, program),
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
