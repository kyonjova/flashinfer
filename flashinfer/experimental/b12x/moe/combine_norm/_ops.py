# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared SM120 fused MoE combine + residual + RMSNorm."""

from __future__ import annotations

import torch

from b12x.preparation.types import plan_from_handle, require_prepared


@torch.library.custom_op(
    "b12x::fused_moe_combine_residual_norm",
    mutates_args=("output",),
)
def fused_moe_combine_residual_norm_op(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "moe.combine_norm", expert_outputs.device).run(
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
    )


@fused_moe_combine_residual_norm_op.register_fake
def _fused_moe_combine_residual_norm_fake(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    pass
