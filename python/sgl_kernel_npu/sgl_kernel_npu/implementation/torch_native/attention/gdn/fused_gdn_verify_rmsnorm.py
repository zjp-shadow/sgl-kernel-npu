"""Pure PyTorch FP32 reference for 3-in-1 GDN Speculative Verify + Gated RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .fused_gdn_verify import fused_conv1d_gdn_verify


def fused_gdn_verify_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    batch_size: int,
    k_ver: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    scale: Optional[float] = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    query_start_loc: Optional[torch.Tensor] = None,
    workspace=None,
    linear_layer_idx: int = 0,
):
    """Exact FP32 reference: fused_conv1d_gdn_verify + RMSNorm(o, norm_weight, norm_eps) * gate(z)."""
    act = str(activation).lower()
    if act not in ("silu", "swish", "sigmoid"):
        raise ValueError(f"Unsupported activation: {activation!r}")

    dev = qkvz.device
    if batch_size == 0:
        return (
            torch.empty((0, num_v_heads * head_dim), dtype=qkvz.dtype, device=dev),
            torch.empty(
                (0, k_ver, num_k_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty(
                (0, k_ver, num_v_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty((0, k_ver, num_v_heads), dtype=torch.float32, device=dev),
        )

    core_out, rec_k, rec_v, rec_g = fused_conv1d_gdn_verify(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        eps=eps,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
    )

    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    x = core_out.view(batch_size * k_ver, num_v_heads, head_dim).float()
    if scale is not None:
        default_scale = float(head_dim**-0.5)
        if float(scale) != default_scale:
            x = x * (float(scale) / default_scale)
    z = (
        qkvz[: batch_size * k_ver, qkv_dim : qkv_dim + num_v_heads * head_dim]
        .view(batch_size * k_ver, num_v_heads, head_dim)
        .float()
    )
    rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
    gate = torch.sigmoid(z) if act == "sigmoid" else F.silu(z)
    y = (x * rstd) * norm_weight.float()[None, None, :] * gate

    # Mask padded / empty slots deterministically to zero (isolating NaN/Inf in padded z)
    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= batch_size + 1
    )
    valid = cache_indices[:batch_size] >= 0
    if has_qsl:
        valid = valid & (
            query_start_loc[1 : batch_size + 1] > query_start_loc[:batch_size]
        )
    y = y.view(batch_size, k_ver, num_v_heads, head_dim)
    y = torch.where(valid[:, None, None, None], y, torch.zeros_like(y))
    out = y.reshape(batch_size * k_ver, num_v_heads * head_dim).to(qkvz.dtype)
    return out, rec_k, rec_v, rec_g
