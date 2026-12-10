"""Register-dequantizing int4_sym_g32 Rank-1 PeerSwiGLU implementation.

This module provides bit-exact int4_sym_g32 packing, unpacking, and
fused PeerSwiGLU execution:
    delta_s = w_s * SiLU(x . u_s) * v_s
for K=64 active memory slots per layer.

Canonical int4_sym_g32 layout:
- hidden_size = 7168 elements (or custom H).
- Each slot stores [u_s || v_s] (2 * hidden_size elements).
- Group size = 32 elements.
- Packed int4 bytes = hidden_size bytes:
      byte = (q0 & 0x0F) | ((q1 & 0x0F) << 4), q in [-7, 7].
- Group scales = ((2 * hidden_size) // 32) * 2 bytes of bfloat16.
- 64-byte aligned slot stride:
      slot_stride_bytes = ((raw_slot_bytes + 63) // 64) * 64.
  For H=7168: raw_slot_bytes = 7168 + 896 = 8064 bytes (exact 64-byte aligned).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

DEFAULT_HIDDEN_SIZE = 7168
DEFAULT_GROUP_SIZE = 32


def compute_slot_stride_bytes(hidden_size: int = DEFAULT_HIDDEN_SIZE, group_size: int = DEFAULT_GROUP_SIZE) -> int:
    """Compute 64-byte aligned slot stride for int4_sym_g32."""
    total_elements = 2 * hidden_size
    num_groups = total_elements // group_size
    packed_bytes = hidden_size
    scale_bytes = num_groups * 2  # bfloat16 is 2 bytes
    raw_bytes = packed_bytes + scale_bytes
    return ((raw_bytes + 63) // 64) * 64


def pack_int4_sym_g32(
    u: torch.Tensor,
    v: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> bytes:
    """Pack float vectors u and v into canonical int4_sym_g32 slot bytes.

    Args:
        u: Tensor of shape [hidden_size]
        v: Tensor of shape [hidden_size]
        group_size: Quantization group size (default 32)

    Returns:
        bytes representing the 64-byte aligned slot.
    """
    hidden_size = u.shape[-1]
    stride_bytes = compute_slot_stride_bytes(hidden_size, group_size)
    total_elements = 2 * hidden_size
    num_groups = total_elements // group_size

    # Combine u and v into flat float32 tensor
    combined = torch.cat([u.to(torch.float32).flatten(), v.to(torch.float32).flatten()], dim=0)
    groups = combined.view(num_groups, group_size)

    # Symmetric quantization per group
    max_abs = groups.abs().amax(dim=-1, keepdim=True)
    scales = max_abs / 7.0
    scales = scales.to(torch.bfloat16).to(torch.float32)
    # Avoid zero-division: zero scales result in all zero quants
    safe_scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    q = torch.clamp(torch.round(groups / safe_scales), -7, 7).to(torch.int8)
    q = torch.where(scales == 0, torch.zeros_like(q), q)

    # Pack 2 int4 values per byte: low nibble = q[2*i], high nibble = q[2*i+1]
    q_flat = q.view(-1)
    q0 = q_flat[0::2]
    q1 = q_flat[1::2]
    packed = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)).to(torch.uint8)

    # Convert scales to bfloat16 uint8 raw bytes
    scale_raw = scales.squeeze(-1).to(torch.bfloat16).view(torch.uint8)

    packed_bytes = packed.cpu().numpy().tobytes()
    scale_bytes = scale_raw.cpu().numpy().tobytes()

    slot_data = packed_bytes + scale_bytes
    if len(slot_data) < stride_bytes:
        slot_data = slot_data + b"\x00" * (stride_bytes - len(slot_data))
    return slot_data


def unpack_int4_sym_g32(
    slot_bytes_tensor: torch.Tensor,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized unpacking and dequantization of int4_sym_g32 slot bytes.

    Args:
        slot_bytes_tensor: Tensor of shape [..., slot_stride_bytes] uint8
        hidden_size: Hidden size H
        group_size: Quantization group size (default 32)

    Returns:
        tuple of (u, v) tensors of shape [..., hidden_size], float32.
    """
    total_elements = 2 * hidden_size
    num_groups = total_elements // group_size
    packed_len = hidden_size
    scale_len = num_groups * 2

    # Extract packed data and scales
    packed = slot_bytes_tensor[..., :packed_len]
    scale_bytes = slot_bytes_tensor[..., packed_len : packed_len + scale_len]

    # Vectorized unpacking of low and high nibbles
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)

    # Signed two's complement extension for 4-bit [-8, 7]
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)

    # Interleave to recover original order: [..., 2 * hidden_size]
    q_unpacked = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], total_elements)
    q_groups = q_unpacked.view(*packed.shape[:-1], num_groups, group_size).to(torch.float32)

    # Dequantize with bfloat16 scales
    scales = scale_bytes.view(torch.bfloat16).to(torch.float32).unsqueeze(-1)
    dequant = (q_groups * scales).reshape(*packed.shape[:-1], total_elements)

    u = dequant[..., :hidden_size]
    v = dequant[..., hidden_size:]
    return u, v


def peer_swiglu_forward(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rank-1 PeerSwiGLU forward pass:
        delta = sum_{s in K} w_s * SiLU(x . u_s) * v_s

    Args:
        x: Input activations of shape [..., hidden_size]
        u: Slot input vectors of shape [..., K, hidden_size]
        v: Slot output vectors of shape [..., K, hidden_size]
        weights: Optional PKM routing weights of shape [..., K]

    Returns:
        delta of shape [..., hidden_size]
    """
    # Compute inner product: x . u_s
    # x: [..., 1, H], u: [..., K, H] -> inner: [..., K]
    inner = (x.unsqueeze(-2) * u).sum(dim=-1)
    act = F.silu(inner)

    if weights is not None:
        act = act * weights

    # delta = sum_s act_s * v_s -> [..., H]
    delta = (act.unsqueeze(-1) * v).sum(dim=-2)
    return delta


def fused_peer_swiglu_int4(
    x: torch.Tensor,
    raw_slot_bytes: torch.Tensor,
    weights: torch.Tensor | None = None,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Fused dequantization + PeerSwiGLU execution.

    Args:
        x: Input activations [..., hidden_size]
        raw_slot_bytes: Slot byte buffer [..., K, slot_stride_bytes]
        weights: Optional slot routing weights [..., K]
        hidden_size: Hidden size H
        group_size: Group size (32)

    Returns:
        delta of shape [..., hidden_size]
    """
    orig_dtype = x.dtype
    # Unpack slot weights
    u, v = unpack_int4_sym_g32(raw_slot_bytes, hidden_size=hidden_size, group_size=group_size)
    u = u.to(dtype=orig_dtype)
    v = v.to(dtype=orig_dtype)

    delta = peer_swiglu_forward(x, u, v, weights=weights)
    return delta.to(dtype=orig_dtype)
