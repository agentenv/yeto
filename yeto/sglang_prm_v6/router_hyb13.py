"""Stage-1 Hyb1+3 Router, Stage-2 Lookahead PKM, and Stability Controls.

This module implements:
1. Stage-1 Hyb1+3 causal per-turn router:
   - IDF weighting + SoftWhite + Sinkhorn clustering.
   - M = 256 Banks, top_m = 4 selected banks per turn.
   - [System + Tool Schemas] PRM = OFF forced zero output.
   - Per-turn conditioning window [turn_start, turn_prompt_end)
     using the last up to 2048 content tokens, locked once when
     a turn begins so decode tokens in that turn reuse the exact 4 Bank IDs.
   - Multiple turns: historical turns are strictly immutable.
2. Stage-2 Lookahead Delta_L = 2 PKM addressing:
   - 16 mounted layers: (27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87).
   - Input: q_proj(unit_rms(h_{l-2}.detach())).
   - 8-head 194x194 PKM grid (37,636 slots per bank).
   - 16 slots per hit bank -> K = 64 slots total per layer per token.
3. Frozen CausalMeanCenterer:
   - Inference-time running mean deduction.
4. Dual 0.50 * RMS soft-capping:
   - Single-layer 0.50 * RMS(y_mlp) soft-cap.
   - 12-layer BlockAttnRes cycle 0.50 * RMS(block_residual) soft-cap.
   - Layer gate gamma_l.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MOUNTED_LAYERS: Tuple[int, ...] = (27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87)
TOTAL_BANKS: int = 256
TOP_M_BANKS: int = 4
PKM_GRID_DIM: int = 194
SLOTS_PER_BANK: int = PKM_GRID_DIM * PKM_GRID_DIM  # 37,636
SLOTS_PER_BANK_HIT: int = 16
ACTIVE_SLOTS_PER_LAYER: int = TOP_M_BANKS * SLOTS_PER_BANK_HIT  # 64
MAX_CONDITIONING_TOKENS: int = 2048


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize tensor along last dimension by its Root Mean Square (RMS)."""
    rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + eps)
    return x / rms


def rms_soft_cap(x: torch.Tensor, cap_limit: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth soft-capping preserving direction while bounding RMS <= cap_limit.

    factor = (cap_limit / rms) * tanh(rms / cap_limit) when rms > cap_limit.
    """
    rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + eps)
    ratio = rms / torch.clamp(cap_limit, min=eps)
    scale = torch.where(rms > cap_limit, (cap_limit / (rms + eps)) * torch.tanh(ratio), torch.ones_like(rms))
    return x * scale


@dataclass
class TurnRoutingState:
    """State tracking locked Bank IDs per turn."""

    turn_id: int
    turn_start: int
    turn_prompt_end: int
    turn_end: int
    bank_ids: torch.Tensor  # shape [4]


class Stage1Hyb13Router(nn.Module):
    """Stage-1 Hyb1+3 causal per-turn router.

    Routes content tokens to 4 out of 256 Banks using IDF + SoftWhite + Sinkhorn.
    System prompt and tool schemas are bypassed (PRM = OFF).
    """

    def __init__(
        self,
        hidden_size: int = 7168,
        num_banks: int = TOTAL_BANKS,
        top_m: int = TOP_M_BANKS,
        whitening_dim: int = 256,
        vocab_size: int = 163840,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_banks = num_banks
        self.top_m = top_m
        self.whitening_dim = whitening_dim

        # IDF lookup table (or learned importance per token)
        self.register_buffer("idf_weights", torch.ones(vocab_size, dtype=torch.float32))

        # Whitening transformation: (x - mean) @ W_white
        self.register_buffer("white_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("white_matrix", torch.randn(hidden_size, whitening_dim, dtype=torch.float32) / math.sqrt(hidden_size))

        # Bank cluster prototypes: [num_banks, whitening_dim]
        self.register_buffer("bank_prototypes", torch.randn(num_banks, whitening_dim, dtype=torch.float32) / math.sqrt(whitening_dim))

    def compute_turn_banks(
        self,
        token_ids: torch.Tensor,
        h_early: torch.Tensor,
        turn_start: int,
        turn_prompt_end: int,
    ) -> torch.Tensor:
        """Compute the 4 Bank IDs for a turn conditioning window.

        Args:
            token_ids: 1D Tensor of token IDs in sequence.
            h_early: Tensor of shape [seq_len, hidden_size].
            turn_start: Start index of the turn.
            turn_prompt_end: End index of prompt tokens for this turn.

        Returns:
            Tensor of 4 sorted Bank IDs [top_m].
        """
        # Window of last up to 2048 content tokens
        win_start = max(turn_start, turn_prompt_end - MAX_CONDITIONING_TOKENS)
        win_tokens = token_ids[win_start:turn_prompt_end]
        win_h = h_early[win_start:turn_prompt_end].to(torch.float32)

        if len(win_tokens) == 0:
            # Fallback for empty turn: default to first top_m banks
            return torch.arange(self.top_m, device=token_ids.device, dtype=torch.long)

        # 1. IDF-weighted pooling
        clamped_tokens = torch.clamp(win_tokens, 0, len(self.idf_weights) - 1)
        w = self.idf_weights[clamped_tokens].unsqueeze(-1)  # [W, 1]
        pooled = (w * win_h).sum(dim=0) / (w.sum() + 1e-6)  # [H]

        # 2. SoftWhite
        h_white = (pooled - self.white_mean) @ self.white_matrix  # [whitening_dim]

        # 3. Sinkhorn / prototype scoring
        scores = h_white @ self.bank_prototypes.T  # [num_banks]
        top_banks = torch.topk(scores, k=self.top_m).indices
        sorted_banks, _ = torch.sort(top_banks)
        return sorted_banks

    def route_sequence(
        self,
        token_ids: torch.Tensor,
        h_early: torch.Tensor,
        system_prefix_len: int,
        turn_boundaries: Optional[List[Tuple[int, int, int]]] = None,
        cached_turn_states: Optional[List[TurnRoutingState]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[TurnRoutingState]]:
        """Route full sequence into per-token Bank IDs and active mask.

        Args:
            token_ids: 1D Tensor of token IDs [seq_len].
            h_early: Tensor of shape [seq_len, hidden_size].
            system_prefix_len: Number of tokens in [System + Tool Schemas] prefix.
            turn_boundaries: Optional list of (turn_start, turn_prompt_end, turn_end).
            cached_turn_states: Optional list of already resolved historical turns.

        Returns:
            bank_ids_per_token: Tensor of shape [seq_len, top_m]
            prm_active_mask: Tensor of shape [seq_len] (bool)
            updated_turn_states: List of TurnRoutingState
        """
        seq_len = token_ids.shape[0]
        device = token_ids.device

        bank_ids_per_token = torch.zeros((seq_len, self.top_m), dtype=torch.long, device=device)
        prm_active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

        updated_turn_states: List[TurnRoutingState] = []
        if cached_turn_states is not None:
            updated_turn_states.extend(cached_turn_states)

        # Build turn boundaries if not provided
        if turn_boundaries is None:
            if seq_len <= system_prefix_len:
                turn_boundaries = []
            else:
                turn_boundaries = [(system_prefix_len, seq_len, seq_len)]

        # Apply routing for each turn
        for turn_idx, (t_start, t_prompt_end, t_end) in enumerate(turn_boundaries):
            if t_end > seq_len:
                t_end = seq_len
            if t_start >= t_end:
                continue

            # Check if this turn was already resolved and locked
            matched_state: Optional[TurnRoutingState] = None
            for state in updated_turn_states:
                if state.turn_id == turn_idx:
                    matched_state = state
                    break

            if matched_state is not None:
                banks = matched_state.bank_ids
            else:
                banks = self.compute_turn_banks(token_ids, h_early, t_start, t_prompt_end)
                new_state = TurnRoutingState(
                    turn_id=turn_idx,
                    turn_start=t_start,
                    turn_prompt_end=t_prompt_end,
                    turn_end=t_end,
                    bank_ids=banks,
                )
                updated_turn_states.append(new_state)

            # Assign to tokens within [t_start, t_end)
            bank_ids_per_token[t_start:t_end] = banks
            prm_active_mask[t_start:t_end] = True

        # Ensure [System + Tool Schemas] is PRM = OFF
        if system_prefix_len > 0:
            prm_active_mask[:system_prefix_len] = False

        return bank_ids_per_token, prm_active_mask, updated_turn_states


class Stage2LookaheadPKM(nn.Module):
    """Stage-2 Lookahead Delta_L = 2 Product Key Memory (PKM) addressing.

    For layer l in (27, 31, ..., 87):
    Takes h_{l-2}.detach(), projects through q_proj + LayerNorm into 8 heads.
    Uses 194x194 product key grid to retrieve 16 slots per Bank (K=64 slots total).
    """

    def __init__(
        self,
        hidden_size: int = 7168,
        query_dim: int = 1024,
        num_heads: int = 8,
        grid_dim: int = PKM_GRID_DIM,  # 194
        slots_per_bank_hit: int = SLOTS_PER_BANK_HIT,  # 16
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.query_dim = query_dim
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads  # 128
        self.sub_dim = self.head_dim // 2  # 64
        self.grid_dim = grid_dim
        self.slots_per_bank_hit = slots_per_bank_hit

        self.q_proj = nn.Linear(hidden_size, query_dim, bias=False)
        self.q_ln = nn.LayerNorm(query_dim)

        # Sub-keys for 194x194 product grid: [grid_dim, sub_dim]
        self.register_buffer("k1", torch.randn(grid_dim, self.sub_dim) / math.sqrt(self.sub_dim))
        self.register_buffer("k2", torch.randn(grid_dim, self.sub_dim) / math.sqrt(self.sub_dim))

    def forward(
        self,
        h_prev: torch.Tensor,
        bank_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact PKM slot IDs and routing weights for a layer.

        Args:
            h_prev: Detached residual stream from layer l-2 [..., hidden_size].
            bank_ids: Selected bank IDs of shape [..., top_m=4].

        Returns:
            slot_ids: Tensor of shape [..., 64] with exact slot IDs in [0, num_banks * 37636).
            weights: Routing weights of shape [..., 64] normalized with softmax.
        """
        orig_shape = h_prev.shape[:-1]
        flat_h = h_prev.view(-1, self.hidden_size)
        flat_banks = bank_ids.view(-1, TOP_M_BANKS)
        num_tokens = flat_h.shape[0]

        # 1. Normalize query
        norm_h = unit_rms(flat_h.detach())
        q = self.q_proj(norm_h)
        q = self.q_ln(q)  # [num_tokens, query_dim]

        # 2. Split into 8 heads: [num_tokens, 8, 128]
        q_heads = q.view(num_tokens, self.num_heads, self.head_dim)
        q_sub1 = q_heads[..., : self.sub_dim]  # [num_tokens, 8, 64]
        q_sub2 = q_heads[..., self.sub_dim :]  # [num_tokens, 8, 64]

        # 3. Product key grid scores: [num_tokens, 8, 194]
        s1 = q_sub1 @ self.k1.T  # [num_tokens, 8, 194]
        s2 = q_sub2 @ self.k2.T  # [num_tokens, 8, 194]

        # Top candidates per head: take top-4 from sub1 and top-4 from sub2
        top1 = torch.topk(s1, k=4, dim=-1)  # indices [num_tokens, 8, 4]
        top2 = torch.topk(s2, k=4, dim=-1)

        # 16 coordinate pairs per head: (i, j)
        idx1 = top1.indices.unsqueeze(-1).expand(-1, -1, 4, 4).reshape(num_tokens, self.num_heads, 16)
        idx2 = top2.indices.unsqueeze(-2).expand(-1, -1, 4, 4).reshape(num_tokens, self.num_heads, 16)
        scores_grid = (
            top1.values.unsqueeze(-1).expand(-1, -1, 4, 4).reshape(num_tokens, self.num_heads, 16)
            + top2.values.unsqueeze(-2).expand(-1, -1, 4, 4).reshape(num_tokens, self.num_heads, 16)
        )

        # Grid cells: i * 194 + j in [0, 37636)
        cell_ids = idx1 * self.grid_dim + idx2  # [num_tokens, 8, 16]

        # Across the 8 heads, pool top-16 distinct cells per bank
        # Flat candidate cells and scores per token: [num_tokens, 128]
        flat_cells = cell_ids.view(num_tokens, -1)
        flat_scores = scores_grid.view(num_tokens, -1)

        # Take top-16 cells for the bank representation
        top_cells = torch.topk(flat_scores, k=self.slots_per_bank_hit, dim=-1)
        bank_cell_ids = torch.gather(flat_cells, dim=-1, index=top_cells.indices)  # [num_tokens, 16]
        bank_scores = top_cells.values  # [num_tokens, 16]

        # 4. Map to 4 Banks -> K = 64 slots total
        # bank_ids: [num_tokens, 4]
        # slot_ids[t, b*16 + s] = bank_ids[t, b] * 37636 + bank_cell_ids[t, s]
        all_slot_ids = []
        all_scores = []
        for b_idx in range(TOP_M_BANKS):
            b_id = flat_banks[:, b_idx : b_idx + 1]  # [num_tokens, 1]
            global_slots = b_id * SLOTS_PER_BANK + bank_cell_ids  # [num_tokens, 16]
            all_slot_ids.append(global_slots)
            all_scores.append(bank_scores)

        slot_ids = torch.cat(all_slot_ids, dim=-1)  # [num_tokens, 64]
        scores_64 = torch.cat(all_scores, dim=-1)  # [num_tokens, 64]

        # Softmax routing weights across all 64 slots
        weights = F.softmax(scores_64 / math.sqrt(64.0), dim=-1)

        # Reshape to original token batch shape
        out_slot_ids = slot_ids.view(*orig_shape, ACTIVE_SLOTS_PER_LAYER)
        out_weights = weights.view(*orig_shape, ACTIVE_SLOTS_PER_LAYER)
        return out_slot_ids, out_weights


class CausalMeanCenterer(nn.Module):
    """Frozen inference-state running mean subtraction to eliminate DC bias."""

    def __init__(self, hidden_size: int = 7168) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("running_mean", torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, delta_raw: torch.Tensor) -> torch.Tensor:
        """Subtract frozen running mean from raw PeerSwiGLU output."""
        return delta_raw - self.running_mean.to(dtype=delta_raw.dtype)


class DualSoftCapping(nn.Module):
    """Dual 0.50 * RMS soft-capping mechanism:
    1. Single-layer soft-cap: Bounded by 0.50 * RMS(y_mlp).
    2. 12-layer BlockAttnRes cycle soft-cap: Bounded by 0.50 * RMS(block_residual).
    """

    def __init__(self, layer_id: int, gamma_init: float = 1.0) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.gamma_l = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

    def forward(
        self,
        delta_centered: torch.Tensor,
        y_mlp: torch.Tensor,
        block_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply dual soft-capping and layer gate.

        Args:
            delta_centered: Centered PRM delta [..., hidden_size]
            y_mlp: Backbone MLP/MoE output [..., hidden_size]
            block_residual: Optional BlockAttnRes accumulated residual [..., hidden_size]

        Returns:
            delta_final: Scaled and capped delta ready for addition to prefix_sum.
        """
        # 1. Single-layer soft-cap against 0.50 * RMS(y_mlp)
        rms_mlp = torch.sqrt(torch.mean(y_mlp.pow(2), dim=-1, keepdim=True) + 1e-6)
        cap_1 = 0.50 * rms_mlp
        delta_cap1 = rms_soft_cap(delta_centered, cap_1)

        # 2. Block-level soft-cap against 0.50 * RMS(block_residual)
        if block_residual is not None:
            rms_block = torch.sqrt(torch.mean(block_residual.pow(2), dim=-1, keepdim=True) + 1e-6)
            cap_2 = 0.50 * rms_block
            delta_cap2 = rms_soft_cap(delta_cap1, cap_2)
        else:
            delta_cap2 = delta_cap1

        # 3. Layer gate
        delta_final = self.gamma_l.to(dtype=delta_cap2.dtype) * delta_cap2
        return delta_final
