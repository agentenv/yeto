"""Stage-1 Hyb1+3 Router, Stage-2 Lookahead PKM, and Stability Controls.

Single source of truth: the math and the ``state_dict`` layout here mirror the miles training
side (``miles_plugins/models/kimi_k3/prm_v6/{router_hyb13,pkm_lookahead,peer_swiglu}.py``)
operation for operation, so a ``router_hyb13.pt`` / sealed dense state written by training
loads here with ``load_state_dict`` and routes bit-identically.

1. Stage-1 Hyb1+3 causal per-turn router (router schema v2):
   - IDF-weighted pooling of the last up to 2048 content tokens of the conditioning window
     ``[turn_start, turn_prompt_end)``, truncated SoftWhite projection to ``whitening_dim``,
     L2 normalization, cosine scores against the Sinkhorn centroids plus ``balance_bias``.
   - M = 256 Banks, top_m = 4 banks per turn, sorted ascending; an optional wave bank set
     (``allowed_bank_ids``) masks every other bank to ``-inf`` before the top-m.
   - [System + Tool Schemas] is PRM = OFF. A turn's banks are locked once it is routed.
2. Stage-2 Lookahead Delta_L = 2 PKM addressing (``PKMLookaheadReader`` on the miles side):
   - 16 mounted layers: (27, 31, ..., 87); input ``q_ln(q_proj(unit_rms(h_{l-2}.detach())))``.
   - 8 heads, per-head product keys ``k1`` / ``k2`` ``[8, 194, 32]``, top-8 x top-8 sum grid,
     top-2 product keys per head: 16 local slots per bank, 64 slots over the 4 banks,
     plain softmax over the 64 scores (no temperature).
3. Frozen ``CausalMeanCenterer`` (buffer ``ema_mean``).
4. Fusion order: ``raw -> center -> * gamma -> single-layer 0.50 * RMS(y_mlp) soft cap ->
   12-layer block cumulative 0.50 * RMS soft cap``.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

MOUNTED_LAYERS: Tuple[int, ...] = (27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87)
TOTAL_BANKS: int = 256
TOP_M_BANKS: int = 4
PKM_HEADS: int = 8
PKM_GRID_DIM: int = 194
PKM_SUBKEY_DIM: int = 32
PKM_QUERY_DIM: int = PKM_HEADS * 2 * PKM_SUBKEY_DIM  # 512
PKM_TOP_SUBKEYS: int = 8
PKM_TOP_PER_HEAD: int = 2
SLOTS_PER_BANK: int = PKM_GRID_DIM * PKM_GRID_DIM  # 37,636
SLOTS_PER_BANK_HIT: int = PKM_HEADS * PKM_TOP_PER_HEAD  # 16
ACTIVE_SLOTS_PER_LAYER: int = TOP_M_BANKS * SLOTS_PER_BANK_HIT  # 64
MAX_CONDITIONING_TOKENS: int = 2048
BLOCK_ATTN_RES_SIZE: int = 12

ROUTER_SCHEMA_VERSION: int = 2
# The authoritative router_hyb13.pt keys (identical names and shapes on the miles side).
ROUTER_STATE_KEYS: Tuple[str, ...] = (
    "router_schema_version",
    "idf_weights",
    "softwhite_mean",
    "softwhite_proj",
    "centroids",
    "balance_bias",
)
# The authoritative PKMLookaheadReader state_dict keys.
READER_STATE_KEYS: Tuple[str, ...] = ("gamma", "k1", "k2", "q_proj.weight", "q_ln.weight")


class PRMArtifactError(ValueError):
    """A trained PRM-V6 artifact is missing a key, has a wrong shape / schema, or fails its digest."""


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize along the last dimension by the root-mean-square (same expression as miles)."""
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Root-mean-square along the last dimension."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _tanh_cap_scale(ratio: torch.Tensor) -> torch.Tensor:
    """``tanh(ratio) / ratio`` with the removable singularity at 0 filled in (miles: ratio < 1e-4 -> 1)."""
    return torch.where(ratio < 1e-4, torch.ones_like(ratio), torch.tanh(ratio) / ratio)


def rms_soft_cap(x: torch.Tensor, cap_limit: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth soft cap: ``x * tanh(r / cap) / (r / cap)`` with ``r = RMS(x)``, so ``RMS(out) <= cap``."""
    return x * _tanh_cap_scale(rms(x, eps=eps) / cap_limit)


def apply_single_layer_softcap(
    centered: torch.Tensor,
    gamma: torch.Tensor,
    y_mlp: torch.Tensor,
    prm_active_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Softly bound ``gamma * centered`` so ``RMS(delta_layer) <= 0.50 * RMS(y_mlp)`` (miles ``peer_swiglu``)."""
    z = gamma * centered
    r_z = rms(z, eps=eps)
    cap = 0.50 * rms(y_mlp, eps=eps)

    ratio = r_z / cap
    capped = z * _tanh_cap_scale(ratio)

    mask = prm_active_mask.unsqueeze(-1)
    return torch.where(mask, capped, torch.zeros_like(capped))


def file_sha256(path: Union[str, os.PathLike], chunk_bytes: int = 8 << 20) -> str:
    """Streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int_list(values: Union[Sequence[int], torch.Tensor]) -> List[int]:
    if isinstance(values, torch.Tensor):
        return [int(v) for v in values.detach().cpu().view(-1).tolist()]
    return [int(v) for v in values]


@dataclass
class TurnRoutingState:
    """State tracking locked Bank IDs per turn."""

    turn_id: int
    turn_start: int
    turn_prompt_end: int
    turn_end: int
    bank_ids: torch.Tensor  # shape [4]


def read_router_state_file(
    path: Union[str, os.PathLike], expected_sha256: Optional[str] = None
) -> Tuple[Dict[str, torch.Tensor], str]:
    """Read ``router_hyb13.pt``: ``(state_dict, file SHA-256)``. A missing file or a digest mismatch raises."""
    if not path:
        raise FileNotFoundError("Stage-1 router path is empty: pass --prm-router-path <router_hyb13.pt>")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Stage-1 router file not found: {path}")
    actual = file_sha256(path)
    if expected_sha256 is not None and actual != str(expected_sha256).strip().lower():
        raise PRMArtifactError(
            f"Stage-1 router {path} SHA-256 mismatch: expected {str(expected_sha256).strip().lower()}, got {actual}"
        )
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping):
        for wrapper in ("state_dict", "router_state", "state"):
            inner = payload.get(wrapper)
            if isinstance(inner, Mapping) and "router_schema_version" not in payload:
                payload = inner
                break
    if not isinstance(payload, Mapping):
        raise PRMArtifactError(f"Stage-1 router {path} holds a {type(payload).__name__}, not a state_dict")
    return dict(payload), actual


class Stage1Hyb13Router(nn.Module):
    """Stage-1 Hyb1+3 causal per-turn router (schema v2, isomorphic to the miles ``Hyb13Router``).

    A router is unusable until a fitted state is loaded (:meth:`load_router_state` or
    ``load_state_dict``): routing with an unloaded router raises, so a server can never route
    through random or all-zero centroids. ``allow_uninitialized_for_test=True`` fills the
    buffers from a fixed seed instead and lifts that guard; it exists for unit tests only.
    """

    def __init__(
        self,
        hidden_size: int = 7168,
        num_banks: int = TOTAL_BANKS,
        top_m: int = TOP_M_BANKS,
        whitening_dim: int = 256,
        vocab_size: int = 0,
        allow_uninitialized_for_test: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_banks = num_banks
        self.top_m = top_m
        self.whitening_dim = whitening_dim
        self.eff_dim = min(whitening_dim, hidden_size)
        self.allow_uninitialized_for_test = bool(allow_uninitialized_for_test)
        self.is_loaded = False
        self.loaded_sha256: Optional[str] = None

        self.register_buffer("router_schema_version", torch.tensor(ROUTER_SCHEMA_VERSION, dtype=torch.int64))
        self.register_buffer(
            "idf_weights",
            torch.ones(vocab_size, dtype=torch.float32) if vocab_size > 0 else torch.empty(0, dtype=torch.float32),
        )
        self.register_buffer("softwhite_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("softwhite_proj", torch.zeros(self.eff_dim, hidden_size, dtype=torch.float32))
        self.register_buffer("centroids", torch.zeros(num_banks, self.eff_dim, dtype=torch.float32))
        self.register_buffer("balance_bias", torch.zeros(num_banks, dtype=torch.float32))

        if self.allow_uninitialized_for_test:
            generator = torch.Generator().manual_seed(0)
            self.softwhite_proj.copy_(
                torch.randn(self.eff_dim, hidden_size, generator=generator) / math.sqrt(hidden_size)
            )
            self.centroids.copy_(
                F.normalize(torch.randn(num_banks, self.eff_dim, generator=generator), p=2, dim=-1)
            )

    # ---- state loading -------------------------------------------------------------------------------------
    def expected_state_shapes(self) -> Dict[str, Optional[Tuple[int, ...]]]:
        """Authoritative key -> shape. ``idf_weights`` is ``None``: any 1-D length (0 = no IDF fitted)."""
        return {
            "router_schema_version": (),
            "idf_weights": None,
            "softwhite_mean": (self.hidden_size,),
            "softwhite_proj": (self.eff_dim, self.hidden_size),
            "centroids": (self.num_banks, self.eff_dim),
            "balance_bias": (self.num_banks,),
        }

    def validate_router_state(self, state: Mapping[str, Any], source: str = "state_dict") -> None:
        """Reject anything but a complete schema-v2 state of this router's dimensions."""
        if not isinstance(state, Mapping):
            raise PRMArtifactError(f"Stage-1 router {source} is a {type(state).__name__}, not a state_dict")
        if "router_schema_version" not in state:
            legacy = sorted(set(state) & {"log_priors", "white_mean", "white_matrix", "bank_prototypes"})
            hint = f" (legacy keys {legacy}: refit with the schema-v2 router)" if legacy else ""
            raise PRMArtifactError(f"Stage-1 router {source} has no router_schema_version{hint}")
        version = int(torch.as_tensor(state["router_schema_version"]).item())
        if version != ROUTER_SCHEMA_VERSION:
            raise PRMArtifactError(
                f"Stage-1 router {source} has router_schema_version {version}, expected {ROUTER_SCHEMA_VERSION}"
            )
        expected = self.expected_state_shapes()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        if missing or unexpected:
            raise PRMArtifactError(
                f"Stage-1 router {source} keys do not match the schema: missing {missing}, unexpected {unexpected}"
            )
        for key, shape in expected.items():
            tensor = state[key]
            if not isinstance(tensor, torch.Tensor):
                raise PRMArtifactError(f"Stage-1 router {source}[{key!r}] is not a tensor")
            if shape is None:
                if tensor.dim() != 1:
                    raise PRMArtifactError(f"Stage-1 router {source}['idf_weights'] must be 1-D, got {tuple(tensor.shape)}")
            elif tuple(tensor.shape) != shape:
                raise PRMArtifactError(
                    f"Stage-1 router {source}[{key!r}] has shape {tuple(tensor.shape)}, expected {shape}"
                )
            if key != "router_schema_version" and not torch.isfinite(tensor.to(torch.float32)).all():
                raise PRMArtifactError(f"Stage-1 router {source}[{key!r}] holds non-finite values")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[no-untyped-def]
        # idf_weights has a data-dependent length (vocab size, or 0 when no IDF was fitted)
        incoming = state_dict.get(prefix + "idf_weights")
        if isinstance(incoming, torch.Tensor) and incoming.shape != self.idf_weights.shape:
            self.idf_weights = torch.empty(incoming.shape, dtype=torch.float32, device=self.idf_weights.device)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):  # type: ignore[no-untyped-def]
        """Load a schema-v2 router state. Always strict: a legacy or partial state raises."""
        self.validate_router_state(state_dict)
        result = super().load_state_dict(state_dict, strict=True, assign=assign)
        self.is_loaded = True
        return result

    def load_router_state(
        self,
        path_or_state: Union[str, os.PathLike, Mapping[str, torch.Tensor]],
        expected_sha256: Optional[str] = None,
    ) -> Optional[str]:
        """Load the fitted router from ``router_hyb13.pt`` (or an in-memory state_dict).

        Checks that the file exists, its SHA-256 when ``expected_sha256`` is given, that
        ``router_schema_version == 2`` and that every authoritative key is present with the
        shape this router was built for. Returns the file's SHA-256 (``None`` for a state_dict).
        """
        if isinstance(path_or_state, Mapping):
            if expected_sha256 is not None:
                raise PRMArtifactError("expected_sha256 needs a router file, not an in-memory state_dict")
            self.validate_router_state(path_or_state)
            self.load_state_dict(dict(path_or_state))
            self.loaded_sha256 = None
            return None
        state, digest = read_router_state_file(path_or_state, expected_sha256)
        self.validate_router_state(state, source=str(path_or_state))
        self.load_state_dict(state)
        self.loaded_sha256 = digest
        return digest

    def _require_usable(self) -> None:
        if not (self.is_loaded or self.allow_uninitialized_for_test):
            raise RuntimeError(
                "Stage-1 router has no fitted state loaded (router_hyb13.pt): refusing to route with an "
                "uninitialized router. Pass --prm-router-path, or send stage1_banks with the request."
            )

    # ---- routing math (line-for-line with miles Hyb13Router._pool_turn / _route_pooled) ---------------------
    def _allowed_bank_ids(self, allowed_bank_ids: Union[Sequence[int], torch.Tensor, None]) -> Optional[List[int]]:
        """Validate a wave's bank set; returns it sorted and de-duplicated, or None for all banks."""
        if allowed_bank_ids is None:
            return None
        allowed = sorted(set(_as_int_list(allowed_bank_ids)))
        out_of_range = [bank_id for bank_id in allowed if not 0 <= bank_id < self.num_banks]
        if out_of_range:
            raise ValueError(f"allowed_bank_ids {out_of_range} are outside [0, {self.num_banks})")
        if len(allowed) < self.top_m:
            raise ValueError(f"allowed_bank_ids holds {len(allowed)} distinct banks, top_m={self.top_m} needs more")
        return allowed

    def _disallowed_mask(self, allowed: Optional[List[int]]) -> Optional[torch.Tensor]:
        if allowed is None:
            return None
        disallowed_mask = torch.ones(self.num_banks, dtype=torch.bool, device=self.centroids.device)
        disallowed_mask[torch.tensor(allowed, dtype=torch.long, device=self.centroids.device)] = False
        return disallowed_mask

    def _pool_turn(
        self,
        h_early: torch.Tensor,
        token_ids: Optional[torch.Tensor],
        turn_start: int,
        turn_prompt_end: int,
    ) -> torch.Tensor:
        """Pool the last ``MAX_CONDITIONING_TOKENS`` tokens of ``[turn_start, turn_prompt_end)``, IDF-weighted if fitted."""
        win_start = max(turn_start, turn_prompt_end - MAX_CONDITIONING_TOKENS)
        win_h = h_early[win_start:turn_prompt_end].to(dtype=torch.float32)
        if token_ids is None or self.idf_weights.numel() == 0:
            return win_h.mean(dim=0)
        tokens = token_ids[win_start:turn_prompt_end].to(h_early.device)
        w = self.idf_weights[tokens].unsqueeze(-1).clamp(min=1e-5)
        return (win_h * w).sum(dim=0) / w.sum(dim=0)

    def _route_pooled(self, pooled: torch.Tensor, disallowed_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """The ``top_m`` banks of one pooled turn ``[hidden]``, sorted ascending."""
        centered = pooled - self.softwhite_mean
        z = torch.matmul(self.softwhite_proj, centered)
        whitened = F.normalize(z, p=2, dim=-1)

        scores = torch.matmul(self.centroids, whitened) + self.balance_bias
        if disallowed_mask is not None:
            scores = scores.masked_fill(disallowed_mask, float("-inf"))

        _, top_indices = torch.topk(scores, k=min(self.top_m, self.num_banks))
        sorted_bank_ids, _ = torch.sort(top_indices)
        return sorted_bank_ids

    def compute_turn_banks(
        self,
        token_ids: Optional[torch.Tensor],
        h_early: torch.Tensor,
        turn_start: int,
        turn_prompt_end: int,
        allowed_bank_ids: Union[Sequence[int], torch.Tensor, None] = None,
    ) -> torch.Tensor:
        """The sorted ``top_m`` Bank IDs of the conditioning window ``[turn_start, turn_prompt_end)``."""
        self._require_usable()
        allowed = self._allowed_bank_ids(allowed_bank_ids)
        if turn_prompt_end <= turn_start:
            # no content to pool: the placeholder banks miles assigns to a prefix-only turn
            placeholder = allowed[: self.top_m] if allowed is not None else list(range(self.top_m))
            return torch.tensor(placeholder, dtype=torch.long, device=h_early.device)
        pooled = self._pool_turn(h_early, token_ids, turn_start, turn_prompt_end)
        return self._route_pooled(pooled.to(self.centroids.device), self._disallowed_mask(allowed)).to(h_early.device)

    def route_sequence(
        self,
        token_ids: torch.Tensor,
        h_early: torch.Tensor,
        system_prefix_len: int,
        turn_boundaries: Optional[List[Tuple[int, int, int]]] = None,
        cached_turn_states: Optional[List[TurnRoutingState]] = None,
        allowed_bank_ids: Union[Sequence[int], torch.Tensor, None] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[TurnRoutingState]]:
        """Route a full sequence into per-token Bank IDs and the PRM-active mask.

        Args:
            token_ids: 1D Tensor of token IDs [seq_len].
            h_early: Tensor of shape [seq_len, hidden_size].
            system_prefix_len: Number of tokens in the [System + Tool Schemas] prefix.
            turn_boundaries: Optional list of (turn_start, turn_prompt_end, turn_end).
            cached_turn_states: Already resolved (locked) historical turns.
            allowed_bank_ids: The wave's bank set; every routed bank lies in it. None: all banks.

        Returns:
            bank_ids_per_token [seq_len, top_m], prm_active_mask [seq_len] (bool), turn states.
        """
        seq_len = token_ids.shape[0]
        device = token_ids.device
        allowed = self._allowed_bank_ids(allowed_bank_ids)

        if allowed is None:
            inactive = torch.zeros(self.top_m, dtype=torch.long, device=device)
        else:  # a masked-off position never addresses a foreign bank either
            inactive = torch.tensor(allowed[: self.top_m], dtype=torch.long, device=device)
        bank_ids_per_token = inactive.repeat(seq_len, 1)
        prm_active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

        updated_turn_states: List[TurnRoutingState] = []
        if cached_turn_states is not None:
            updated_turn_states.extend(cached_turn_states)

        if turn_boundaries is None:
            if seq_len <= system_prefix_len:
                turn_boundaries = []
            else:
                turn_boundaries = [(system_prefix_len, seq_len, seq_len)]

        for turn_idx, (t_start, t_prompt_end, t_end) in enumerate(turn_boundaries):
            if t_end > seq_len:
                t_end = seq_len
            if t_start >= t_end:
                continue

            matched_state: Optional[TurnRoutingState] = None
            for state in updated_turn_states:
                if state.turn_id == turn_idx:
                    matched_state = state
                    break

            if matched_state is not None:
                banks = matched_state.bank_ids
            else:
                banks = self.compute_turn_banks(token_ids, h_early, t_start, t_prompt_end, allowed_bank_ids=allowed)
                updated_turn_states.append(
                    TurnRoutingState(
                        turn_id=turn_idx,
                        turn_start=t_start,
                        turn_prompt_end=t_prompt_end,
                        turn_end=t_end,
                        bank_ids=banks,
                    )
                )

            bank_ids_per_token[t_start:t_end] = banks.to(device)
            prm_active_mask[t_start:t_end] = True

        # [System + Tool Schemas] is PRM = OFF
        if system_prefix_len > 0:
            prm_active_mask[:system_prefix_len] = False
            bank_ids_per_token[:system_prefix_len] = inactive

        return bank_ids_per_token, prm_active_mask, updated_turn_states


class Stage2LookaheadPKM(nn.Module):
    """Stage-2 Lookahead Delta_L = 2 Product-Key Memory addressing (miles ``PKMLookaheadReader``).

    Same module tree and parameter names as the training Reader (``q_proj``, ``q_ln``, ``k1``,
    ``k2``, ``gamma``), so a sealed Reader ``state_dict`` loads with ``load_state_dict``.
    ``num_heads`` / ``grid_dim`` / ``query_dim`` are keyword aliases kept for older call sites.
    """

    def __init__(
        self,
        hidden_size: int = 7168,
        pkm_heads: int = PKM_HEADS,
        pkm_grid_size: int = PKM_GRID_DIM,
        subkey_dim: int = PKM_SUBKEY_DIM,
        eps: float = 1e-6,
        *,
        num_heads: Optional[int] = None,
        grid_dim: Optional[int] = None,
        query_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_heads is not None:
            pkm_heads = int(num_heads)
        if grid_dim is not None:
            pkm_grid_size = int(grid_dim)
        if query_dim is not None:
            if query_dim % (pkm_heads * 2):
                raise ValueError(f"query_dim {query_dim} is not divisible by pkm_heads * 2 = {pkm_heads * 2}")
            subkey_dim = query_dim // (pkm_heads * 2)
        self.hidden_size = hidden_size
        self.pkm_heads = pkm_heads
        self.pkm_grid_size = pkm_grid_size
        self.slots_per_bank = pkm_grid_size * pkm_grid_size
        self.subkey_dim = subkey_dim
        self.eps = eps
        self.query_dim = pkm_heads * 2 * subkey_dim
        self.is_loaded = False

        self.q_proj = nn.Linear(hidden_size, self.query_dim, bias=False)
        self.q_ln = nn.RMSNorm(self.query_dim, eps=eps)

        # 2D product keys, one set per head: [pkm_heads, pkm_grid_size, subkey_dim]
        self.k1 = nn.Parameter(torch.empty(pkm_heads, pkm_grid_size, subkey_dim))
        self.k2 = nn.Parameter(torch.empty(pkm_heads, pkm_grid_size, subkey_dim))

        # Scalar layer gate gamma_l, initialized to 1.0 and always float32
        self.gamma = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Placeholder values only: a served Reader is always overwritten by the sealed dense state.
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.normal_(self.k1, std=1.0 / math.sqrt(subkey_dim))
        nn.init.normal_(self.k2, std=1.0 / math.sqrt(subkey_dim))

    # compatibility aliases of the pre-SSOT attribute names
    @property
    def num_heads(self) -> int:
        return self.pkm_heads

    @property
    def grid_dim(self) -> int:
        return self.pkm_grid_size

    def expected_state_shapes(self) -> Dict[str, Tuple[int, ...]]:
        return {
            "gamma": (),
            "k1": (self.pkm_heads, self.pkm_grid_size, self.subkey_dim),
            "k2": (self.pkm_heads, self.pkm_grid_size, self.subkey_dim),
            "q_proj.weight": (self.query_dim, self.hidden_size),
            "q_ln.weight": (self.query_dim,),
        }

    def load_reader_state(self, state: Mapping[str, torch.Tensor], source: str = "sealed Reader") -> None:
        """Strictly load a training ``PKMLookaheadReader`` state_dict.

        The addressing parameters keep the dtype they were sealed in (BF16 in production): the
        top-k indices are then computed in the same arithmetic as at training time. ``gamma``
        stays float32, as on the training side.
        """
        expected = self.expected_state_shapes()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        if missing or unexpected:
            raise PRMArtifactError(f"{source} keys do not match: missing {missing}, unexpected {unexpected}")
        for key, shape in expected.items():
            tensor = state[key]
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                got = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
                raise PRMArtifactError(f"{source}[{key!r}] has shape {got}, expected {shape}")
            if not torch.isfinite(tensor.to(torch.float32)).all():
                raise PRMArtifactError(f"{source}[{key!r}] holds non-finite values")
        addressing_dtype = state["q_proj.weight"].dtype
        device = self.q_proj.weight.device
        with torch.no_grad():
            for module_or_name in ("q_proj", "q_ln"):
                getattr(self, module_or_name).to(dtype=addressing_dtype)
            self.k1.data = self.k1.data.to(dtype=addressing_dtype)
            self.k2.data = self.k2.data.to(dtype=addressing_dtype)
            self.q_proj.weight.copy_(state["q_proj.weight"].to(device=device, dtype=addressing_dtype))
            self.q_ln.weight.copy_(state["q_ln.weight"].to(device=device, dtype=addressing_dtype))
            self.k1.copy_(state["k1"].to(device=device, dtype=addressing_dtype))
            self.k2.copy_(state["k2"].to(device=device, dtype=addressing_dtype))
            self.gamma.copy_(state["gamma"].to(device=device, dtype=torch.float32))
        self.is_loaded = True

    def forward_full(
        self,
        h_prev: torch.Tensor,
        bank_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-2 product keys per head across the active banks (miles ``PKMLookaheadReader.forward``).

        Returns ``(global_slot_ids, slot_weights, bank_ids_k, local_slot_ids_k)``, each ``[..., 64]``.
        """
        # Strictly detached: no addressing gradient, and the query is computed in the Reader's dtype
        h_detached = h_prev.detach()
        h_norm = unit_rms(h_detached, eps=self.eps).to(dtype=self.q_proj.weight.dtype)

        q = self.q_proj(h_norm)
        q = self.q_ln(q)

        # Reshape to [..., pkm_heads, 2, subkey_dim]
        orig_shape = q.shape[:-1]
        q = q.view(*orig_shape, self.pkm_heads, 2, self.subkey_dim)
        q1 = q[..., 0, :]
        q2 = q[..., 1, :]

        # Dot product with the per-head product subkeys: [..., pkm_heads, pkm_grid_size]
        scores1 = torch.einsum("...hd,hgd->...hg", q1, self.k1)
        scores2 = torch.einsum("...hd,hgd->...hg", q2, self.k2)

        # Top subkeys for the Cartesian product
        top_sub = min(PKM_TOP_SUBKEYS, self.pkm_grid_size)
        top1_vals, top1_idx = torch.topk(scores1, k=top_sub, dim=-1)
        top2_vals, top2_idx = torch.topk(scores2, k=top_sub, dim=-1)

        # Sum grid [..., pkm_heads, top_sub, top_sub]
        grid_scores = top1_vals.unsqueeze(-1) + top2_vals.unsqueeze(-2)
        grid_flat = grid_scores.flatten(-2)

        # Top-2 product keys per head: [..., pkm_heads, 2]
        top2_scores, top2_flat = torch.topk(grid_flat, k=PKM_TOP_PER_HEAD, dim=-1)

        row_idx = torch.div(top2_flat, top_sub, rounding_mode="floor")
        col_idx = top2_flat % top_sub

        i = top1_idx.gather(-1, row_idx)
        j = top2_idx.gather(-1, col_idx)

        local_slot_ids = i * self.pkm_grid_size + j  # [..., pkm_heads, 2]
        local_slot_ids = local_slot_ids.flatten(-2)  # [..., 16]
        local_scores = top2_scores.flatten(-2)  # [..., 16]

        # Expand across the active banks: 4 banks * 16 slots = 64 slots
        active_bank_ids = bank_ids.to(dtype=torch.long)
        num_banks = active_bank_ids.shape[-1]
        num_slots_per_head_pass = local_slot_ids.shape[-1]
        bank_expanded = active_bank_ids.unsqueeze(-1).expand(*orig_shape, num_banks, num_slots_per_head_pass)
        slot_expanded = local_slot_ids.unsqueeze(-2).expand(*orig_shape, num_banks, num_slots_per_head_pass)
        scores_expanded = local_scores.unsqueeze(-2).expand(*orig_shape, num_banks, num_slots_per_head_pass)

        total_active_slots = num_banks * num_slots_per_head_pass
        bank_ids_k = bank_expanded.reshape(*orig_shape, total_active_slots)
        local_slot_ids_k = slot_expanded.reshape(*orig_shape, total_active_slots)
        scores_k = scores_expanded.reshape(*orig_shape, total_active_slots)

        # Plain softmax across all active slots (no temperature)
        slot_weights = F.softmax(scores_k, dim=-1)

        global_slot_ids = bank_ids_k * self.slots_per_bank + local_slot_ids_k
        return global_slot_ids, slot_weights, bank_ids_k, local_slot_ids_k

    def forward(
        self,
        h_prev: torch.Tensor,
        bank_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(slot_ids [..., 64] in [0, num_banks * slots_per_bank), softmax weights [..., 64])``."""
        global_slot_ids, slot_weights, _, _ = self.forward_full(h_prev, bank_ids)
        return global_slot_ids, slot_weights


class CausalMeanCenterer(nn.Module):
    """Frozen inference-time mean subtraction (the training side's EMA, buffer ``ema_mean``)."""

    def __init__(self, hidden_size: int = 7168) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("ema_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.is_loaded = False

    @property
    def running_mean(self) -> torch.Tensor:
        """Pre-SSOT name of ``ema_mean`` (read-only alias of the same buffer)."""
        return self.ema_mean

    def _apply(self, fn, recurse=True):  # type: ignore[no-untyped-def]
        # ema_mean stays float32 whatever dtype the overlay is cast to (as on the training side)
        ema_mean = self.ema_mean
        super()._apply(fn, recurse)
        if self.ema_mean.dtype != torch.float32:
            self.ema_mean = ema_mean.to(device=self.ema_mean.device)
        return self

    def load_centerer_state(self, state: Mapping[str, torch.Tensor], source: str = "sealed Centerer") -> None:
        """Strictly load ``{"ema_mean": [hidden_size]}``."""
        if set(state) != {"ema_mean"}:
            raise PRMArtifactError(f"{source} keys must be exactly ['ema_mean'], got {sorted(state)}")
        tensor = state["ema_mean"]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (self.hidden_size,):
            got = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
            raise PRMArtifactError(f"{source}['ema_mean'] has shape {got}, expected {(self.hidden_size,)}")
        if not torch.isfinite(tensor.to(torch.float32)).all():
            raise PRMArtifactError(f"{source}['ema_mean'] holds non-finite values")
        with torch.no_grad():
            self.ema_mean.copy_(tensor.to(device=self.ema_mean.device, dtype=torch.float32))
        self.is_loaded = True

    def forward(self, delta_raw: torch.Tensor, prm_active_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Subtract the frozen mean; with a mask, inactive tokens produce exact 0.0 (as in training)."""
        centered = delta_raw - self.ema_mean.to(dtype=delta_raw.dtype, device=delta_raw.device)
        if prm_active_mask is None:
            return centered
        mask = prm_active_mask.unsqueeze(-1)
        return torch.where(mask, centered, torch.zeros_like(centered))


class BlockAttnResCumulativeCap:
    """Cumulative PRM delta vs cumulative backbone output within a 12-layer block cycle (miles ``peer_swiglu``).

    Resets whenever ``layer_idx // block_size`` changes or a new forward pass begins (the layer
    index does not increase). Guarantees cumulative block PRM RMS <= 0.50 * RMS(cum_backbone_block).
    One instance is shared by all mounted layers of a model. It holds no parameters, only the
    running sums of the current forward pass, so it is a plain object rather than a module.
    """

    def __init__(self, hidden_size: int = 7168, block_size: int = BLOCK_ATTN_RES_SIZE, eps: float = 1e-6) -> None:
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.eps = eps

        self.cum_prm: Optional[torch.Tensor] = None
        self.cum_backbone: Optional[torch.Tensor] = None
        self.current_block_id: Optional[int] = None
        self.last_layer_idx: Optional[int] = None

    def reset(self) -> None:
        self.cum_prm = None
        self.cum_backbone = None
        self.current_block_id = None
        self.last_layer_idx = None

    def apply(
        self,
        delta_layer: torch.Tensor,
        backbone_output: torch.Tensor,
        layer_idx: int,
        prm_active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the cumulative 0.50 * RMS soft cap across the 12-layer block cycle."""
        block_id = layer_idx // self.block_size
        new_pass = self.last_layer_idx is not None and layer_idx <= self.last_layer_idx
        if (
            self.cum_prm is None
            or new_pass
            or self.current_block_id != block_id
            or self.cum_prm.shape != delta_layer.shape
        ):
            self.cum_prm = torch.zeros_like(delta_layer)
            self.cum_backbone = torch.zeros_like(backbone_output)
            self.current_block_id = block_id
        self.last_layer_idx = layer_idx

        self.cum_backbone = self.cum_backbone + backbone_output

        # Budget is 0.50 * RMS(cum_backbone)
        cap_cum = 0.50 * rms(self.cum_backbone, eps=self.eps)
        cum_new = self.cum_prm + delta_layer
        r_cum = rms(cum_new, eps=self.eps)

        ratio_cum = r_cum / cap_cum
        cum_new_capped = cum_new * _tanh_cap_scale(ratio_cum)

        delta_eff = cum_new_capped - self.cum_prm
        mask = prm_active_mask.unsqueeze(-1)
        delta_eff = torch.where(mask, delta_eff, torch.zeros_like(delta_eff))

        self.cum_prm = torch.where(mask, cum_new_capped, self.cum_prm)
        return delta_eff


class DualSoftCapping(nn.Module):
    """Layer gate and the dual 0.50 * RMS soft caps, in the training order:

    ``gamma_l * centered`` -> single-layer cap against ``0.50 * RMS(y_mlp)`` -> 12-layer block
    cumulative cap against ``0.50 * RMS(cumulative backbone output)``.

    ``gamma_l`` is the Reader's ``gamma`` on the training side: the overlay ties this parameter
    to its ``Stage2LookaheadPKM.gamma`` so there is one stored gate per layer. Steps run in
    float32 (in BF16 the cumulative cap's difference cancels to a staircase) and the result is
    cast back to ``y_mlp``'s dtype.
    """

    def __init__(self, layer_id: int, gamma_init: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.eps = eps
        self.gamma_l = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

    def forward(
        self,
        delta_centered: torch.Tensor,
        y_mlp: torch.Tensor,
        block_residual: Optional[torch.Tensor] = None,
        prm_active_mask: Optional[torch.Tensor] = None,
        block_cap: Optional[BlockAttnResCumulativeCap] = None,
    ) -> torch.Tensor:
        """Gate, then cap.

        Args:
            delta_centered: Centered PRM delta [..., hidden_size].
            y_mlp: Backbone MLP/MoE output of this layer [..., hidden_size].
            block_residual: Stateless alternative to ``block_cap``: an explicit cumulative
                backbone residual to cap against. Ignored when ``block_cap`` is given.
            prm_active_mask: [...] bool; inactive tokens produce exact 0.0. None: all active.
            block_cap: The model's shared cumulative block cap (the training path).
        """
        centered = delta_centered.to(torch.float32)
        y_mlp_f32 = y_mlp.to(torch.float32)
        if prm_active_mask is None:
            prm_active_mask = torch.ones(centered.shape[:-1], dtype=torch.bool, device=centered.device)

        # 1. gate first, 2. single-layer 0.50 * RMS(y_mlp) soft cap
        delta_layer = apply_single_layer_softcap(
            centered=centered,
            gamma=self.gamma_l.to(torch.float32),
            y_mlp=y_mlp_f32,
            prm_active_mask=prm_active_mask,
            eps=self.eps,
        )

        # 3. 12-layer block 0.50 * RMS soft cap
        if block_cap is not None:
            delta_layer = block_cap.apply(
                delta_layer=delta_layer,
                backbone_output=y_mlp_f32,
                layer_idx=self.layer_id,
                prm_active_mask=prm_active_mask,
            )
        elif block_residual is not None:
            cap_block = 0.50 * rms(block_residual.to(torch.float32), eps=self.eps)
            capped = rms_soft_cap(delta_layer, cap_block, eps=self.eps)
            delta_layer = torch.where(prm_active_mask.unsqueeze(-1), capped, torch.zeros_like(capped))

        return delta_layer.to(dtype=y_mlp.dtype)
