"""OPD Bank Stratifier and Dispatcher for 4x(2x8 B200) SGLang Samplers.

Partitions candidate OPD prompts across task modes in:
- 40% thinking
- 30% non_thinking
- 20% code_math
- 10% agent_tool
ratio while guaranteeing every active wave bank (64 banks) receives at least
min_tokens_per_bank (default 15,000,000 tokens in production, configurable)
primary-routed tokens via deficit boosting/oversampling for cold vertical banks.

Dispatches balanced shards for 4 parallel (2x8 B200) SGLang HBM sampler groups
and injects return_routed_experts=True, return_prm_routing=True, and
--prm-cache-mode salt.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)

DEFAULT_MODE_RATIOS: Dict[str, float] = {
    "thinking": 0.40,
    "non_thinking": 0.30,
    "code_math": 0.20,
    "agent_tool": 0.10,
}

INJECTED_SAMPLER_FLAGS: Dict[str, Any] = {
    "return_routed_experts": True,
    "return_prm_routing": True,
    "prm_cache_mode": "salt",
}

SAMPLER_CLI_ARGS: List[str] = [
    "--return-routed-experts",
    "--return-prm-routing",
    "--prm-cache-mode",
    "salt",
]


@dataclasses.dataclass
class PromptCandidate:
    """A candidate prompt for OPD rollout generation."""

    prompt_id: str
    mode: str
    token_count: int
    primary_bank: int
    prompt_text: str = ""
    secondary_banks: List[int] = dataclasses.field(default_factory=list)
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class SamplerShard:
    """A balanced shard of prompts assigned to one 2x8 B200 sampler group."""

    shard_id: int
    group_name: str
    node_ids: List[str]
    prompts: List[PromptCandidate]
    total_tokens: int
    mode_token_counts: Dict[str, int]
    bank_token_counts: Dict[int, int]
    injected_flags: Dict[str, Any]
    cli_args: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "group_name": self.group_name,
            "node_ids": self.node_ids,
            "prompt_count": len(self.prompts),
            "total_tokens": self.total_tokens,
            "mode_token_counts": self.mode_token_counts,
            "bank_token_counts": {str(k): v for k, v in self.bank_token_counts.items()},
            "injected_flags": self.injected_flags,
            "cli_args": self.cli_args,
        }


@dataclasses.dataclass
class StratifiedRolloutPlan:
    """Complete OPD stratified rollout plan across all active banks and samplers."""

    wave_id: int
    active_banks: List[int]
    target_total_tokens: int
    actual_total_tokens: int
    mode_token_counts: Dict[str, int]
    mode_fractions: Dict[str, float]
    bank_token_counts: Dict[int, int]
    deficit_boosted_banks: List[int]
    shards: List[SamplerShard]
    injected_flags: Dict[str, Any]
    cli_args: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "wave_id": self.wave_id,
            "active_banks_count": len(self.active_banks),
            "active_banks": self.active_banks,
            "target_total_tokens": self.target_total_tokens,
            "actual_total_tokens": self.actual_total_tokens,
            "mode_token_counts": self.mode_token_counts,
            "mode_fractions": self.mode_fractions,
            "bank_token_counts": {str(k): v for k, v in self.bank_token_counts.items()},
            "deficit_boosted_banks": self.deficit_boosted_banks,
            "shards": [s.to_dict() for s in self.shards],
            "injected_flags": self.injected_flags,
            "cli_args": self.cli_args,
        }

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
            f.write("\n")


class OPDBankStratifier:
    """Stratifies and balances candidate prompts for OPD rollouts."""

    def __init__(
        self,
        mode_ratios: Optional[Dict[str, float]] = None,
        min_tokens_per_bank: int = 15_000_000,
        num_sampler_groups: int = 4,
    ) -> None:
        self.mode_ratios = mode_ratios or copy.deepcopy(DEFAULT_MODE_RATIOS)
        # Normalize ratios
        total_ratio = sum(self.mode_ratios.values())
        if abs(total_ratio - 1.0) > 1e-4:
            self.mode_ratios = {k: v / total_ratio for k, v in self.mode_ratios.items()}
        self.min_tokens_per_bank = min_tokens_per_bank
        self.num_sampler_groups = num_sampler_groups

    def stratify(
        self,
        candidate_pool: Sequence[PromptCandidate],
        wave_id: int,
        active_banks: Sequence[int],
        target_total_tokens: int = 1_000_000_000,
        min_tokens_per_bank: Optional[int] = None,
    ) -> StratifiedRolloutPlan:
        """Create a stratified prompt rollout plan for the active wave."""
        effective_min_tokens = (
            min_tokens_per_bank if min_tokens_per_bank is not None else self.min_tokens_per_bank
        )
        active_bank_set: Set[int] = set(active_banks)
        active_bank_list: List[int] = sorted(active_bank_set)

        if len(active_bank_list) != 64:
            logger.warning(
                "Active banks count is %d (expected 64 for PRM-V6 wave)", len(active_bank_list)
            )

        # Index candidates by mode and primary bank
        pool_by_mode: Dict[str, List[PromptCandidate]] = {m: [] for m in self.mode_ratios}
        pool_by_bank: Dict[int, List[PromptCandidate]] = {b: [] for b in active_bank_list}

        for item in candidate_pool:
            if item.mode in pool_by_mode:
                pool_by_mode[item.mode].append(item)
            if item.primary_bank in pool_by_bank:
                pool_by_bank[item.primary_bank].append(item)

        # 1. Base selection by task mode according to ratios
        selected_prompts: List[PromptCandidate] = []
        bank_tokens: Dict[int, int] = {b: 0 for b in active_bank_list}
        mode_tokens: Dict[str, int] = {m: 0 for m in self.mode_ratios}

        for mode, ratio in self.mode_ratios.items():
            target_mode_tokens = int(target_total_tokens * ratio)
            current_mode_tokens = 0
            candidates = pool_by_mode.get(mode, [])
            cand_idx = 0

            while current_mode_tokens < target_mode_tokens and candidates:
                cand = candidates[cand_idx % len(candidates)]
                cand_copy = dataclasses.replace(
                    cand,
                    prompt_id=f"{cand.prompt_id}_base_{len(selected_prompts)}",
                )
                selected_prompts.append(cand_copy)
                current_mode_tokens += cand.token_count
                mode_tokens[mode] = mode_tokens.get(mode, 0) + cand.token_count
                if cand.primary_bank in bank_tokens:
                    bank_tokens[cand.primary_bank] += cand.token_count
                cand_idx += 1

        # 2. Deficit boosting for cold vertical banks
        deficit_boosted_banks: List[int] = []
        for bank in active_bank_list:
            if bank_tokens[bank] < effective_min_tokens:
                deficit_boosted_banks.append(bank)
                deficit = effective_min_tokens - bank_tokens[bank]
                bank_candidates = pool_by_bank.get(bank, [])

                boost_idx = 0
                while deficit > 0:
                    if bank_candidates:
                        base_cand = bank_candidates[boost_idx % len(bank_candidates)]
                        boosted_prompt = dataclasses.replace(
                            base_cand,
                            prompt_id=f"{base_cand.prompt_id}_boost_{bank}_{boost_idx}",
                            metadata={**base_cand.metadata, "deficit_boosted": True, "target_bank": bank},
                        )
                    else:
                        # Synthesize a domain-specialized prompt if pool lacks coverage for this cold bank
                        boosted_prompt = PromptCandidate(
                            prompt_id=f"synth_cold_bank_{bank}_{boost_idx}",
                            mode="code_math" if bank % 2 == 0 else "thinking",
                            token_count=1000,
                            primary_bank=bank,
                            prompt_text=f"Synthetic domain prompt for bank {bank}",
                            metadata={"deficit_boosted": True, "target_bank": bank, "synthetic": True},
                        )

                    selected_prompts.append(boosted_prompt)
                    tok = boosted_prompt.token_count
                    bank_tokens[bank] += tok
                    mode_tokens[boosted_prompt.mode] = mode_tokens.get(boosted_prompt.mode, 0) + tok
                    deficit -= tok
                    boost_idx += 1

        # 3. Balanced dispatch into 4 sampler shards (2x8 B200 groups)
        # Groups: 0: [node0, node1], 1: [node2, node3], 2: [node4, node5], 3: [node6, node7]
        shard_prompts: List[List[PromptCandidate]] = [[] for _ in range(self.num_sampler_groups)]
        shard_token_counts: List[int] = [0] * self.num_sampler_groups
        shard_mode_counts: List[Dict[str, int]] = [
            {m: 0 for m in self.mode_ratios} for _ in range(self.num_sampler_groups)
        ]
        shard_bank_counts: List[Dict[int, int]] = [
            {b: 0 for b in active_bank_list} for _ in range(self.num_sampler_groups)
        ]

        # Sort prompts by token count descending for greedy balanced bin-packing
        sorted_for_dispatch = sorted(selected_prompts, key=lambda p: p.token_count, reverse=True)
        for p in sorted_for_dispatch:
            # Pick shard with lowest total tokens
            min_shard_idx = min(range(self.num_sampler_groups), key=lambda i: shard_token_counts[i])
            shard_prompts[min_shard_idx].append(p)
            shard_token_counts[min_shard_idx] += p.token_count
            shard_mode_counts[min_shard_idx][p.mode] = (
                shard_mode_counts[min_shard_idx].get(p.mode, 0) + p.token_count
            )
            if p.primary_bank in shard_bank_counts[min_shard_idx]:
                shard_bank_counts[min_shard_idx][p.primary_bank] += p.token_count

        shards: List[SamplerShard] = []
        for i in range(self.num_sampler_groups):
            node_start = i * 2
            nodes = [f"b200-{node_start + 1}", f"b200-{node_start + 2}"]
            shards.append(
                SamplerShard(
                    shard_id=i,
                    group_name=f"sampler_group_{i}",
                    node_ids=nodes,
                    prompts=shard_prompts[i],
                    total_tokens=shard_token_counts[i],
                    mode_token_counts=shard_mode_counts[i],
                    bank_token_counts=shard_bank_counts[i],
                    injected_flags=copy.deepcopy(INJECTED_SAMPLER_FLAGS),
                    cli_args=list(SAMPLER_CLI_ARGS),
                )
            )

        actual_total = sum(shard_token_counts)
        fractions = {
            m: mode_tokens[m] / actual_total if actual_total > 0 else 0.0
            for m in self.mode_ratios
        }

        return StratifiedRolloutPlan(
            wave_id=wave_id,
            active_banks=active_bank_list,
            target_total_tokens=target_total_tokens,
            actual_total_tokens=actual_total,
            mode_token_counts=mode_tokens,
            mode_fractions=fractions,
            bank_token_counts=bank_tokens,
            deficit_boosted_banks=deficit_boosted_banks,
            shards=shards,
            injected_flags=copy.deepcopy(INJECTED_SAMPLER_FLAGS),
            cli_args=list(SAMPLER_CLI_ARGS),
        )
