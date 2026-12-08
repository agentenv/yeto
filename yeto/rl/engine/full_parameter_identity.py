"""Identity rules of a full-parameter island, shared by every engine.

The Miles island (``adapters/miles/island_entry.py``) and the verl island
(``adapters/verl/full_parameter_stream.py``) had their own copies of these
rules; both now call this module, so the two engines
cannot drift apart. :func:`island_config_identity` and the policy-hash
declaration of a release (:data:`POLICY_DIGEST_KEY`) are the Miles no-sync
island's.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}")

# The policy hash of a no-sync full-parameter Miles island (``state._full_digest``) mixes
# in the full-parameter identity, whose model config sha256 is the raw bytes of a
# ``config.json``. Scheme 2: that file is the *base* checkpoint's, also when the trainer
# loads a full policy release (``--rl-init-from-release``), whose ``config.json`` the
# HF export wrote again with other bytes. One set of weights then has one hash before
# and after a restart from a release. Before scheme 2 the file was the loaded
# directory's, so a release made by a trainer that started from the base checkpoint
# was hashed differently once loaded (:func:`island_config_identity`).
POLICY_HASH_SCHEME = 2
# ``PolicyRelease.manifest[POLICY_DIGEST_KEY]``: what a trainer of scheme 2 declares about
# the policy hash of its releases: ``{"scheme", "export", "layout"}``
# (:func:`policy_digest_block`). A release without it was hashed by an earlier yeto
# (or by an island that declares nothing, e.g. LoRA).
POLICY_DIGEST_KEY = "policy_digest"
# ``export`` of a release whose weights load back bit-exactly: every parameter written in
# bf16 by Megatron-Bridge from a bf16 trainer into a bf16 checkpoint, nothing quantized.
LOSSLESS_EXPORT = "bf16"
CONFIG_FILE = "config.json"


@dataclass(frozen=True)
class ConfigIdentity:
    """The model config a no-sync full-parameter island binds into its policy hash
    (:func:`island_config_identity`): ``sha256`` of the raw ``config.json`` file,
    ``scheme`` :data:`POLICY_HASH_SCHEME` or None (the legacy rule), and why.
    ``legacy_sha256``: the loaded directory's file, which an earlier process of the run
    may have bound under the legacy rule into the round cuts it wrote; a round cut that
    holds the hash of that identity still restores (``RoundCutCheckpoint.resume``)."""

    sha256: str
    scheme: int | None
    source: str  # "base": the base checkpoint's config.json; "loaded": the loaded directory's
    note: str = ""
    legacy_sha256: str | None = None


def island_config_identity(model_path: str | Path, base_path: str | Path | None = None, *,
                           round_cuts_read: bool = False) -> ConfigIdentity:
    """The config identity of a no-sync full-parameter island that loads ``model_path``
    (``base_path``: the base checkpoint it was swapped from by ``--rl-init-from-release``,
    None when it loads the base itself).

    The base checkpoint's ``config.json`` bytes (scheme 2), so a run's every process
    binds the same file -- the one its first process, started from the base, bound.
    When the base's bytes equal the loaded directory's (no release; a partial-experts
    release, whose overlay links the base's file), this is the identity every earlier
    yeto bound too. When they differ and ``round_cuts_read`` (the island may restore a
    round cut, whose pointer holds a policy hash an earlier process took, perhaps under
    the legacy rule), the loaded directory's bytes are the ``legacy_sha256`` a restored
    cut may also hold. The loaded directory's bytes are the identity itself (the legacy
    rule, no scheme) only when the base checkpoint has no ``config.json``.
    """
    from yeto.provenance import file_sha256

    loaded = Path(model_path) / CONFIG_FILE
    if not loaded.is_file():
        raise ValueError("full-parameter model has no config.json")
    loaded_sha = file_sha256(loaded)
    if base_path is None or Path(base_path).resolve() == Path(model_path).resolve():
        return ConfigIdentity(loaded_sha, POLICY_HASH_SCHEME, "base")
    base = Path(base_path) / CONFIG_FILE
    if not base.is_file():
        return ConfigIdentity(loaded_sha, None, "loaded",
                              f"the base checkpoint {base_path} has no {CONFIG_FILE}: the policy hash "
                              f"binds the loaded directory's (the legacy rule)")
    base_sha = file_sha256(base)
    if base_sha == loaded_sha:
        return ConfigIdentity(base_sha, POLICY_HASH_SCHEME, "base")
    note = (f"the loaded directory's {CONFIG_FILE} differs from the base checkpoint's "
            f"(rewritten by the release export): the policy hash binds the base's")
    if round_cuts_read:
        return ConfigIdentity(base_sha, POLICY_HASH_SCHEME, "base",
                              f"{note}; a round cut an earlier process hashed with the loaded "
                              f"directory's (the legacy rule) still restores", legacy_sha256=loaded_sha)
    return ConfigIdentity(base_sha, POLICY_HASH_SCHEME, "base", note)


def policy_digest_block(*, export: str, layout: dict[str, Any]) -> dict[str, Any]:
    """``PolicyRelease.manifest[POLICY_DIGEST_KEY]`` of a scheme-2 trainer: the scheme,
    the weight format of its full releases (``export``; :data:`LOSSLESS_EXPORT` loads back
    bit-exactly) and the parallel layout its policy hash was taken in (every rank hashes
    its own shard, so another layout hashes the same weights differently)."""
    return {"scheme": POLICY_HASH_SCHEME, "export": str(export), "layout": dict(layout)}


def identity_sha256(value: Any) -> str:
    """SHA256 of the compact, key-sorted JSON of ``value`` (the island identity
    hashes; NaN is not refused, unlike the reward-pipeline hash)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def full_parameter_identity(model_config_sha256: str) -> tuple[str, str]:
    """``(identity layout hash, config hash)`` of a full-parameter island: no
    LoRA layout, the model config is the identity."""
    return model_config_sha256, identity_sha256(
        {"schema": "yeto-full-parameter-mode-v1", "model_config_sha256": model_config_sha256}
    )


def is_sha256(value: Any) -> bool:
    """A lowercase hex SHA256 string."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def local_init(init_mode: str, async_rounds: bool) -> bool:
    """Local init: every island launched by one run loads the same base
    checkpoint, so async rounds keep it as version 0 by default (``auto``);
    the syncer refuses the run if the islands' fragment digests disagree."""
    return init_mode == "local" or (init_mode == "auto" and async_rounds)
