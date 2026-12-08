"""Engine provenance of agentic samples behind an engine pool (dependency-free).

The records proxy names the engine of each turn behind an engine pool (turn
provenance :data:`TURN_ENGINE_ID`, and :data:`TURN_MIGRATED` ``"true"`` when the
session moved to that engine for the call). A sample's provenance is the
island's record plus the engines of its turns (:data:`ENGINES` {engine id:
{``turns``, ``tokens`` (generated tokens), and the engine's hardware fields
:data:`ENGINE_FIELDS`}} and :data:`ENGINE_MIGRATIONS`); a group's sums its
samples'. Without an engine pool no turn names an engine and the provenance is
the island's record, key for key.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

UNKNOWN = "unknown"
# keys of a sample's / group's provenance with several engines
ENGINES = "engines"
ENGINE_MIGRATIONS = "engine_migrations"
# A turn's provenance keys behind an engine pool (the records proxy writes them): the engine
# that served the call, and "true" when the session moved to it for this call. They differ
# between the turns of one sample (PER_TURN_KEYS).
TURN_ENGINE_ID = "engine_id"
TURN_MIGRATED = "migrated"
PER_TURN_KEYS = (TURN_ENGINE_ID, TURN_MIGRATED)
# A turn record's hardware fields kept per engine in ``provenance.engines``
ENGINE_FIELDS = ("device_family", "card_model", "engine", "engine_version", "precision")


def turn_engines(turns: Sequence[Any]) -> tuple[dict[str, dict[str, Any]], int]:
    """The engines that served ``turns``:
    ``({engine_id: {"turns", "tokens", *ENGINE_FIELDS}}, migrations)``; empty when
    no turn names its engine (one engine)."""
    engines: dict[str, dict[str, Any]] = {}
    migrations = 0
    for turn in turns:
        record = getattr(turn, "provenance", None) or {}
        engine_id = record.get(TURN_ENGINE_ID)
        if engine_id is None:
            continue
        entry = engines.setdefault(str(engine_id), {"turns": 0, "tokens": 0,
                                                    **{k: str(record.get(k, UNKNOWN)) for k in ENGINE_FIELDS}})
        entry["turns"] += 1
        entry["tokens"] += len(getattr(turn, "completion_ids", ()) or ())
        migrations += int(record.get(TURN_MIGRATED) == "true")
    return engines, migrations


def sample_provenance(provenance: Mapping[str, Any], turns: Sequence[Any]) -> dict[str, Any]:
    """A sample's ``metadata.provenance``: the island's record, plus the engines of
    its turns when an engine pool routed them."""
    engines, migrations = turn_engines(turns)
    if not engines:
        return dict(provenance)
    return {**provenance, ENGINES: dict(sorted(engines.items())), ENGINE_MIGRATIONS: migrations}


def group_provenance(provenance: Mapping[str, Any], samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A group's buffer entry provenance: the island's record, plus the engines of
    its samples summed (``turns``, ``tokens``, ``engine_migrations``) when any
    sample has them; the island's record unchanged otherwise."""
    engines: dict[str, dict[str, Any]] = {}
    migrations = 0
    for sample in samples:
        record = (sample.get("metadata") or {}).get("provenance") or {}
        for engine_id, one in (record.get(ENGINES) or {}).items():
            entry = engines.setdefault(str(engine_id), {"turns": 0, "tokens": 0,
                                                        **{k: one.get(k, UNKNOWN) for k in ENGINE_FIELDS}})
            entry["turns"] += int(one.get("turns", 0))
            entry["tokens"] += int(one.get("tokens", 0))
        migrations += int(record.get(ENGINE_MIGRATIONS, 0))
    if not engines:
        return dict(provenance)
    return {**provenance, ENGINES: dict(sorted(engines.items())), ENGINE_MIGRATIONS: migrations}
