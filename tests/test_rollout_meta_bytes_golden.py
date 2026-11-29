"""The rollout metadata the generate path writes (Miles' two yeto hooks:
``record_trained_groups`` then ``extract_rollout_metadata``) is locked byte for byte.

The writer was split into the shared ``rollout_metadata_payload`` (also used by the
debug-rollout replay, image adopt's trainer smoke); the customer K3.1 path must keep
the exact bytes it wrote before. The golden files were written by origin/main
f56395737 (before the split) from the cases below; ``YETO_WRITE_META_GOLDEN=1``
rewrites them."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_rl_miles_adapter_rollout import Call, Sample, Span, Status

from yeto.rl.adapters.miles import rollout_meta_hook as hook
from yeto.rl.adapters.miles.proc_state import reset_proc_state
from yeto.rl.adapters.miles.rollout import policy_token

GOLDEN = Path(__file__).parent / "fixtures" / "rollout_meta_golden"
TOKEN = policy_token(4, "b" * 64)


def _group(gi, rewards, *, token=TOKEN, status=Status.COMPLETED, rollout_id=4, meta=None, length=5):
    return [Sample(index=gi * 10 + i, group_index=gi, reward=r, rollout_id=rollout_id,
                   response_length=length + i, weight_versions=[Call([Span(token)])], status=status,
                   metadata=dict(meta(i) if callable(meta) else (meta or {})))
            for i, r in enumerate(rewards)]


class _Source:
    """Miles RolloutDataSource cursor fields (data_cursor / submitted_groups)."""

    def __init__(self, offset, index):
        self.sample_offset, self.epoch_id, self.sample_group_index, self.sample_index = offset, 0, index, offset * 2
        self.buffer = []


def _segments(trial):
    return lambda i: {"compaction": {"segment_index": i, "trajectory_id": f"t{trial}", "segment_tokens": 1,
                                     "tokens_after": 0}}


def _cases():
    """name -> (args, [(kept groups, all groups, data_source, round_counts)] per rollout)."""
    plain = SimpleNamespace()
    kept = [_group(0, [1.0, 0.0]), _group(2, [1.0, 1.0])]
    aborted = [_group(1, [0.0, 0.0], status=Status.ABORTED)]
    elastic = SimpleNamespace(yeto_rl_elastic_metadata=True)
    summary = SimpleNamespace(yeto_rl_batch_summary=True)
    rich = [_group(3, [0.25, 0.75], meta={"difficulty": "hard", "advantage": 0.5}),
            _group(5, [1.0, 0.0], meta=lambda i: {"difficulty": "easy", "advantage": [0.1, -0.1 * i]})]
    compacted = [_group(7, [1.0, 1.0], meta=_segments(0), length=3)]
    async_args = SimpleNamespace(yeto_rl_elastic_metadata=True)
    return {
        "plain": (plain, [(kept, kept + aborted, None, None)]),
        "elastic_two_rounds": (elastic, [
            (kept, kept + aborted, _Source(4, 3), None),
            ([_group(4, [0.0, 1.0], rollout_id=5)], [_group(4, [0.0, 1.0], rollout_id=5)], _Source(6, 5), None)]),
        "batch_summary": (summary, [(rich, rich, None, None)]),
        "compaction": (plain, [(compacted, compacted, None, None)]),
        "fully_async_round_counts": (async_args, [
            (kept, kept, _Source(4, 3), {"submitted_groups": 3, "stale_dropped_groups": None})]),
    }


def _run(name, sink: Path) -> list[bytes]:
    reset_proc_state()
    args, rollouts = _cases()[name]
    out = []
    for kept, everything, source, counts in rollouts:
        before = set(sink.iterdir()) if sink.exists() else set()
        hook.record_trained_groups(args, kept)
        ordered = sorted(everything, key=lambda g: g[0].index)
        if counts is None:
            hook.extract_rollout_metadata(args, ordered, source)
        else:
            hook.extract_rollout_metadata(args, kept, source, round_counts=counts)
        (path,) = set(sink.iterdir()) - before
        out.append(path.read_bytes())
        path.unlink()
    return out


@pytest.mark.parametrize("name", sorted(_cases()))
def test_generate_path_metadata_is_byte_identical_to_main(name, tmp_path, monkeypatch):
    sink = tmp_path / "sink"
    monkeypatch.setenv(hook.META_SINK_ENV, f"dir:{sink}")
    monkeypatch.delenv(hook.ELASTIC_METADATA_ENV, raising=False)
    monkeypatch.delenv(hook.BATCH_SUMMARY_ENV, raising=False)
    got = _run(name, sink)
    path = GOLDEN / f"{name}.json"
    if os.environ.get("YETO_WRITE_META_GOLDEN") == "1":
        GOLDEN.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([g.decode() for g in got], indent=1) + "\n")
    want = [w.encode() for w in json.loads(path.read_text())]
    assert got == want
