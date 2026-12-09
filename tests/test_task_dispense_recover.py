"""Unit tests for ``DispensedPrompts.recover(..., keep_positions=())``,
``TaskSource.holds_batch``, and ``TaskSource.adopt`` in ``yeto.rl.engine.task_dispense``.

Pure CPU fakes: no Rust syncer binary or network needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yeto.rl.engine import task_dispense as td


class _FakeConn:
    def __init__(self, held: set[int], *, lease_s: float = 60.0) -> None:
        self.held = set(held)
        self.welcome = td.Welcome(
            lease_s=lease_s,
            passes=1,
            max_block=16,
            reconnect=True,
            superseded=None,
            reclaimed=0,
            next=0,
        )
        self.holds_calls: list[list[int]] = []
        self.reports: list[tuple[int, int, list[tuple[int, int]]]] = []
        self.closed = False

    def claim(self, seq: int, count: int) -> td.Grant:
        del seq, count
        return td.Grant(td.WAIT, 0, 0.2, ())

    def report(self, seq: int, entries: Any) -> td.Ack:
        del seq
        for block, kind, ranges in entries:
            self.reports.append((int(block), int(kind), list(ranges)))
            for start, end in ranges:
                for p in range(start, end):
                    self.held.discard(p)
        return td.Ack(0, 0, 0)

    def heartbeat(self) -> None:
        pass

    def holds(self, positions: Any) -> list[bool]:
        pos = [int(p) for p in positions]
        self.holds_calls.append(pos)
        return [p in self.held for p in pos]

    def close(self) -> None:
        self.closed = True


def _prompts(tmp_path: Path, conn: _FakeConn, *, rows: int = 8) -> td.DispensedPrompts:
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": f"p{i}"}) + "\n" for i in range(rows)), encoding="utf-8")
    tasks = td.TaskSource(connect=lambda _inc: conn, block=4, prefetch_blocks=1, incarnation=lambda: 77)
    tasks.start()
    return td.DispensedPrompts(
        path,
        tasks,
        td.PositionMap(rows, seed=0),
        input_key="prompt",
        label_key=None,
        groups_per_round=2,
    )


def test_task_dispense_recover_empty_keep_positions_is_noop_when_nothing_taken(tmp_path):
    conn = _FakeConn(held={0, 1})
    prompts = _prompts(tmp_path, conn)
    try:
        class Entry:
            sampler_round = {"dispense_position": 0}

        res = prompts.recover([Entry()])
        assert res == {"recovered": 0, "released": 0}
        assert conn.holds_calls == []
        assert conn.reports == []
        assert prompts.tasks.stats["lost_reports"] == 0
    finally:
        prompts.tasks.close(release=False)


def test_task_dispense_recover_adopts_kept_settles_written_and_releases_stale(tmp_path):
    # Syncer still holds positions 0 (written before crash), 1 (active), and 3 (stale),
    # while position 2 was already reassigned to another island.
    conn = _FakeConn(held={0, 1, 3})
    prompts = _prompts(tmp_path, conn)
    try:
        # Simulate a stale position 3 already in _owner before recover runs.
        assert prompts.tasks.adopt([3], block=9) == 1
        assert prompts.tasks.taken() == {3}

        class Entry:
            sampler_round = {"dispense_position": 0}

        res = prompts.recover([Entry()], keep_positions=[0, 1, 2])
        assert res == {"recovered": 1, "released": 1, "kept": 1}
        # Only slot 1 remains held & adopted (0 settled trained, 2 not held remotely, 3 released).
        assert prompts.tasks.taken() == {1}
        assert prompts.still_holds(1) is True
        assert prompts.still_holds(2) is False
        assert prompts.still_holds(3) is False

        kinds = {(kind, tuple(ranges)) for _blk, kind, ranges in conn.reports}
        assert (td.TRAINED, ((0, 1),)) in kinds
        assert (td.RELEASE, ((3, 4),)) in kinds
        assert conn.holds_calls and set(conn.holds_calls[0]) == {0, 1, 2}
    finally:
        prompts.tasks.close(release=False)


def test_task_source_holds_batch_and_adopt(tmp_path):
    conn = _FakeConn(held={2, 5})
    prompts = _prompts(tmp_path, conn)
    try:
        assert prompts.tasks.holds_batch([]) == {}
        verdict = prompts.tasks.holds_batch([1, 2, 5, 2, 7])
        assert verdict == {1: False, 2: True, 5: True, 7: False}
        assert prompts.tasks.adopt([2, 5], block=4) == 2
        assert prompts.tasks.adopt([2], block=4) == 0  # idempotent
        assert prompts.tasks.still_holds(2) is True
        assert prompts.tasks.still_holds(5) is True
        assert prompts.tasks.still_holds(7) is False
    finally:
        prompts.tasks.close(release=False)
