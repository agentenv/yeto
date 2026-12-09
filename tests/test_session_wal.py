"""Unit tests for ``yeto.rl.engine.session_wal`` (local NVMe SQLite WAL + binary sidecars).

Covers:
* restrictive permissions (0700 dirs, 0600 DB/lock/blobs) and SQLite WAL PRAGMAs;
* exclusive flock split-brain prevention (in-process and cross-process);
* host_meta init/resume, incarnation continuity, max_recovery_age_s, and mismatch refusal;
* atomic 6-table persistence and full snapshot reload (inline & large sidecar vectors,
  top-K, R3 arrays, compaction segments);
* per-segment latest-only R3 retention and content-addressed blob deduplication GC;
* sidecar corruption detection (missing file, bit flip, metadata mismatch, path traversal);
* rollback cleanup when a SQLite write fails after staging sidecars;
* group settlement blob reclamation, orphan sweep, WAL checkpointing, and bounded disk usage;
* multi-threaded concurrent turn persistence.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from yeto.rl.engine import session_wal as sw


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _seed_tree(
    wal: sw.SessionWAL,
    *,
    group_key: str = "g0",
    rollout_id: int = 0,
    position: int = 0,
    dispense_position: int | None = 10,
    trajectory_id: str = "traj-0",
    session_id: str = "rec0",
    proxy_token: str = "tok-secret-url-value",
    segment_index: int = 0,
) -> None:
    wal.upsert_group(
        group_key,
        rollout_id=rollout_id,
        position=position,
        dispense_position=dispense_position,
        item={"prompt_id": f"row{position}", "prompt": "solve task", "metadata": {"row": position}},
        round_cursor={"dispensed": position + 1},
        group_version=7,
        started_at=1000.5,
        status=sw.GROUP_ACTIVE,
    )
    wal.upsert_trial(
        trajectory_id,
        group_key=group_key,
        slot_index=0,
        attempt=0,
        proxy_token=proxy_token,
        sandbox_handle={"provider": "remote-docker", "sandbox_id": f"cid-{trajectory_id}"},
        agent_sentinel_path="/logs/agent/.yeto_agent.exit",
        status=sw.TRIAL_RUNNING,
    )
    wal.upsert_session(
        session_id,
        trajectory_id=trajectory_id,
        chain_id=0,
        affinity=f"{trajectory_id}/{session_id}",
        tools=[{"type": "function", "function": {"name": "bash"}}],
        chain_messages=[{"role": "user", "content": "hi"}],
        chain_generated=[],
        gateway_state={"replays": 0},
    )
    wal.upsert_segment(
        session_id,
        segment_index,
        head=[],
        base_index=0,
        n_context=1,
        compaction_meta={"kept_steps": None},
    )


# -- permissions, schema & exclusive lock ------------------------------------


def test_permissions_pragmas_and_six_tables(tmp_path):
    wal_dir = tmp_path / "wal"
    with sw.SessionWAL(wal_dir) as wal:
        assert _mode(wal_dir) == 0o700
        assert _mode(wal.blobs_dir) == 0o700
        assert _mode(wal.db_path) == 0o600
        assert _mode(wal.lock_path) == 0o600

        conn = wal._require_open()
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 2  # FULL
        assert int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) == 1

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == {"host_meta", "groups", "trials", "sessions", "segments", "turns"}

        ref = wal.write_blob(np.arange(12, dtype=np.int32).reshape(3, 4))
        blob_path = wal_dir / ref.path
        assert _mode(blob_path.parent) == 0o700
        assert _mode(blob_path) == 0o600


def test_exclusive_flock_prevents_split_brain_in_process_and_subprocess(tmp_path):
    wal_dir = tmp_path / "wal"
    wal = sw.SessionWAL(wal_dir)
    try:
        with pytest.raises(sw.SessionWALLockError, match="already locked"):
            sw.SessionWAL(wal_dir)

        code = (
            "import sys\n"
            "from yeto.rl.engine.session_wal import SessionWAL, SessionWALLockError\n"
            f"try:\n    SessionWAL({str(wal_dir)!r})\n"
            "except SessionWALLockError:\n    sys.exit(42)\n"
            "sys.exit(0)\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 42, f"expected lock refusal exit 42, got {proc.returncode}: {proc.stderr}"
    finally:
        wal.close()

    # After close, lock is released and reopening succeeds.
    with sw.SessionWAL(wal_dir) as reopened:
        assert reopened.read_host_meta() is None


# -- host_meta continuity & validation ---------------------------------------


def test_host_meta_init_continuity_age_limit_and_mismatch_refusal(tmp_path):
    now = [1000.0]
    secret_hash = sw.path_secret_digest("proxy-path-secret-value")
    assert secret_hash is not None and len(secret_hash) == 64
    assert sw.path_secret_digest(None) is None and sw.path_secret_digest("") is None

    wal_dir = tmp_path / "wal"
    with sw.SessionWAL(wal_dir, clock=lambda: now[0]) as wal:
        meta, recovered = wal.init_or_resume_host(
            run_prefix="run-1",
            sampler_id="s0",
            incarnation="inc-alpha",
            proxy_listen="192.0.2.1:18080",
            path_secret_sha256=secret_hash,
        )
        assert not recovered
        assert (meta.schema_version, meta.incarnation, meta.epoch, meta.status) == (1, "inc-alpha", 1, sw.HOST_ACTIVE)
        assert meta.path_secret_sha256 == secret_hash
        _seed_tree(wal, group_key="g0")

    # Restart within max_recovery_age_s preserves incarnation and bumps epoch.
    now[0] = 1200.0
    with sw.SessionWAL(wal_dir, clock=lambda: now[0]) as wal:
        # Identity mismatches are refused before mutating host_meta.
        for bad in (
            {"run_prefix": "run-other"},
            {"sampler_id": "s9"},
            {"proxy_listen": "192.0.2.2:18080"},
            {"path_secret_sha256": sw.path_secret_digest("wrong-secret")},
        ):
            params = {
                "run_prefix": "run-1",
                "sampler_id": "s0",
                "incarnation": "inc-beta",
                "proxy_listen": "192.0.2.1:18080",
                "path_secret_sha256": secret_hash,
                **bad,
            }
            with pytest.raises(sw.SessionWALMismatchError):
                wal.init_or_resume_host(**params)

        meta, recovered = wal.init_or_resume_host(
            run_prefix="run-1",
            sampler_id="s0",
            incarnation="inc-beta",
            proxy_listen="192.0.2.1:18080",
            path_secret_sha256=secret_hash,
            max_recovery_age_s=900.0,
        )
        assert recovered is True
        assert meta.incarnation == "inc-alpha" and meta.epoch == 2

    # Restart past max_recovery_age_s does not continue the old incarnation.
    now[0] = 3000.0
    with sw.SessionWAL(wal_dir, clock=lambda: now[0]) as wal:
        meta, recovered = wal.init_or_resume_host(
            run_prefix="run-1",
            sampler_id="s0",
            incarnation="inc-gamma",
            proxy_listen="192.0.2.1:18080",
            path_secret_sha256=secret_hash,
            max_recovery_age_s=900.0,
        )
        assert recovered is False
        assert meta.incarnation == "inc-gamma" and meta.epoch == 3
        wal.settle_group("g0")
        wal.mark_clean_stop()
        assert wal.read_host_meta().status == sw.HOST_CLEAN_STOP

    # Restart after all groups settled adopts fresh incarnation.
    now[0] = 3010.0
    with sw.SessionWAL(wal_dir, clock=lambda: now[0]) as wal:
        meta, recovered = wal.init_or_resume_host(
            run_prefix="run-1",
            sampler_id="s0",
            incarnation="inc-delta",
            proxy_listen="192.0.2.1:18080",
            path_secret_sha256=secret_hash,
            max_recovery_age_s=900.0,
        )
        assert recovered is False
        assert meta.incarnation == "inc-delta" and meta.epoch == 4

    # Unsupported schema_version is refused.
    conn = sqlite3.connect(str(wal_dir / sw.DB_FILENAME))
    conn.execute("UPDATE host_meta SET schema_version = 99 WHERE id = 1")
    conn.commit()
    conn.close()
    with sw.SessionWAL(wal_dir, clock=lambda: now[0]) as wal:
        with pytest.raises(sw.SessionWALMismatchError, match="schema_version"):
            wal.init_or_resume_host(
                run_prefix="run-1",
                sampler_id="s0",
                incarnation="inc-eps",
                proxy_listen="192.0.2.1:18080",
                path_secret_sha256=secret_hash,
            )


# -- atomic turn persistence, sidecar roundtrip & R3 latest-only --------------


def test_full_snapshot_roundtrip_and_latest_only_r3_per_segment(tmp_path):
    wal_dir = tmp_path / "wal"
    r3_t0 = np.arange(24, dtype=np.int16).reshape(4, 3, 2)
    r3_t1 = np.arange(100, 136, dtype=np.int16).reshape(6, 3, 2)
    r3_seg1 = np.arange(200, 218, dtype=np.int16).reshape(3, 3, 2)
    top_ids_t0 = np.array([[10, 11], [12, 13]], dtype=np.int32)
    top_lp_t0 = np.array([[-0.1, -1.2], [-0.2, -1.5]], dtype=np.float32)

    # Low inline threshold forces long prompt_added into a sidecar blob too.
    with sw.SessionWAL(wal_dir, inline_array_threshold=4) as wal:
        _seed_tree(wal)
        res0 = wal.record_turn(
            "rec0",
            0,
            0,
            kind="action",
            prompt_added=[1, 2, 3, 4, 5, 6],  # > 4 -> sidecar
            stop_added=[99],
            completion=[10, 11],  # <= 4 -> inline
            logprobs=[-0.1, -0.2],
            finish_reason="stop",
            policy_version=7,
            provenance={"engine_id": "e0", "sampler_id": "s0"},
            render_diff=None,
            top_ids=top_ids_t0,
            top_logprobs=top_lp_t0,
            routed_experts=r3_t0,
            r3_cut=True,
            served_at=1001.25,
            segment_update={"n_context": 2, "last_stop": "<|eot|>", "last_finish": "stop"},
            session_update={
                "chain_messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                "chain_generated": [{"role": "assistant", "content": "ok"}],
                "gateway_state": {"replays": 1},
            },
        )
        assert res0.r3_ref is not None and (wal_dir / res0.r3_ref.path).exists()
        assert res0.evicted_r3_blobs == 0

        # Second turn in segment 0 replaces turn 0's R3 and unlinks turn 0's R3 blob.
        res1 = wal.record_turn(
            "rec0",
            0,
            1,
            kind="action",
            prompt_added=[20, 21],
            completion=[30, 31],
            logprobs=[-0.3, -0.4],
            finish_reason="stop",
            policy_version=8,
            provenance={"engine_id": "e1", "migrated": "true"},
            routed_experts=r3_t1,
            r3_cut=False,
            served_at=1005.5,
        )
        assert res1.evicted_r3_blobs == 1
        assert not (wal_dir / res0.r3_ref.path).exists()
        assert res1.r3_ref is not None and (wal_dir / res1.r3_ref.path).exists()

        # Compaction opens segment 1; its R3 must NOT evict segment 0's latest R3.
        wal.upsert_segment(
            "rec0",
            1,
            head=[{"role": "system", "content": "summary"}],
            base_index=2,
            n_context=1,
            compaction_meta={"kept_steps": 1, "summary_ok": True},
        )
        res2 = wal.record_turn(
            "rec0",
            1,
            0,
            kind="action",
            prompt_added=[40, 41],
            completion=[50],
            logprobs=[-0.05],
            finish_reason="stop",
            policy_version=8,
            provenance={"engine_id": "e1"},
            routed_experts=r3_seg1,
        )
        assert res2.evicted_r3_blobs == 0
        assert (wal_dir / res1.r3_ref.path).exists()
        assert res2.r3_ref is not None and (wal_dir / res2.r3_ref.path).exists()

    # Reopen and verify every single field and array matches bit-for-bit.
    with sw.SessionWAL(wal_dir, inline_array_threshold=4) as wal:
        active = wal.load_active_groups()
        assert len(active) == 1
        gsnap = active[0]
        assert gsnap.group.group_key == "g0" and gsnap.group.dispense_position == 10
        assert gsnap.group.group_version == 7
        assert len(gsnap.trials) == 1
        tsnap = gsnap.trials[0]
        assert tsnap.trial.proxy_token == "tok-secret-url-value"
        assert tsnap.trial.sandbox_handle == {"provider": "remote-docker", "sandbox_id": "cid-traj-0"}
        assert tsnap.trial.last_turn_at is not None
        assert len(tsnap.sessions) == 1
        ssnap = tsnap.sessions[0]
        assert ssnap.session.gateway_state == {"replays": 1}
        assert len(ssnap.session.chain_messages) == 2
        assert [seg.segment_index for seg in ssnap.segments] == [0, 1]
        assert ssnap.segments[0].last_stop == "<|eot|>"
        assert ssnap.segments[1].compaction_meta == {"kept_steps": 1, "summary_ok": True}

        t0, t1 = ssnap.turns_by_segment[0]
        assert t0.prompt_added == (1, 2, 3, 4, 5, 6)
        assert t0.stop_added == (99,)
        assert t0.completion == (10, 11)
        assert t0.logprobs == (-0.1, -0.2)
        assert t0.served_at == 1001.25
        assert t0.routed_experts is None and t0.r3_cut is False
        np.testing.assert_array_equal(t0.top_ids, top_ids_t0)
        np.testing.assert_array_equal(t0.top_logprobs, top_lp_t0)

        np.testing.assert_array_equal(t1.routed_experts, r3_t1)
        assert t1.provenance == {"engine_id": "e1", "migrated": "true"}

        (t_seg1,) = ssnap.turns_by_segment[1]
        np.testing.assert_array_equal(t_seg1.routed_experts, r3_seg1)


# -- corruption detection & rollback safety ----------------------------------


def test_sidecar_corruption_missing_bitflip_metadata_and_traversal(tmp_path):
    wal_dir = tmp_path / "wal"
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)

    with sw.SessionWAL(wal_dir) as wal:
        _seed_tree(wal)
        res = wal.record_turn(
            "rec0",
            0,
            0,
            kind="action",
            prompt_added=[1, 2],
            completion=[3],
            logprobs=[-0.5],
            finish_reason="stop",
            provenance={"engine_id": "e0"},
            routed_experts=arr,
        )
        assert res.r3_ref is not None
        blob_path = wal_dir / res.r3_ref.path
        orig = blob_path.read_bytes()

        # 1. Bit flip -> sha256 checksum mismatch
        flipped = bytearray(orig)
        flipped[-1] ^= 0xFF
        blob_path.write_bytes(bytes(flipped))
        with pytest.raises(sw.SessionWALCorruptionError, match="checksum mismatch"):
            wal.load_group("g0")

        # 2. Missing file -> corruption error
        blob_path.unlink()
        with pytest.raises(sw.SessionWALCorruptionError, match="missing sidecar blob"):
            wal.load_group("g0")

        # 3. Restore file, tamper shape metadata in SQLite -> metadata mismatch
        blob_path.write_bytes(orig)
        bad_meta = {**res.r3_ref.to_dict(), "shape": [2, 8]}
        conn = wal._require_open()
        with conn:
            conn.execute("UPDATE turns SET r3_blob = ?", (json.dumps(bad_meta),))
        with pytest.raises(sw.SessionWALCorruptionError, match="metadata mismatch"):
            wal.load_group("g0")

        # 4. Path traversal in blob ref -> refused
        evil = {**res.r3_ref.to_dict(), "path": "../../etc/passwd"}
        with pytest.raises(sw.SessionWALCorruptionError, match="escapes blobs_dir"):
            wal.read_blob(json.dumps(evil))


def test_failed_turn_transaction_cleans_up_staged_sidecar(tmp_path):
    wal_dir = tmp_path / "wal"
    with sw.SessionWAL(wal_dir) as wal:
        # Missing foreign key (no session/segment) fails the SQLite transaction.
        with pytest.raises(sqlite3.IntegrityError):
            wal.record_turn(
                "missing-session",
                0,
                0,
                kind="action",
                prompt_added=[1],
                completion=[2],
                logprobs=[-0.1],
                finish_reason="stop",
                provenance={},
                routed_experts=np.ones((2, 2, 2), dtype=np.int16),
            )
        # No leaked .npy file left behind in blobs/.
        assert list(wal.blobs_dir.rglob("*.npy")) == []


# -- GC, dedup safety & bounded disk usage -----------------------------------


def test_settle_group_gc_respects_dedup_and_bounds_disk_usage(tmp_path):
    now = [100.0]
    wal_dir = tmp_path / "wal"
    shared_r3 = np.full((8, 4, 2), 7, dtype=np.int16)

    with sw.SessionWAL(wal_dir, checkpoint_interval_s=30.0, clock=lambda: now[0]) as wal:
        _seed_tree(wal, group_key="g0", position=0, trajectory_id="t0", session_id="s0")
        _seed_tree(wal, group_key="g1", position=1, trajectory_id="t1", session_id="s1")

        r0 = wal.record_turn(
            "s0", 0, 0, kind="action", prompt_added=[1], completion=[2], logprobs=[-0.1],
            finish_reason="stop", provenance={}, routed_experts=shared_r3,
        )
        r1 = wal.record_turn(
            "s1", 0, 0, kind="action", prompt_added=[1], completion=[2], logprobs=[-0.1],
            finish_reason="stop", provenance={}, routed_experts=shared_r3,
        )
        assert r0.r3_ref == r1.r3_ref  # content-addressed deduplication
        blob_file = wal_dir / r0.r3_ref.path

        # Settling g0 must NOT unlink the blob still referenced by g1.
        assert wal.settle_group("g0") == 0
        assert blob_file.exists()
        assert wal.load_group("g1") is not None
        np.testing.assert_array_equal(wal.load_group("g1").trials[0].sessions[0].turns_by_segment[0][0].routed_experts, shared_r3)

        # Settling g1 now unlinks the blob.
        now[0] += 35.0
        assert wal.settle_group("g1", status=sw.GROUP_ABANDONED) == 1
        assert not blob_file.exists()

        # Plant an orphaned .npy and .tmp file (simulating crash before SQLite commit).
        orphan_dir = wal.blobs_dir / "ff"
        orphan_dir.mkdir(mode=0o700, exist_ok=True)
        (orphan_dir / "ff_orphan.npy").write_bytes(b"junk")
        (orphan_dir / ".partial.tmp").write_bytes(b"partial")

        stats = wal.gc_and_checkpoint(purge_settled_older_than_s=0.0, sweep_orphan_blobs=True, truncate=True)
        assert stats.groups_purged == 2
        assert stats.orphan_blobs_deleted == 2
        assert stats.checkpointed is True
        assert list(wal.blobs_dir.rglob("*")) == []
        assert wal.list_groups() == []

        # Run 25 sequential groups with large R3 arrays, settling each: disk usage stays bounded.
        sizes: list[int] = []
        for idx in range(25):
            now[0] += 5.0
            gk = f"seq-{idx}"
            _seed_tree(wal, group_key=gk, rollout_id=idx, position=idx, trajectory_id=f"tr-{idx}", session_id=f"se-{idx}")
            payload = np.full((64, 8, 4), idx, dtype=np.int16)
            wal.record_turn(
                f"se-{idx}", 0, 0, kind="action", prompt_added=[1, 2], completion=[3], logprobs=[-0.2],
                finish_reason="stop", provenance={}, routed_experts=payload,
            )
            deleted = wal.settle_group(gk)
            assert deleted == 1
            if idx % 5 == 4:
                wal.gc_and_checkpoint(purge_settled_older_than_s=0.0)
            sizes.append(wal.disk_usage_bytes())

        assert list(wal.blobs_dir.rglob("*.npy")) == []
        # Final disk footprint after GC should stay bounded (not linearly growing with 25 groups * ~4KB blobs).
        assert sizes[-1] < 256 * 1024


# -- thread safety ------------------------------------------------------------


def test_concurrent_threads_persist_independent_groups_safely(tmp_path):
    wal_dir = tmp_path / "wal"
    errors: list[BaseException] = []
    with sw.SessionWAL(wal_dir) as wal:
        def worker(idx: int) -> None:
            try:
                gk = f"cg-{idx}"
                _seed_tree(wal, group_key=gk, rollout_id=0, position=idx, trajectory_id=f"ct-{idx}", session_id=f"cs-{idx}")
                for turn in range(4):
                    wal.record_turn(
                        f"cs-{idx}",
                        0,
                        turn,
                        kind="action",
                        prompt_added=[idx, turn],
                        completion=[100 + turn],
                        logprobs=[-0.1],
                        finish_reason="stop",
                        provenance={"engine_id": "e0"},
                        routed_experts=np.full((4, 2, 2), idx * 10 + turn, dtype=np.int16),
                    )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        active = wal.load_active_groups()
        assert len(active) == 6
        for gsnap in active:
            turns = gsnap.trials[0].sessions[0].turns_by_segment[0]
            assert len(turns) == 4
            assert all(t.routed_experts is None for t in turns[:-1])
            assert turns[-1].routed_experts is not None
