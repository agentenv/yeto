"""The syncer checkpoint disk estimate and check (yeto.launch.syncer_disk)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yeto.launch import syncer_disk

GIB = 1 << 30
CKPT = 32 * GIB  # a 4B full-parameter syncer: params + momentum in f32


def _est(ckpt: int = CKPT, evals: int = 0) -> dict:
    return {"synced": "full-parameter", "synced_params": ckpt // 8, "roles": 1, "bytes_per_param": 8,
            "ckpt_bytes": ckpt, "eval_checkpoints": evals, "eval_bytes": ckpt * evals,
            "peak_bytes": 2 * ckpt + ckpt * evals}


def _statvfs(free: int, seen: list | None = None):
    def stat(path: str):
        if seen is not None:
            seen.append(path)
        return SimpleNamespace(f_bavail=free // 4096, f_frsize=4096)
    return stat


def test_a_fresh_syncer_needs_two_checkpoints_free(tmp_path):
    ckpt = str(tmp_path / "home" / "yeto-output" / "yeto-state.ckpt")
    seen: list[str] = []
    refusal, warning = syncer_disk.check(None, [ckpt], statvfs=_statvfs(60 * GIB, seen), est=_est())
    assert refusal and warning is None
    assert "~32.0 GiB" in refusal and "need ~64.0 GiB more" in refusal and "has 60.0 GiB free" in refusal
    assert "No space left on device" in refusal and "at least 4.0 GiB" in refusal
    assert seen == [str(tmp_path)]  # the nearest existing parent of the checkpoint's directory
    assert syncer_disk.check(None, [ckpt], statvfs=_statvfs(100 * GIB), est=_est()) == (None, None)


def test_an_existing_checkpoint_counts_as_reused_space(tmp_path):
    ckpt = tmp_path / "yeto-state.ckpt"
    with open(ckpt, "wb") as f:  # sparse: 32 GiB of size, no blocks
        f.truncate(CKPT)
    # the 60 GB root of the incident: 32 GiB checkpoint there, ~28 GiB free, the next write needs 32
    refusal, _ = syncer_disk.check(None, [str(ckpt)], statvfs=_statvfs(28 * GIB), est=_est())
    assert refusal and "~32.0 GiB of checkpoints are there already" in refusal and "need ~32.0 GiB more" in refusal
    assert syncer_disk.check(None, [str(ckpt)], statvfs=_statvfs(60 * GIB), est=_est()) == (None, None)


def test_a_thin_margin_is_a_warning(tmp_path):
    ckpt = str(tmp_path / "yeto-state.ckpt")
    refusal, warning = syncer_disk.check(None, [ckpt], statvfs=_statvfs(70 * GIB), est=_est())
    assert refusal is None and "headroom" in warning


def test_evaluation_checkpoints_are_kept_copies(tmp_path):
    refusal, _ = syncer_disk.check(None, [str(tmp_path / "c")], statvfs=_statvfs(90 * GIB), est=_est(evals=1))
    assert refusal and "1 evaluation checkpoint(s) kept" in refusal


def test_no_estimate_no_check(tmp_path):
    def boom(path):
        raise AssertionError("not read")
    assert syncer_disk.check(SimpleNamespace(training_mode="sft"), [str(tmp_path / "c")], statvfs=boom) == (None, None)
    assert syncer_disk.check(None, [], statvfs=boom, est=_est()) == (None, None)


def test_an_unreadable_filesystem_is_a_warning(tmp_path):
    def broken(path):
        raise OSError("gone")
    refusal, warning = syncer_disk.check(None, [str(tmp_path / "c")], statvfs=broken, est=_est())
    assert refusal is None and "not checked" in warning


def _args(**kw):
    base = dict(training_mode="rl", rl_sync_preset="decoupled", tuning="full", fragments=9,
                model="Qwen/Qwen3-4B", outer_delayed_nesterov_period=None, rl_sync_checkpoint_at_steps=None)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def four_b(monkeypatch):
    from yeto.launch import downlink_demand

    monkeypatch.setattr(downlink_demand, "downlink_demand",
                        lambda args, arch=None: {"estimated": True, "synced": "full-parameter",
                                                 "synced_params": 4_000_000_000})
    from yeto.launch import syncer as syncer_mod

    monkeypatch.setattr(syncer_mod, "rl_role_syncers", lambda args: ("actor",))
    monkeypatch.setattr(syncer_mod, "_syncer_checkpoint_at_steps",
                        lambda args: tuple(args.rl_sync_checkpoint_at_steps or ()))


def test_estimate_counts_f32_params_and_momentum(four_b):
    est = syncer_disk.estimate(_args())
    assert est["ckpt_bytes"] == 32_000_000_000 and est["peak_bytes"] == 64_000_000_000
    nesterov = syncer_disk.estimate(_args(outer_delayed_nesterov_period=4))
    assert nesterov["bytes_per_param"] == 12
    evals = syncer_disk.estimate(_args(rl_sync_checkpoint_at_steps=[10, 20]))
    assert evals["peak_bytes"] == 4 * 32_000_000_000


def test_the_dry_run_line_names_the_host_and_size(four_b):
    line = syncer_disk.requirement_line(_args(), "syncer-host")
    assert line.startswith("fleet: syncer disk: needs at least 59.6 GiB free on syncer-host")
    assert "this dry run cannot" in line


def test_a_syncer_vm_disk_flag_below_the_peak_warns(four_b):
    assert syncer_disk.vm_disk_warning(_args(syncer_disk_gib=None)) is None
    assert "--syncer-disk-gib 50" in syncer_disk.vm_disk_warning(_args(syncer_disk_gib=50))
    assert syncer_disk.vm_disk_warning(_args(syncer_disk_gib=200)) is None
