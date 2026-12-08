"""yeto.modal_runner without the Modal SDK: config rules, the container
contract, and the launcher-facing ops against a fake `modal` module."""

from __future__ import annotations

import contextlib
import sys
import types

import pytest

from yeto import modal_runner as mr


def _cfg(**kw) -> mr.ModalIslandConfig:
    base = dict(
        app_name="yeto-run", learner_id=1, training_mode="sft", gpu="H100",
        gpus_per_node=8, num_nodes=1, run_script="echo hi", envs={"SYNCER_ADDR": "1.2.3.4:5000"},
    )
    base.update(kw)
    return mr.ModalIslandConfig(**base)


# --- shape rules --------------------------------------------------------------


def test_whole_node_rule_for_multi_container_islands():
    mr.validate_modal_shape("H100", 8, 2)
    mr.validate_modal_shape("H100", 4, 1)  # partial node is fine for one container
    with pytest.raises(ValueError, match="whole nodes: H100:8 per container, not H100:4"):
        mr.validate_modal_shape("H100", 4, 2)
    with pytest.raises(ValueError, match="whole-node GPU"):
        mr.validate_modal_shape("L4", 4, 2)
    with pytest.raises(ValueError, match="no V100"):
        mr.validate_modal_shape("V100", 8, 1)
    with pytest.raises(ValueError, match="1-8 GPUs"):
        mr.validate_modal_shape("H100", 16, 1)


def test_rl_config_requires_a_digest_pinned_image():
    with pytest.raises(ValueError, match="pin the Miles image by digest"):
        _cfg(training_mode="rl", image_ref="ghcr.io/x/miles:latest").validate()
    _cfg(training_mode="rl", image_ref="ghcr.io/x/miles@sha256:" + "a" * 64).validate()
    assert mr.image_ref_from_rl_image("docker:ghcr.io/x/miles@sha256:" + "b" * 64) == "ghcr.io/x/miles@sha256:" + "b" * 64
    with pytest.raises(ValueError, match="must pin a digest"):
        mr.image_ref_from_rl_image("docker:ghcr.io/x/miles:latest")


def test_config_round_trips_through_json():
    cfg = _cfg(pip_requirements=("torch", "peft"), volume_name="v", volume_mount="/root/ckpt")
    assert mr.ModalIslandConfig.from_json(cfg.to_json()) == cfg
    assert cfg.function_name == "island-1" and cfg.gpu_request == "H100:8"
    assert cfg.cpu_request == 32 and cfg.memory_request_mib == 32 * 8 * 1024


# --- the container contract -----------------------------------------------------


def test_container_sees_skypilot_variables_and_runs_the_sky_script():
    env = mr.skypilot_env(rank=1, container_ips=["10.0.0.1", "10.0.0.2"], gpus_per_node=8)
    assert env == {
        "SKYPILOT_NODE_IPS": "10.0.0.1\n10.0.0.2",
        "SKYPILOT_NUM_NODES": "2",
        "SKYPILOT_NODE_RANK": "1",
        "SKYPILOT_NUM_GPUS_PER_NODE": "8",
    }
    cmd = mr.container_command("MASTER_ADDR=$(echo \"$SKYPILOT_NODE_IPS\" | head -n1)\ntorchrun ...")
    assert cmd[:2] == ["bash", "-lc"] and cmd[2].startswith("cd /root/sky_workdir && ")


def test_island_main_runs_script_with_envs(monkeypatch):
    seen = {}

    def fake_call(cmd, env=None):
        seen["cmd"], seen["env"] = cmd, env
        return 0

    monkeypatch.setattr(mr.subprocess, "call", fake_call)
    cfg = _cfg(envs={"SYNCER_ADDR": "1.2.3.4:5000", "LEARNER_ID": "1"})
    assert mr.island_main(cfg.to_json()) == 0
    assert seen["env"]["SYNCER_ADDR"] == "1.2.3.4:5000"
    assert seen["env"]["SKYPILOT_NODE_RANK"] == "0" and seen["env"]["SKYPILOT_NUM_NODES"] == "1"
    assert seen["env"]["HOME"] == "/root"
    monkeypatch.setattr(mr.subprocess, "call", lambda cmd, env=None: 3)
    with pytest.raises(RuntimeError, match="exited with 3"):
        mr.island_main(cfg.to_json())


# --- reachability -------------------------------------------------------------------


def test_syncer_must_be_reachable_from_modal(monkeypatch):
    assert mr.is_public_address("8.8.8.8")
    assert not mr.is_public_address("10.1.2.3") and not mr.is_public_address("127.0.0.1")
    assert mr.resolve_syncer_for_modal("8.8.8.8:5000", None) == "8.8.8.8:5000"
    with pytest.raises(ValueError, match="not reachable from Modal.*--syncer-public-addr"):
        mr.resolve_syncer_for_modal("192.0.2.1:5000", None)
    assert mr.resolve_syncer_for_modal("192.0.2.1:5000", "tunnel.example.com:5000") == "tunnel.example.com:5000"


# --- fake modal SDK -------------------------------------------------------------------


class _Image:
    def __init__(self):
        self.calls = []

    def _rec(self, name, *a, **k):
        self.calls.append((name, a, k))
        return self

    def run_commands(self, *a, **k):
        return self._rec("run_commands", *a, **k)

    def pip_install(self, *a, **k):
        return self._rec("pip_install", *a, **k)

    def add_local_dir(self, *a, **k):
        return self._rec("add_local_dir", *a, **k)

    def add_local_file(self, *a, **k):
        return self._rec("add_local_file", *a, **k)

    def env(self, *a, **k):
        return self._rec("env", *a, **k)


class _Call:
    def __init__(self, cid, outcome="running"):
        self.object_id = cid
        self.outcome = outcome
        self.cancelled = None
        self.logs = types.SimpleNamespace(
            tail=lambda entries=100: iter([types.SimpleNamespace(message="log line")]),
            stream=lambda: iter([types.SimpleNamespace(message="streamed")]),
        )

    def get(self, timeout=None, index=0):
        if self.outcome == "running":
            raise TimeoutError("still running")
        if self.outcome == "failed":
            raise RuntimeError("island exited with 1")
        return 0

    def cancel(self, terminate_containers=False):
        self.cancelled = terminate_containers


def fake_modal(monkeypatch):
    modal = types.ModuleType("modal")
    state = {"functions": {}, "calls": {}, "spawned": [], "deployed": [], "images": []}

    class App:
        def __init__(self, name):
            self.name = name
            state["app"] = self

        def function(self, **kwargs):
            def deco(fn):
                state["functions"][kwargs["name"]] = (fn, kwargs)
                return fn

            return deco

        def deploy(self, name=None):
            state["deployed"].append(name)

    class Image:
        @staticmethod
        def from_registry(tag, **kw):
            img = _Image()
            img.calls.append(("from_registry", (tag,), kw))
            state["images"].append(img)
            return img

        @staticmethod
        def debian_slim(python_version=None):
            img = _Image()
            img.calls.append(("debian_slim", (), {"python_version": python_version}))
            state["images"].append(img)
            return img

    class Function:
        @staticmethod
        def from_name(app_name, name):
            fn, kwargs = state["functions"][name]

            class _F:
                @staticmethod
                def spawn(payload):
                    cid = f"fc-{len(state['spawned'])}"
                    state["spawned"].append((app_name, name, payload))
                    state["calls"][cid] = _Call(cid)
                    return state["calls"][cid]

            return _F

    class FunctionCall:
        @staticmethod
        def from_id(cid):
            return state["calls"][cid]

    modal.App, modal.Image, modal.Function, modal.FunctionCall = App, Image, Function, FunctionCall
    modal.Retries = lambda **kw: ("retries", kw)
    modal.Secret = types.SimpleNamespace(from_dict=lambda d: ("secret", d),
                                         from_name=lambda n: ("named-secret", n))
    modal.Volume = types.SimpleNamespace(from_name=lambda n, create_if_missing=False: ("volume", n))
    modal.enable_output = contextlib.nullcontext
    experimental = types.ModuleType("modal.experimental")
    experimental.clustered = lambda size, rdma=False, **kw: (lambda fn: (state.__setitem__("clustered", (size, rdma)) or fn))
    experimental.get_cluster_info = lambda: types.SimpleNamespace(rank=0, container_ips=["10.0.0.1"])
    modal.experimental = experimental
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "modal.experimental", experimental)
    return state


def test_define_builds_the_function_from_the_config(monkeypatch):
    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg(num_nodes=2, region="us", pip_requirements=("torch",), volume_name="ck", volume_mount="/root/ck")
    ops.define(cfg)
    ops.define(cfg)  # idempotent
    fn, kwargs = state["functions"]["island-1"]
    assert fn is mr.island_main
    assert kwargs["gpu"] == "H100:8" and kwargs["region"] == "us"
    assert kwargs["cpu"] == 32 and kwargs["memory"] == 32 * 8 * 1024
    assert kwargs["retries"] == ("retries", {"max_retries": mr.DEFAULT_RETRIES, "initial_delay": 0.0})
    assert kwargs["secrets"] == [("secret", {"SYNCER_ADDR": "1.2.3.4:5000"})]
    assert kwargs["volumes"] == {"/root/ck": ("volume", "ck")}
    assert state["clustered"] == (2, True)
    (img,) = state["images"]
    names = [c[0] for c in img.calls]
    # add_local_dir(copy=False) must come last: Modal refuses any build
    # step after it (this order failed the first live Modal deploy).
    assert names == ["debian_slim", "pip_install", "env", "add_local_dir"]
    assert img.calls[names.index("add_local_dir")][1][1] == mr.CONTAINER_WORKDIR
    assert "ephemeral_disk" not in kwargs  # Modal's default disk
    # Unpinned single-container island: no region kwarg, no clustered.
    state2 = fake_modal(monkeypatch)
    mr.ModalOps("yeto-run").define(_cfg(learner_id=2))
    assert "region" not in state2["functions"]["island-2"][1] and "clustered" not in state2


def test_rl_island_uses_the_digest_image(monkeypatch):
    state = fake_modal(monkeypatch)
    ref = "ghcr.io/x/miles@sha256:" + "c" * 64
    mr.ModalOps("yeto-run").define(_cfg(training_mode="rl", image_ref=ref, setup_script="pip install x"))
    (img,) = state["images"]
    assert img.calls[0] == ("from_registry", (ref,), {})
    # The setup reads the repo, which is only mounted at start-up, so it
    # must not become a build step (the first live RL deploy failed so).
    assert [c[0] for c in img.calls] == ["from_registry", "env", "add_local_dir"]


def test_rl_setup_runs_in_the_container_before_the_run_script(monkeypatch):
    seen = []

    def fake_call(cmd, env=None):
        seen.append(cmd[2])
        return 0

    monkeypatch.setattr(mr.subprocess, "call", fake_call)
    cfg = _cfg(num_nodes=1, training_mode="rl", setup_script="echo setup", run_script="echo run")
    assert mr.island_main(cfg.to_json()) == 0
    assert seen[0].endswith("echo setup") and seen[1].endswith("echo run")
    monkeypatch.setattr(mr.subprocess, "call", lambda cmd, env=None: 5)
    with pytest.raises(RuntimeError, match="setup exited with 5"):
        mr.island_main(cfg.to_json())


def test_spawn_status_cancel_and_logs(monkeypatch):
    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg()
    ops.define(cfg)
    ops.deploy()
    assert state["deployed"] == ["yeto-run"]
    cid = ops.spawn(cfg)
    assert state["spawned"][0][:2] == ("yeto-run", "island-1")
    assert mr.ModalIslandConfig.from_json(state["spawned"][0][2]) == cfg
    assert ops.status(cid) == "RUNNING"
    state["calls"][cid].outcome = "done"
    assert ops.status(cid) == "SUCCEEDED"
    state["calls"][cid].outcome = "failed"
    assert ops.status(cid) == "FAILED"
    ops.cancel(cid)
    assert state["calls"][cid].cancelled is True
    assert list(ops.tail_logs(cid)) == ["log line"]


class StreamTerminatedError(Exception):
    """grpclib's: the launcher's own connection to Modal dropped."""


class _GRPCStatus:
    def __init__(self, name):
        self.name = name


class GRPCError(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = _GRPCStatus(status)


def test_a_dropped_client_connection_is_not_a_failed_island(monkeypatch, capsys):
    """yeto #14 (k31-mfu16-n1): `StreamTerminatedError: Connection lost` in the launcher's
    poll read FAILED while both containers ran; the finalized island was torn down
    inside its last R2 tape put. A transport error now reads RUNNING, bounded."""
    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg()
    ops.define(cfg)
    cid = ops.spawn(cfg)
    call = state["calls"][cid]
    errors = [StreamTerminatedError("Connection lost"), ConnectionResetError("reset"),
              GRPCError("UNAVAILABLE")]
    call.get = lambda timeout=None, index=0: (_ for _ in ()).throw(errors.pop(0))
    assert [ops.status(cid) for _ in range(3)] == ["RUNNING"] * 3
    assert "status of fc-0 unknown (StreamTerminatedError: Connection lost)" in capsys.readouterr().err
    call.get = lambda timeout=None, index=0: 0
    assert ops.status(cid) == "SUCCEEDED" and ops._transport_errors == {}


def test_transport_errors_in_a_row_end_as_failed(monkeypatch):
    state = fake_modal(monkeypatch)
    monkeypatch.setenv(mr.STATUS_TRANSPORT_LIMIT_ENV, "3")
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg()
    ops.define(cfg)
    cid = ops.spawn(cfg)

    def lost(timeout=None, index=0):
        raise StreamTerminatedError("Connection lost")

    state["calls"][cid].get = lost
    assert [ops.status(cid) for _ in range(3)] == ["RUNNING", "RUNNING", "FAILED"]


def test_a_remote_failure_still_reads_failed_and_is_logged_once(monkeypatch, capsys):
    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg()
    ops.define(cfg)
    cid = ops.spawn(cfg)
    state["calls"][cid].outcome = "failed"
    assert ops.status(cid) == "FAILED" and ops.status(cid) == "FAILED"
    err = capsys.readouterr().err
    assert err.count("call fc-0 ended as FAILED: RuntimeError: island exited with 1") == 1
    assert not mr.is_transport_error(GRPCError("INTERNAL"))
    assert not mr.is_transport_error(RuntimeError("island 0 rank 0 exited with 1"))


def test_island_ops_relaunch_keeps_the_learner_id_and_routing(monkeypatch):
    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg(learner_id=3)
    ops.define(cfg)
    island_ops = mr.ModalIslandOps(ops)
    name = mr.modal_island_name("run", 3)
    assert name == "run-l3-modal" and mr.is_modal_island(name)
    first = island_ops.relaunch(cfg, name)
    state["calls"][first].outcome = "failed"
    assert str(island_ops.job_status(name, first)) == "FAILED"
    assert island_ops.job_status(name, first).is_terminal()
    second = island_ops.relaunch(cfg, name)
    assert second != first
    payloads = [mr.ModalIslandConfig.from_json(p).learner_id for _, _, p in state["spawned"]]
    assert payloads == [3, 3]  # same learner id both times
    assert island_ops.cluster_up(name)
    island_ops.down(name)
    assert state["calls"][second].cancelled is True

    class SkyOps:
        def job_status(self, n, j):
            return "sky-status"

        def cluster_up(self, n):
            return "sky-up"

        def relaunch(self, t, n):
            return "sky-job"

        def down(self, n):
            return "sky-down"

        def now(self):
            return 1.0

        def sleep(self, s):
            return None

    routing = mr.RoutingOps(SkyOps(), island_ops)
    assert routing.job_status("run-l0-us-east-1", 7) == "sky-status"
    assert str(routing.job_status(name, second)) == "RUNNING"
    assert routing.cluster_up("run-l0-us-east-1") == "sky-up" and routing.now() == 1.0


class _ImmediateThread:
    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)


def test_preempted_island_is_relaunched_with_the_same_learner_id_then_abandoned(monkeypatch, capsys):
    # The launcher's supervisor treats a Modal island like any other: a
    # call that ends in failure (preempted, Modal's own retries exhausted)
    # is re-spawned with the SAME learner id; when Modal keeps refusing
    # past the recovery timeout the island is abandoned, its last call
    # cancelled, and the exit reported.
    from yeto.launcher import ABANDONED, RUNNING, FleetController

    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg(learner_id=2)
    ops.define(cfg)
    island_ops = mr.ModalIslandOps(ops)
    name = mr.modal_island_name("run", 2)
    first = island_ops.relaunch(cfg, name)

    class Clock:
        t = 0.0

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

    clock = Clock()
    routing = mr.RoutingOps(clock, island_ops)
    controller = FleetController(
        learners={name: (cfg, first)}, syncer=None, sky_ops=routing, poll_interval=1,
        recover_timeout=10, thread_cls=_ImmediateThread,
        syncer_probe=lambda: None, syncer_restart=lambda: None,
    )
    rec = controller.learners[name]
    controller._poll(rec, is_syncer=False)
    assert rec["state"] == RUNNING and rec["job_id"] == first
    state["calls"][first].outcome = "failed"  # preemption, retries exhausted
    controller._poll(rec, is_syncer=False)  # -> recovering, relaunch runs inline
    controller._poll(rec, is_syncer=False)  # -> recovered
    assert rec["state"] == RUNNING and rec["job_id"] != first
    learner_ids = [mr.ModalIslandConfig.from_json(p).learner_id for _, _, p in state["spawned"]]
    assert learner_ids == [2, 2]
    # Modal now refuses every spawn: past the timeout the island is
    # abandoned and its last call cancelled.
    second = rec["job_id"]
    state["calls"][second].outcome = "failed"
    monkeypatch.setattr(ops, "spawn", lambda c: (_ for _ in ()).throw(RuntimeError("no capacity")))
    controller._poll(rec, is_syncer=False)
    clock.t += 11
    controller._poll(rec, is_syncer=False)
    assert rec["state"] == ABANDONED
    assert state["calls"][second].cancelled is True
    assert "ABANDONED" in capsys.readouterr().err


def test_a_relaunch_into_a_stopped_app_abandons_the_island_at_once(monkeypatch, capsys):
    """After a teardown stopped the app, the launcher kept relaunching the
    trainer island for the whole recovery timeout ("App ... not found"). A relaunch
    that fails because the app is stopped (or no longer listed) is not retried."""
    from yeto.launcher import ABANDONED, FleetController

    state = fake_modal(monkeypatch)
    ops = mr.ModalOps("yeto-run")
    cfg = _cfg(learner_id=2)
    ops.define(cfg)
    island_ops = mr.ModalIslandOps(ops)
    name = mr.modal_island_name("run", 2)
    first = island_ops.relaunch(cfg, name)
    clock = types.SimpleNamespace(t=0.0)
    routing = mr.RoutingOps(types.SimpleNamespace(now=lambda: clock.t, sleep=lambda s: None), island_ops)
    controller = FleetController(
        learners={name: (cfg, first)}, syncer=None, sky_ops=routing, poll_interval=1,
        recover_timeout=600, thread_cls=_ImmediateThread,
        syncer_probe=lambda: None, syncer_restart=lambda: None,
    )
    rec = controller.learners[name]
    state["calls"][first].outcome = "failed"
    lookups = []
    monkeypatch.setattr(ops, "spawn", lambda c: (_ for _ in ()).throw(RuntimeError(
        "Lookup failed for Function 'island-2' from the 'yeto-run' app: App 'yeto-run' not found")))
    monkeypatch.setattr(ops, "app_status", lambda: lookups.append(1) or ("stopped", 0))
    controller._poll(rec, is_syncer=False)  # -> recovering, the relaunch is refused
    controller._poll(rec, is_syncer=False)
    assert rec["state"] == ABANDONED and clock.t == 0.0 and lookups == [1]
    assert "NOT relaunching" in capsys.readouterr().err
    # a transient refusal while the app runs is retried, and the app list is not asked
    monkeypatch.setattr(ops, "spawn", lambda c: (_ for _ in ()).throw(RuntimeError("no capacity")))
    assert island_ops.relaunch(cfg, name) is None and lookups == [1]
    monkeypatch.setattr(ops, "spawn", lambda c: (_ for _ in ()).throw(RuntimeError("App not found")))
    monkeypatch.setattr(ops, "app_status", lambda: ("deployed", 3))
    assert island_ops.relaunch(cfg, name) is None


def test_the_island_container_moves_ephemeral_ports_off_the_miles_port_range(tmp_path):
    """gVisor starts with ephemeral ports 16000-65535 (measured with a Modal CPU probe);
    the island narrows them to Linux's default before Ray and Miles start."""
    proc = tmp_path / "ip_local_port_range"
    proc.write_text("16000\t65535\n")
    assert mr.narrow_ephemeral_ports(str(proc)) == "ephemeral ports 16000-65535 -> 32768-60999"
    assert proc.read_text().split() == ["32768", "60999"]
    assert mr.narrow_ephemeral_ports(str(proc)) == "ephemeral ports 32768-60999: kept"
    assert "unreadable" in mr.narrow_ephemeral_ports(str(tmp_path / "missing"))
    proc.write_text("1024 65535")
    proc.chmod(0o444)
    try:
        assert "not narrowed" in mr.narrow_ephemeral_ports(str(proc))
    finally:
        proc.chmod(0o644)


def test_manual_cli_builds_a_config(tmp_path, monkeypatch):
    script = tmp_path / "run.sh"
    script.write_text("torchrun -m yeto.learner\n")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    reqs = tmp_path / "req.txt"
    reqs.write_text("# comment\ntransformers==5.13.0\npeft>=0.14\n")
    ns = mr._parse_args([
        "--learner-id", "2", "--num-learners", "3", "--syncer-addr", "8.8.8.8:5000",
        "--cluster-prefix", "demo", "--gpu", "h100", "--gpus-per-node", "8",
        "--run-script", str(script), "--env", "WANDB_API_KEY=w", "--requirements", str(reqs),
    ])
    cfg = mr.config_from_cli(ns)
    assert cfg.app_name == "yeto-demo" and cfg.gpu == "H100" and cfg.gpus_per_node == 8
    assert cfg.envs["SYNCER_ADDR"] == "8.8.8.8:5000" and cfg.envs["LEARNER_ID"] == "2"
    assert cfg.envs["WANDB_API_KEY"] == "w" and cfg.envs["HF_TOKEN"] == "hf_x"
    assert cfg.pip_requirements == ("transformers==5.13.0", "peft>=0.14")
    assert cfg.run_script.startswith("torchrun")


def test_stop_app_confirms_and_surfaces_failures(monkeypatch):
    """Modal's `app stop` asks for confirmation and aborts without a TTY;
    the first live `yeto down` printed "stopped" while the app stayed
    deployed. Pass --yes and raise when Modal did not stop it."""
    import subprocess

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=fake_run.out, stderr="")

    fake_run.out = ""
    monkeypatch.setattr(mr.subprocess, "run", fake_run)
    ops = mr.ModalOps("yeto-run1")
    ops.stop_app()
    assert calls[-1][-3:] == ["stop", "--yes", "yeto-run1"]
    fake_run.out = "Aborted: no interactive terminal detected."
    with pytest.raises(RuntimeError, match="modal app stop yeto-run1 failed"):
        ops.stop_app()


def test_island_image_skips_agent_worktrees_and_nested_caches():
    """A live Modal deploy aborted because a file under .claude/worktrees
    changed mid-upload; nested __pycache__ dirs were uploaded too."""
    ignore = mr.MODAL_WORKDIR_IGNORE
    assert ".claude" in ignore and ".git" in ignore and ".venv" in ignore
    assert "**/__pycache__" in ignore and "**/*.pyc" in ignore


# --- multi-node addresses and the event tape Volume ------------------------------------


def test_cluster_ips_prefer_ipv4():
    info = types.SimpleNamespace(rank=1, container_ips=["fdaa::1", "fdaa::2"],
                                 container_ipv4_ips=["10.0.0.1", "10.0.0.2"])
    assert mr.cluster_rank_and_ips(info) == (1, ["10.0.0.1", "10.0.0.2"])
    old = types.SimpleNamespace(rank=0, container_ips=["10.0.0.9"])  # SDK without ipv4 list
    assert mr.cluster_rank_and_ips(old) == (0, ["10.0.0.9"])


def test_tape_config_rules():
    _cfg(tape_volume_name="t", tape_subdir="yeto-run/l1").validate()
    with pytest.raises(ValueError, match="go together"):
        _cfg(tape_volume_name="t").validate()
    with pytest.raises(ValueError, match="relative"):
        _cfg(tape_volume_name="t", tape_subdir="../x").validate()
    with pytest.raises(ValueError, match="differ"):
        _cfg(tape_volume_name="t", tape_subdir="a", volume_name="t", volume_mount="/root/ck").validate()
    cfg = _cfg(tape_volume_name="t", tape_subdir="a/l1")
    assert mr.ModalIslandConfig.from_json(cfg.to_json()) == cfg
    assert mr.ModalIslandConfig.from_json(_cfg().to_json()).tape_volume_name is None


def test_tape_sync_copies_changed_files_and_commits(tmp_path):
    src, dst = tmp_path / "out", tmp_path / "vol" / "run" / "rank0"
    src.mkdir()
    commits = []
    sync = mr.TapeSync(str(src), str(dst), lambda: commits.append(1), interval_s=3600,
                       extra={"modal-node.json": '{"rank": 0}\n'})
    (src / "rl-island-0.jsonl").write_text('{"e": 1}\n')
    (src / "big.bin").write_text("x")  # not a tape suffix
    assert sync.sync_once() == 1
    assert (dst / "rl-island-0.jsonl").read_text() == '{"e": 1}\n'
    assert (dst / "modal-node.json").exists() and not (dst / "big.bin").exists()
    assert sync.sync_once() == 0  # unchanged
    with open(src / "rl-island-0.jsonl", "a") as f:
        f.write('{"e": 2}\n')
    sync.start()
    sync.stop()  # final sync on stop
    assert (dst / "rl-island-0.jsonl").read_text().count("\n") == 2
    assert len(commits) == sync.syncs >= 3 and not sync.errors


def test_tape_sync_mirrors_trajectory_evidence_outside_the_tape_dir(tmp_path):
    # On a GPU run the full-parameter evidence stayed in a private
    # directory of a stopped container and could not be read back.
    src, dst = tmp_path / "out", tmp_path / "vol" / "rank0"
    src.mkdir()
    evidence = tmp_path / "rl" / "trajectory-evidence-0-abc"
    evidence.mkdir(parents=True)
    (evidence / "rollout-00000000.json").write_text('{"schema": 4}')
    (evidence / "scratch.bin").write_text("x")
    pattern = str(tmp_path / "rl" / "trajectory-evidence-*" / "rollout-*.json")
    sync = mr.TapeSync(str(src), str(dst), lambda: None, interval_s=3600,
                       mirror_globs=(pattern,))
    assert sync.sync_once() == 1
    copied = dst / "trajectory-evidence-0-abc.rollout-00000000.json"
    assert copied.read_text() == '{"schema": 4}'
    assert sync.sync_once() == 0
    assert mr.TAPE_MIRROR_GLOBS[0] == "/root/yeto-rl/trajectory-evidence-*/rollout-*.json"


def test_tape_sync_mirrors_harbor_trials_by_their_path_below_the_glob(tmp_path):
    src, dst = tmp_path / "out", tmp_path / "vol" / "rank0"
    trial = src / "harbor-trials" / "fix-git__20261025__AbC"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text('{"reward": 1}')
    (trial / "agent" / "codex.txt").write_text("{}")
    globs = tuple(g.replace(mr.TAPE_SOURCE_DIR, str(src)) for g in mr.TAPE_MIRROR_GLOBS[1:])
    sync = mr.TapeSync(str(src), str(dst), lambda: None, interval_s=3600, mirror_globs=globs)
    assert sync.sync_once() == 2
    assert (dst / "fix-git__20261025__AbC.result.json").read_text() == '{"reward": 1}'
    assert (dst / "fix-git__20261025__AbC.agent.codex.txt").read_text() == "{}"


def test_tape_sync_errors_never_raise(tmp_path):
    def boom():
        raise OSError("volume gone")

    sync = mr.TapeSync(str(tmp_path / "none"), str(tmp_path / "d"), boom, interval_s=3600)
    sync.start()
    sync.stop()
    assert len(sync.errors) == 2


def test_island_main_mirrors_tape_into_the_volume(monkeypatch, tmp_path):
    fake_modal(monkeypatch)
    monkeypatch.setattr(mr, "TAPE_SOURCE_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(mr, "TAPE_MOUNT", str(tmp_path / "vol"))
    commits = []
    monkeypatch.setattr(mr, "_volume_commit", lambda name: (lambda: commits.append(name)))
    monkeypatch.setattr(mr, "visible_gpu_names", lambda: ["NVIDIA H100 80GB HBM3"] * 8)
    sys.modules["modal.experimental"].get_cluster_info = lambda: types.SimpleNamespace(
        rank=1, container_ips=["fdaa::1", "fdaa::2"], container_ipv4_ips=["10.1.0.1", "10.1.0.2"])
    seen = {}

    def fake_call(cmd, env=None):
        seen["env"] = env
        (tmp_path / "out" / "rl-island-0.jsonl").write_text('{"kind": "x"}\n')
        return 0

    monkeypatch.setattr(mr.subprocess, "call", fake_call)
    cfg = _cfg(num_nodes=2, gpu_exact=True, tape_volume_name="tapes", tape_subdir="yeto-run/l1")
    assert mr.island_main(cfg.to_json()) == 0
    assert seen["env"]["SKYPILOT_NODE_IPS"] == "10.1.0.1\n10.1.0.2"
    rank_dir = tmp_path / "vol" / "yeto-run" / "l1" / "rank1"
    assert (rank_dir / "rl-island-0.jsonl").read_text() == '{"kind": "x"}\n'
    node = __import__("json").loads((rank_dir / "modal-node.json").read_text())
    assert node["rank"] == 1 and node["container_ips"] == ["fdaa::1", "fdaa::2"]
    assert node["gpu_names"][0].startswith("NVIDIA H100")
    assert commits and set(commits) == {"tapes"}
    # the run script failing still commits the tape (and rank 1 reports it to rank 0)
    commits.clear()
    reported = []
    monkeypatch.setattr(mr, "send_peer_failure", lambda *a: reported.append(a))
    monkeypatch.setattr(mr.subprocess, "call", lambda cmd, env=None: 4)
    with pytest.raises(RuntimeError, match="exited with 4"):
        mr.island_main(cfg.to_json())
    assert commits and [a[:3] for a in reported] == [("10.1.0.1", mr.PEER_FAILURE_PORT_DEFAULT, 1)]


def test_define_mounts_the_tape_volume(monkeypatch):
    state = fake_modal(monkeypatch)
    mr.ModalOps("yeto-run").define(_cfg(num_nodes=2, gpu_exact=True,
                                        tape_volume_name="tapes", tape_subdir="yeto-run/l1"))
    _fn, kwargs = state["functions"]["island-1"]
    assert kwargs["volumes"] == {mr.TAPE_MOUNT: ("volume", "tapes")}
    assert kwargs["gpu"] == "H100!:8" and state["clustered"] == (2, True)


def test_pull_modal_tapes(tmp_path):
    from yeto import launcher

    class Ops:
        def __init__(self):
            self.calls = []

        def pull_tape(self, vol, remote, local):
            self.calls.append((vol, remote))
            p = __import__("pathlib").Path(local) / "l0" / "rank0"
            p.mkdir(parents=True)
            (p / "rl-island-0.jsonl").write_text("{}\n")

    ops = Ops()
    cfgs = {"run-l0-modal": _cfg(tape_volume_name="tapes", tape_subdir="yeto-run/l0"),
            "run-l1-modal": _cfg(learner_id=2)}
    assert launcher.pull_modal_tapes(ops, cfgs, tmp_path) == {"run-l0-modal": "ok"}
    assert ops.calls == [("tapes", "yeto-run/l0")]
    assert (tmp_path / "modal-tape" / "run-l0-modal" / "l0" / "rank0" / "rl-island-0.jsonl").exists()

    class Bad:
        def pull_tape(self, *a):
            raise RuntimeError("no such volume")

    assert launcher.pull_modal_tapes(Bad(), cfgs, tmp_path)["run-l0-modal"].startswith("error")
    assert launcher.modal_tape_subdir("run", 0) == "yeto-run/l0"


def test_modal_multinode_prelude_keeps_ib_on():
    from yeto import launcher

    assert "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}" in launcher.multinode_env_prelude("modal", 2)
    assert "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}" in launcher.multinode_env_prelude("nebius", 2)


# --- container id change guard (exit 7) ------------------------------------------------


def test_island_main_prints_its_container_id(monkeypatch, capsys):
    monkeypatch.setattr(mr.subprocess, "call", lambda cmd, env=None: 0)
    monkeypatch.setenv("MODAL_TASK_ID", "ta-01ABC")
    mr.island_main(_cfg().to_json())
    assert "[modal-island 1] rank 0 container ta-01ABC" in capsys.readouterr().out


def test_container_guard_trips_only_on_a_different_id():
    seen = []
    g = mr.ContainerIdGuard(on_change=seen.append)
    g.feed("[modal-island 0] rank 0 container ta-A\nother line")
    g.feed("[modal-island 0] rank 0 container ta-A")  # stream replay: same id
    g.feed("[modal-island 0] rank 1 container ta-B")  # other rank: own baseline
    assert not g.tripped and seen == []
    g.feed("[modal-island 0] rank 0 container ta-C")
    assert g.tripped and len(seen) == 1 and "ta-A -> ta-C" in seen[0]


def test_container_guard_trips_on_a_rerun_in_the_same_container():
    seen = []
    g = mr.ContainerIdGuard(on_change=seen.append)
    g.feed("[modal-island 0] rank 0 container ta-A attempt a1")
    g.feed("[modal-island 0] rank 0 container ta-A attempt a1")  # stream replay
    assert not g.tripped
    g.feed("[modal-island 0] rank 0 container ta-A attempt b2")
    g.feed("[modal-island 0] rank 0 container ta-A attempt b2")  # the call stream and the container log
    assert len(seen) == 1 and "same container ta-A: attempt a1 -> b2" in seen[0]


def test_tail_modal_feeds_the_guard():
    import yeto.launcher as launcher

    class Ops:
        def stream_logs(self, call_id):
            yield "[modal-island 0] rank 0 container ta-A"
            yield "[modal-island 0] rank 0 container ta-B"

    g = mr.ContainerIdGuard()
    launcher._tail_modal(Ops(), "fc-1", "x", None, g)
    assert g.tripped


def _event(name: str) -> str:
    return 'YETO_RL_EVENT {"event":"%s","island_id":0,"time_unix":1.0}' % name


class _RerunOps:
    """The first attempt fails, Modal re-runs the call in the same container; the call
    stream ends without the re-run's lines, which only the container's own log has."""

    def __init__(self, first_attempt, status="RUNNING"):
        self.first_attempt, self._status, self.followed = first_attempt, status, []

    def stream_logs(self, call_id):
        yield from self.first_attempt

    def status(self, call_id):
        return self._status

    def stream_container_logs(self, cid):
        self.followed.append(cid)
        yield from ("[modal-island 0] rank 0 container ta-A\n", _event("rl_publication") + "\n",
                    _event("rl_learner_finalized") + "\n")


def test_tail_modal_follows_a_rerun_in_the_same_container(tmp_path, capsys):
    import yeto.launcher as launcher
    from yeto.launch.tapes import EventCollector

    # an island of an older code pack prints no "attempt failed" line: the stream just ends
    ops = _RerunOps(["[modal-island 0] rank 0 container ta-A", _event("rl_local_round"),
                     "RuntimeError: island 0 rank 0 exited with 1"])
    tape, guard = EventCollector(tmp_path / "t.jsonl"), mr.ContainerIdGuard()
    launcher._tail_modal(ops, "fc-1", "isl", tape, guard)
    assert ops.followed == ["ta-A"] and tape.finalized and tape.count == 3 and not guard.tripped
    out = capsys.readouterr().out
    assert "ended while the call runs" in out and "[isl] " + _event("rl_publication") in out


def test_tail_modal_follows_the_container_on_a_failed_attempt_line(tmp_path):
    import threading

    import yeto.launcher as launcher
    from yeto.launch.tapes import EventCollector

    done = threading.Event()

    class Ops(_RerunOps):
        def stream_logs(self, call_id):  # stays open without the re-run's lines
            yield "[modal-island 0] rank 0 container ta-A attempt a1"
            yield "[modal-island 0] rank 0 attempt failed: RuntimeError: island 0 rank 0 exited with 1"
            done.wait(timeout=10)
            self._status = "SUCCEEDED"

        def stream_container_logs(self, cid):
            self.followed.append(cid)
            yield "[modal-island 0] rank 0 container ta-A attempt b2\n"
            yield _event("rl_learner_finalized") + "\n"
            done.set()

    ops, tape, guard = Ops([]), EventCollector(tmp_path / "t.jsonl"), mr.ContainerIdGuard()
    launcher._tail_modal(ops, "fc-1", "isl", tape, guard)
    assert done.is_set() and ops.followed == ["ta-A"] and tape.finalized
    assert guard.tripped and "same container ta-A" in guard.changes[0]  # the launcher judges the re-run


def test_tail_modal_ends_with_a_finished_call():
    import yeto.launcher as launcher

    ops = _RerunOps(["[modal-island 0] rank 0 container ta-A"], status="SUCCEEDED")
    launcher._tail_modal(ops, "fc-1", "isl", None, None)
    assert ops.followed == []


def test_island_main_prints_a_failed_attempt(monkeypatch, capsys):
    monkeypatch.setattr(mr.subprocess, "call", lambda cmd, env=None: 1)
    with pytest.raises(RuntimeError, match="exited with 1"):
        mr.island_main(_cfg().to_json())
    out = capsys.readouterr().out
    assert "[modal-island 1] rank 0 attempt failed: RuntimeError" in out
    assert mr.ATTEMPT_TOKEN_RE.search(out)  # the container line carries the attempt token


def test_container_change_exit_code_is_registered_and_unique():
    import yeto.launcher as launcher

    codes = [launcher.ISLAND_FAILED_EXIT, launcher.TEARDOWN_UNVERIFIED_EXIT,
             launcher.RUN_STALLED_EXIT, launcher.NO_SYNC_INCOMPLETE_EXIT]
    assert launcher.CONTAINER_CHANGED_EXIT == 7 and 7 not in codes


def test_resolve_syncer_for_modal_sharded_head_list():
    from yeto.modal_runner import resolve_syncer_for_modal

    assert resolve_syncer_for_modal("3.231.26.103:29400,3.231.26.103:29401", None) == \
        "3.231.26.103:29400,3.231.26.103:29401"
    import pytest
    with pytest.raises(ValueError):
        resolve_syncer_for_modal("3.231.26.103:29400,10.0.0.1:29401", None)


def test_define_sizes_the_container_disk_in_mib(monkeypatch):
    state = fake_modal(monkeypatch)
    mr.ModalOps("yeto-run").define(_cfg(ephemeral_disk_gib=634))
    _fn, kwargs = state["functions"]["island-1"]
    assert kwargs["ephemeral_disk"] == 634 * 1024


# --- Modal: B300, clustered API -----------------------------------------------


def test_b300_is_a_whole_node_modal_gpu():
    assert mr.MODAL_GPUS["B300"] == "B300" and mr.MODAL_FULL_NODE["B300"] == 8
    assert set(mr.MODAL_GPU_NAME_PATTERNS) == set(mr.MODAL_GPUS)
    mr.validate_modal_shape("B300", 8, 6)
    with pytest.raises(ValueError, match="whole nodes"):
        mr.validate_modal_shape("B300", 4, 2)
    mr.check_gpu_names("B300", ["NVIDIA B300"] * 8, 8)
    with pytest.raises(RuntimeError, match="B300"):
        mr.check_gpu_names("B300", ["NVIDIA B200"] * 8, 8)
    assert _cfg(gpu="B300", num_nodes=6).gpu_request == "B300:8"


def test_clustered_prefers_the_ga_api_and_falls_back_to_experimental(monkeypatch):
    state = fake_modal(monkeypatch)
    modal = sys.modules["modal"]
    # pre-GA client: only modal.experimental.clustered exists
    assert mr.clustered_decorator(modal) is modal.experimental.clustered
    assert mr.cluster_info(modal).rank == 0
    # GA client: modal.clustered and modal.get_cluster_info win
    ga = []
    modal.clustered = lambda size, rdma=False, **kw: (lambda fn: (ga.append((size, rdma)) or fn))
    modal.get_cluster_info = lambda: types.SimpleNamespace(rank=3, container_ips=["fdaa::3"])
    mr.ModalOps("yeto-run").define(_cfg(gpu="B300", num_nodes=6))
    assert ga == [(6, True)] and "clustered" not in state
    assert mr.cluster_info(modal).rank == 3
    # neither: a clear error, not an AttributeError
    del modal.clustered
    experimental = types.ModuleType("modal.experimental")
    monkeypatch.setitem(sys.modules, "modal.experimental", experimental)
    modal.experimental = experimental
    with pytest.raises(RuntimeError, match="modal.clustered"):
        mr.clustered_decorator(modal)


def test_define_falls_back_to_the_experimental_clustered_api(monkeypatch):
    state = fake_modal(monkeypatch)
    mr.ModalOps("yeto-run").define(_cfg(gpu="B300", num_nodes=2))
    assert state["clustered"] == (2, True)
    assert state["functions"]["island-1"][1]["gpu"] == "B300:8"
