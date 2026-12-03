"""Only a deterministic spec error exits 2 with the spec-rejected line (a pool fails at the
first such sampler). A start that failed on an outage (the spec file not on the node, the
AgentENV gateway or the docker daemon not answering, the readiness manifest's store
failing a read) exits ``START_ERROR_EXIT_CODE`` with its own line: an infra failure.
Fakes only."""

from __future__ import annotations

import json

import pytest

from tests.test_fleet_agentic_sandbox import GATEWAY_HK, _gateway_manifest, gateway_envs  # noqa: F401
from yeto.launch.pool import island_pool as ip
from yeto.launch.pool import status as pool_status
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import store_dispense as sd
from yeto.rl.engine.task_dispense import SAMPLER_INCARNATION_ENV
from yeto.sandbox import gate as gate_mod
from yeto.sandbox.envs import EnvsError


def test_a_spec_file_missing_on_the_node_is_a_start_error_and_bad_json_a_spec_error(tmp_path, capsys):
    assert entry.main(["--spec", str(tmp_path / "not-there.json")]) == entry.START_ERROR_EXIT_CODE
    err = capsys.readouterr().err
    assert err.startswith(entry.START_ERROR_MARKER) and not ip.is_spec_rejected(err)
    assert entry.START_ERROR_EXIT_CODE not in pool_status.CONFIG_EXIT_CODES | pool_status.NOT_RUN_EXIT_CODES
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert entry.main(["--spec", str(bad)]) == 2
    assert ip.is_spec_rejected(capsys.readouterr().err)


def test_an_unanswering_gateway_or_an_unreadable_manifest_is_an_outage(tmp_path, monkeypatch, gateway_envs):  # noqa: F811
    monkeypatch.setattr(gate_mod, "GATEWAY_PROBE_PAUSE_S", 0.0)
    objects = sd.DirObjects(tmp_path)
    _gateway_manifest(objects)
    spec = {"sampling": {"n": 2}, "agentic": {"envs": gateway_envs}}
    gate = gate_mod.gate_from_spec(spec, objects, environ={"YETO_SANDBOX_HOST": GATEWAY_HK,
                                                           "AGENTENV_API_URL": "http://127.0.0.1:9"})

    def down():
        raise ConnectionRefusedError("[Errno 111] Connection refused")

    gate.gateway_probe = down
    with pytest.raises(gate_mod.GateUnreachable, match="does not answer"):
        gate.check_docker()

    class Flaky(sd.DirObjects):
        def read(self, key):
            raise TimeoutError("read timed out")

    with pytest.raises(gate_mod.GateUnreachable, match="is unreadable"):
        gate_mod.gate_from_spec(spec, Flaky(tmp_path), environ={"YETO_SANDBOX_HOST": GATEWAY_HK})
    assert issubclass(gate_mod.GateUnreachable, EnvsError)  # callers that catch EnvsError still do


@pytest.mark.parametrize(("raised", "becomes"), [
    (gate_mod.GateUnreachable("the control plane does not answer"), entry.SamplerStartError),
    (gate_mod.DockerError("docker is unreachable"), entry.SamplerStartError),
    (EnvsError("agentic.envs: a cap below the group size"), entry.SamplerSpecError),
])
def test_the_sampler_start_tells_an_outage_from_a_spec_error(tmp_path, monkeypatch, raised, becomes):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"text": "q", "label": "a"}) + "\n")
    spec = {"sampler_id": "nc-0", "store": str(tmp_path / "store"),
            "prompts": {"path": str(path), "input_key": "text", "label_key": "label", "groups_per_round": 1,
                        "dispense": {"backend": "store", "namespace": "task-dispense"}},
            "agentic": {"envs": {"run": "r1", "hosts": []}}}

    def gate_from_spec(*a, **k):
        raise raised

    monkeypatch.setattr(gate_mod, "gate_from_spec", gate_from_spec)
    with pytest.raises(becomes):
        entry.store_dispensed_prompts(spec, environ={SAMPLER_INCARNATION_ENV: "inc-1"})
