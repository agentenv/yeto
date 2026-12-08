"""A lost trial's evidence leaves the container with its group (12.11).

12-07 gap: three trials were lost to ``NetworkConnectionError`` and nothing said
whether the model gateway refused the policy's call or a network command the agent
itself ran -- the exception summary and the trial logs stayed in the Modal container,
whose ``/tmp`` goes with it.  The agentic round now puts a bounded, redacted
diagnostic per lost trial on its ``rl_agentic_group`` event, which the tape uploader
copies into the run store; the group's structure, rewards and counters are untouched.

Covered here: the summary reaches the group event (with the model-call count that
tells the two failures apart), over-long content is cut and says so, keys in the
message and in the logs are masked, the per-group and per-island caps hold, and a
collection that fails only logs -- the group is still written.
"""

from __future__ import annotations

import json

from tests.test_agentic_round_streaming import Harness, Prompts
from tests.test_e2e_sampler_health import _settle
from yeto.rl.agentic import Outcome, TrialVerdict
from yeto.rl.agentic import diagnostics as dg
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine.agentic_round import GROUP_EVENT

# Secrets a trial log can really hold: the sampler's own environment (the AgentENV key,
# the R2 credentials), and what the agent's own commands print. Stand-ins, and the PEM
# header is assembled so that no line of this file looks like a key to the hygiene check.
GATEWAY_KEY = "fake-agentenv-key-0123456789abcdef"
R2_SECRET = "fake-r2-secret-abcdefghijklmnopqrstuvwxyz"
MODEL_KEY = "fake-model-token-0123456789abcdef"
PEM_BEGIN = "-----BEGIN RSA " + "PRIVATE KEY-----"
SECRETS = (GATEWAY_KEY, R2_SECRET, MODEL_KEY, "t0ken-in-path", "s3cr3tsig", "pw@", "MIIEowIBAAKCAQEA")

AGENT_LOG = f"""\
step 1: ok
step 2: curl -sS https://gw.example.dev/sandboxes/abc/t0ken-in-path?sig=s3cr3tsig
step 3: export AGENTENV_API_KEY={GATEWAY_KEY}
step 4: aws --endpoint https://user:pw@r2.example.dev s3 cp x s3://b/k
step 5: curl -H "Authorization: Bearer {MODEL_KEY}" http://gw.example.dev/v1/responses
{PEM_BEGIN}
MIIEowIBAAKCAQEA
-----END RSA {"PRIVATE KEY-----"}
NetworkConnectionError: dial tcp: lookup gw.example.dev: no such host
"""


def _env(monkeypatch) -> None:
    """The sampler's own credentials, as a container has them."""
    monkeypatch.setenv("AGENTENV_API_KEY", GATEWAY_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", R2_SECRET)


def _trial_dir(tmp_path, *, log: str = AGENT_LOG, name: str = "agent-logs/agent.log"):
    directory = tmp_path / "harbor-trials" / "t0"
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(log)
    return directory


def _finished(*, exc_type="NetworkConnectionError", message="boom", trial_dir=None, calls=2,
              error_detail="", reason=None):
    """A finished trial ABORTED after ``calls`` model calls (the shape ``_settle`` reads)."""
    from types import SimpleNamespace

    verdict = None if exc_type is None else TrialVerdict(
        rewards=None, exception_type=exc_type, exception_message=message,
        trial_dir=None if trial_dir is None else str(trial_dir))
    trajectory = SimpleNamespace(outcome=Outcome.ABORTED, reason=reason or exc_type or "aborted",
                                 verdict=verdict, error_detail=error_detail, reward=0.0,
                                 task=SimpleNamespace(trajectory_id="s-p0-t0"))
    return SimpleNamespace(trajectory=trajectory, turns=tuple(object() for _ in range(calls)), segments=None)


class _FailingWithDir(Harness):
    """Every trial of a prompt ABORTED with ``errors[prompt]`` = (type, message, trial_dir)."""

    def __init__(self, errors):
        super().__init__({p: 0.0 for p in errors})
        self.errors = errors

    async def run(self, task, endpoint):
        prompt = next(p for p in self.errors if f"-{p}-" in task.trajectory_id)
        self.started.append(task.trajectory_id)
        exc_type, message, trial_dir = self.errors[prompt]
        return TrialVerdict(rewards=None, exception_type=exc_type, exception_message=message,
                            trial_dir=None if trial_dir is None else str(trial_dir))


class _OneBad(Harness):
    """Trial 0 of the prompt is ABORTED, the rest score 1.0: the group is still written."""

    def __init__(self, prompt: str, trial_dir) -> None:
        super().__init__({prompt: 0.0})
        self.prompt, self.trial_dir, self.runs = prompt, trial_dir, 0

    async def run(self, task, endpoint):
        self.started.append(task.trajectory_id)
        self.runs += 1
        if self.runs == 1:
            return TrialVerdict(rewards=None, exception_type="NetworkConnectionError",
                                exception_message="agentenv exec failed: ConnectError: refused",
                                trial_dir=str(self.trial_dir))
        return TrialVerdict(rewards={"reward": 1.0})


# ---------------------------------------------------------------- the group event


def test_a_lost_trials_exception_and_log_tail_reach_the_group_event(tmp_path, monkeypatch):
    _env(monkeypatch)
    directory = _trial_dir(tmp_path)
    harness = _FailingWithDir({"dark": ("NetworkConnectionError",
                                        "agentenv exec failed: NetworkConnectionError: lookup failed",
                                        directory)})
    events = _settle(tmp_path, harness, Prompts({0: ["dark"]}))
    group = next(f for name, f in events if name == GROUP_EVENT)
    assert group["lost"] == {"NetworkConnectionError": 2} and group["written"] is False
    details = group["lost_details"]
    assert [d["trial"] for d in details] == [0, 1]
    one = details[0]
    assert one["reason"] == one["error_type"] == "NetworkConnectionError"
    assert "agentenv exec failed" in one["message"] and one["trial_dir"] == str(directory)
    assert one["log_files"] == ["agent-logs/agent.log"]
    # the discriminator the 12-07 trials lacked: the policy did reach the gateway here
    assert one["model_calls"] == 2 and one["trajectory_id"].endswith("-dark-0")
    assert "NetworkConnectionError: dial tcp" in one["log_tail"]
    assert "lost_details_omitted" not in group


def test_a_group_that_lost_nothing_carries_no_diagnostic_field(tmp_path):
    events = _settle(tmp_path, Harness({"fine": 0.0}), Prompts({0: ["fine"]}))
    group = next(f for name, f in events if name == GROUP_EVENT)
    assert group["written"] is True and group["lost"] == {}
    assert "lost_details" not in group and "lost_details_omitted" not in group


def test_at_most_a_few_lost_trials_of_a_group_carry_a_detail(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "LOST_DETAILS_PER_GROUP", 1)
    harness = _FailingWithDir({"dark": ("AgentenvError", "HTTP 500: boom", _trial_dir(tmp_path))})
    events = _settle(tmp_path, harness, Prompts({0: ["dark"]}))
    group = next(f for name, f in events if name == GROUP_EVENT)
    assert len(group["lost_details"]) == 1 and group["lost_details_omitted"] == 1
    assert group["lost"] == {"AgentenvError": 2}  # the counters are the counters


def test_a_written_group_still_reports_the_trial_it_lost(tmp_path, monkeypatch):
    _env(monkeypatch)
    harness = _OneBad("mixed", _trial_dir(tmp_path))
    events = _settle(tmp_path, harness, Prompts({0: ["mixed"]}))
    group = next(f for name, f in events if name == GROUP_EVENT)
    assert group["written"] is True and group["kept"] == 1 and group["trials"] == 2
    (detail,) = group["lost_details"]
    assert detail["error_type"] == "NetworkConnectionError" and "refused" in detail["message"]


def test_a_collection_that_fails_only_logs_and_the_group_is_still_written(tmp_path, monkeypatch, caplog):
    def boom(*_a, **_k):
        raise RuntimeError("stat exploded")

    monkeypatch.setattr(dg, "_detail", boom)
    harness = _OneBad("mixed", _trial_dir(tmp_path))
    with caplog.at_level("WARNING"):
        events = _settle(tmp_path, harness, Prompts({0: ["mixed"]}))
    group = next(f for name, f in events if name == GROUP_EVENT)
    assert group["written"] is True and group["kept"] == 1 and group["lost_trials"] == 1
    assert "lost_details" not in group  # no diagnostic, and no group lost over it
    assert any("no diagnostic" in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------- redaction


def test_keys_in_the_message_and_in_the_trial_log_are_masked(tmp_path, monkeypatch):
    _env(monkeypatch)
    message = (f"agentenv create failed: api_key={GATEWAY_KEY} "
               f"https://user:pw@gw.example.dev/sandboxes/abc/t0ken-in-path?sig=s3cr3tsig "
               f"Authorization: Bearer {MODEL_KEY}")
    detail = dg.lost_trial_detail(_finished(message=message, trial_dir=_trial_dir(tmp_path)),
                                  reason="NetworkConnectionError", trial=0)
    blob = json.dumps(detail)
    for secret in SECRETS:
        assert secret not in blob, secret
    assert "<redacted>" in detail["message"] and "<redacted>" in detail["log_tail"]
    # what is left is still diagnosable: the host, the error, the agent's own steps
    assert "https://gw.example.dev" in detail["message"]
    assert "step 1: ok" in detail["log_tail"] and "no such host" in detail["log_tail"]


def test_a_harness_exception_without_a_verdict_still_gives_its_message(tmp_path):
    detail = dg.lost_trial_detail(_finished(exc_type=None, error_detail="Server disconnected\nwithout a reply",
                                            calls=0, reason="RuntimeError"),
                                  reason="RuntimeError", trial=3)
    assert detail["reason"] == "RuntimeError" and "error_type" not in detail
    assert detail["message"] == "Server disconnected without a reply"
    assert detail["model_calls"] == 0 and "trial_dir" not in detail


# ---------------------------------------------------------------- the size bounds


def test_an_agent_that_writes_megabytes_is_cut_and_the_detail_says_so(tmp_path):
    directory = _trial_dir(tmp_path, log="x" * (4 << 20) + "\nthe last line\n")
    (directory / "later.log").write_text("y" * (1 << 20))
    detail = dg.lost_trial_detail(_finished(message="m" * (1 << 20), trial_dir=directory),
                                  reason="AgentenvError", trial=0)
    assert detail["message_truncated"] is True and len(detail["message"]) == dg.MESSAGE_MAX
    assert detail["log_truncated"] is True and len(detail["log_tail"]) <= dg.LOG_TAIL_MAX
    # the newest file first, and the whole detail stays a few KB on the tape
    assert detail["log_files"][0] == "later.log"
    assert len(json.dumps(detail).encode()) < 8000


def test_the_newest_log_keeps_its_end_which_is_where_the_failure_is(tmp_path):
    directory = _trial_dir(tmp_path, log="early\n" + "z" * dg.LOG_TAIL_MAX + "\nNetworkConnectionError: boom\n")
    detail = dg.lost_trial_detail(_finished(trial_dir=directory), reason="NetworkConnectionError", trial=0)
    assert detail["log_tail"].rstrip().endswith("NetworkConnectionError: boom")
    assert detail["log_tail"].startswith("== agent-logs/agent.log ==\n...") and "early" not in detail["log_tail"]


def test_only_text_files_are_read_and_a_missing_directory_is_no_error(tmp_path):
    directory = _trial_dir(tmp_path)
    (directory / "core.bin").write_bytes(b"\x00\x01" * 4096)
    (directory / "empty.log").write_text("")
    tail, truncated, files = dg.log_tail(directory)
    assert files == ["agent-logs/agent.log"] and not truncated and "step 1: ok" in tail
    assert dg.log_tail(tmp_path / "gone") == ("", False, [])


def test_once_the_island_budget_is_spent_only_the_short_reason_is_kept(tmp_path):
    directory = _trial_dir(tmp_path)
    budget = dg.DetailBudget(limit=1)
    first = dg.lost_trial_detail(_finished(trial_dir=directory), reason="AgentenvError", trial=0, budget=budget)
    assert "log_tail" in first and "budget_spent" not in first and budget.spent > 1
    later = dg.lost_trial_detail(_finished(message="b" * 5000, trial_dir=directory),
                                 reason="AgentenvError", trial=1, budget=budget)
    assert later["budget_spent"] is True and "log_tail" not in later
    assert len(later["message"]) == dg.SPENT_MESSAGE_MAX and later["trial_dir"] == str(directory)
    assert dg.DetailBudget().exhausted is False
