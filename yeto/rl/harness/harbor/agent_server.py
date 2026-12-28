"""Run Harbor trials on an external agent server through the sampler's records proxy."""

from __future__ import annotations

import asyncio
import math
import socket
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from yeto.rl.agentic import AgentTask, HarnessConfigError, TrialVerdict
from yeto.rl.agentic.outcome import AGENT_EXIT_EXCEPTIONS, POLICY_LIMIT_EXCEPTIONS

_POLICY_LIMITS = {
    "AgentTimeLimitExceeded": "AgentTimeoutError",
    "SequenceLengthLimitExceeded": "ContextLengthExceededError",
}


def resolve_agent_server_url(value: Any, environ: Mapping[str, str] | None = None) -> str:
    """Resolve the environment reference on the sampler only, after static validation."""
    if value == "from_env":
        if environ is None:
            return value
        value = environ.get("HARBOR_AGENT_SERVER_URL")
        if not value:
            raise HarnessConfigError("agentic.agent_server_url=from_env requires HARBOR_AGENT_SERVER_URL")
    if isinstance(value, str) and not any(c.isspace() for c in value):
        try:
            url = urlsplit(value)
            if (url.scheme in ("http", "https") and url.hostname and url.port != 0
                    and url.username is None and not url.query and not url.fragment):
                return value.rstrip("/")
        except ValueError:
            pass
    raise HarnessConfigError("agentic.agent_server_url must be an HTTP(S) base URL or from_env")


def _finite_number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        score = float(value)
    except OverflowError:
        return None
    return score if math.isfinite(score) else None


def verdict_from_response(data: Any) -> TrialVerdict:
    """Translate the server protocol. Only the verifier can supply a score."""
    if not isinstance(data, dict):
        return TrialVerdict(None, "AgentServerInfraError", "Expected a JSON object from the agent server")
    status = data.get("exit_status")
    status = status if isinstance(status, str) else ""
    metrics = data.get("agent_metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    report = data.get("eval_report")
    reward_valid = data.get("reward_valid")
    invalid = data.get("_invalid_reward_reason")
    if isinstance(report, dict):
        invalid = invalid or report.get("_invalid_reward_reason")
    elif report is not None:
        invalid = "Malformed verifier report"
    if reward_valid is False:
        invalid = invalid or "Server marked reward invalid"
    if not invalid:
        if isinstance(report, dict) and report:
            if "reward" in report or len(report) == 1:
                key = "reward" if "reward" in report else next(iter(report))
                score = _finite_number(report[key])
                if score is None:
                    return TrialVerdict(dict(report), agent_metrics=metrics)
                if score > -1.5:
                    return TrialVerdict({**report, key: max(0.0, score)}, agent_metrics=metrics)
                invalid = f"Verifier infra sentinel reward {score}"
            else:
                scores = [_finite_number(v) for v in report.values()]
                if all(s is not None and s > -1.5 for s in scores):
                    top = _finite_number(data.get("reward"))
                    agg = (min(1.0, max(0.0, top)) if top is not None and top > -1.5
                           else (1.0 if all(s >= 1.0 for s in scores if s is not None) else 0.0))
                    return TrialVerdict({**report, "reward": agg}, agent_metrics=metrics)
                invalid = "Invalid multi-check verifier report"
        elif status == "SequenceLengthLimitExceeded":
            return TrialVerdict(None, _POLICY_LIMITS[status], status, agent_metrics=metrics)
        else:
            score = _finite_number(data.get("reward"))
            if reward_valid is True and score is not None:
                if score > -1.5:
                    return TrialVerdict({"reward": max(0.0, score)}, agent_metrics=metrics)
                invalid = f"Verifier infra sentinel reward {score}"
            elif status in _POLICY_LIMITS:
                return TrialVerdict(None, _POLICY_LIMITS[status], status, agent_metrics=metrics)
    # A raw status must never impersonate a local policy exception.
    failure = status or "AgentServerInfraError"
    if failure in POLICY_LIMIT_EXCEPTIONS or failure in AGENT_EXIT_EXCEPTIONS:
        failure = "AgentServerInfraError"
    message = invalid or data.get("exception_message") or data.get("error") or status or "Missing verifier result"
    return TrialVerdict(None, failure, str(message), agent_metrics=metrics)


class HarborAgentServerHarness:
    """One HTTP request per sandbox trial. The sampler still enforces its wall-clock cap."""

    def __init__(self, agent_server_url: str, *, timeout_s: float = 600.0,
                 sampling_params: Mapping[str, Any] | None = None):
        self.agent_server_url = agent_server_url.rstrip("/")
        self.timeout_s = timeout_s
        self.sampling_params = dict(sampling_params or {})

    async def run(self, task: AgentTask, endpoint: str) -> TrialVerdict:
        import httpx

        payload = {
            **task.extra_metadata,
            "instance_id": task.task_id,
            "task_id": task.task_id,
            "agent_name": task.agent,
            "base_url": endpoint,
            "model": f"openai/{task.model_name}",
            "agent_timeout_sec": task.budget.agent_timeout_s,
            "verifier_timeout_sec": task.budget.verifier_timeout_s,
        }
        if self.sampling_params:
            payload["sampling_params"] = dict(self.sampling_params)
        if task.budget.max_seq_len is not None:
            payload["max_seq_len"] = task.budget.max_seq_len
        if task.agent_template is not None:
            payload["agent_template"] = task.agent_template

        # Linux's default keepalive idle interval can exceed an entire sandbox trial.
        options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
        if hasattr(socket, "TCP_KEEPIDLE"):
            options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60))
        timeout = max(task.budget.wall_clock_s + 120.0, self.timeout_s)
        try:
            async with asyncio.timeout(timeout):
                transport = httpx.AsyncHTTPTransport(socket_options=options)
                async with httpx.AsyncClient(transport=transport, timeout=timeout) as client:
                    response = await client.post(f"{self.agent_server_url}/run", json=payload)
                    response.raise_for_status()
                    data = response.json()
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            return TrialVerdict(None, "AgentServerInfraError", f"{type(exc).__name__}: {exc}")
        return verdict_from_response(data)
