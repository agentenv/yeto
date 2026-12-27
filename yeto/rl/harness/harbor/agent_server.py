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


def verdict_from_response(data: Any) -> TrialVerdict:
    """Translate the server protocol. Only the verifier can supply a score."""
    if not isinstance(data, dict):
        return TrialVerdict(None, "AgentServerInfraError", "Expected a JSON object from the agent server")
    status = data.get("exit_status")
    status = status if isinstance(status, str) else ""
    metrics = data.get("agent_metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    report = data.get("eval_report")
    invalid = data.get("_invalid_reward_reason")
    if isinstance(report, dict):
        invalid = invalid or report.get("_invalid_reward_reason")
    elif report is not None:
        invalid = "Malformed verifier report"
    if not invalid:
        if report:
            return TrialVerdict(dict(report), agent_metrics=metrics)
        reward = data.get("reward")
        if data.get("reward_valid") is True and type(reward) in (float, int):
            try:
                score = float(reward)
            except OverflowError:
                score = math.inf
            if math.isfinite(score):
                return TrialVerdict({"reward": score}, agent_metrics=metrics)
        if status in _POLICY_LIMITS:
            return TrialVerdict(None, _POLICY_LIMITS[status], status, agent_metrics=metrics)
    # A raw status must never impersonate a local policy exception.
    failure = status or "AgentServerInfraError"
    if failure in POLICY_LIMIT_EXCEPTIONS or failure in AGENT_EXIT_EXCEPTIONS:
        failure = "AgentServerInfraError"
    message = invalid or data.get("exception_message") or data.get("error") or status or "Missing verifier result"
    return TrialVerdict(None, failure, str(message), agent_metrics=metrics)


class HarborAgentServerHarness:
    """One HTTP request per sandbox trial. The sampler still enforces its wall-clock cap."""

    def __init__(self, agent_server_url: str, *, timeout_s: float = 600.0):
        self.agent_server_url = agent_server_url.rstrip("/")
        self.timeout_s = timeout_s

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
