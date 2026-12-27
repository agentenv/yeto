"""Harbor as the yeto agent harness: AgentTask -> TrialConfig -> Trial.run() -> TrialVerdict.

Harbor does the work (task loading, sandbox provider, agent install and
launch, tool exec, verifier, teardown).  This module only translates at the
two edges and is shared by both backends:

* :class:`HarborHarness` implements ``yeto.rl.agentic.AgentHarness``; the
  ``TrialConfig`` builder is injected (verl: :func:`build_trial_config`;
  Miles: the Miles example's builder for Harbor's built-in providers,
  :func:`build_trial_config` for :data:`CUSTOM_PROVIDERS`), so is the
  ``Trial`` class (CPU tests).
* :func:`verdict_from_result` reads a Harbor ``TrialResult`` into the neutral
  :class:`~yeto.rl.agentic.TrialVerdict`; it uses attribute access only, so
  any object of the same shape works.

Harbor is imported lazily: the yeto core and CPU tests do not need it.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import random
import re
import secrets
import sys
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from yeto.rl.agentic import AgentTask, HarnessConfigError, TrialVerdict
from yeto.rl.agentic.trust import check_agent_env, task_dir

from ...agentic.outcome import POLICY_LIMIT_EXCEPTIONS
from . import breaker_settings
from .capacity import SandboxLimits, process_limits
from .codex_provider import use_yeto_codex
from .pi_config import PI_PROCESS_ENV, use_yeto_pi
from .pi_config import PROVIDER_ID as PI_PROVIDER_ID
from .pins import CODEX_VERSION, PI_VERSION

logger = logging.getLogger(__name__)

TrialConfigBuilder = Callable[[AgentTask, str], Any]

# Providers Harbor does not ship, loaded by ``EnvironmentConfig.import_path``
# (Harbor unchanged).  Key = ``AgentTask.provider``.
CUSTOM_PROVIDERS: Mapping[str, str] = {
    "boat": "yeto.rl.harness.harbor.boat_env:BoatEnvironment",
    # AgentENV (E2B-compatible firecracker microVMs); the microVM is the task env
    "agentenv": "yeto.rl.harness.harbor.agentenv_env:AgentenvEnvironment",
    # Harbor's docker environment on the daemon of DOCKER_HOST (another host)
    "remote-docker": "yeto.rl.harness.harbor.remote_docker_env:RemoteDockerEnvironment",
}

# Per-trial compose interpolation (``${FLAG}`` in the task compose file).
# Harbor's ``DockerEnvironment._compose_env_vars`` reads ``os.environ`` plus the
# task/persistent env, and that persistent env is copied into the main service.
# A sampler runs many trials in one process, so FLAG cannot live in either.
# ``RemoteDockerEnvironment`` copies this mapping into the compose CLI env only.
# Harbor's plain ``docker`` provider ignores the kwarg and needs the same hook.
COMPOSE_INTERPOLATION_ENV = "compose_interpolation_env"

# A deployment's own sandbox implementations: ``{"name": "module:Class"}``
# (a Harbor ``BaseEnvironment`` subclass).  A task names the provider by its
# key or by the ``module:Class`` itself; either must be registered here, so a
# task row can never make the trial process import a module of its choice.
PROVIDERS_ENV = "HARBOR_PROVIDERS"
_IMPORT_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*\Z")


def registered_providers(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """:data:`CUSTOM_PROVIDERS` plus ``HARBOR_PROVIDERS`` (a JSON object name -> ``module:Class``)."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(PROVIDERS_ENV, "") or "").strip()
    try:
        extra = json.loads(raw) if raw else {}
    except ValueError as exc:
        raise HarnessConfigError(f"{PROVIDERS_ENV} must be a JSON object: {exc}") from exc
    if not isinstance(extra, dict):
        raise HarnessConfigError(f"{PROVIDERS_ENV} must be a JSON object name -> module:Class")
    for name, path in extra.items():
        if not isinstance(path, str) or not _IMPORT_PATH.match(path):
            raise HarnessConfigError(f"{PROVIDERS_ENV}[{name!r}] must be module:Class, got {path!r}")
        if name in CUSTOM_PROVIDERS and CUSTOM_PROVIDERS[name] != path:
            raise HarnessConfigError(f"{PROVIDERS_ENV} may not redefine the built-in provider {name!r}")
    return {**CUSTOM_PROVIDERS, **extra}


def provider_import_path(provider: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The ``module:Class`` of a provider Harbor does not ship, None for Harbor's own.

    ``provider`` is a registered name or a registered ``module:Class``; an
    unregistered ``module:Class`` is refused (:data:`PROVIDERS_ENV`)."""
    registry = registered_providers(environ)
    if provider in registry:
        return registry[provider]
    if ":" in provider:
        if provider in registry.values():
            return provider
        raise HarnessConfigError(f"provider {provider!r} is not registered; add it to {PROVIDERS_ENV} "
                                 '(e.g. {"my-sandbox": "my_pkg.env:MyEnvironment"})')
    return None

# The agent sees a dummy key: the endpoint is yeto's recorder / Miles' session
# server, which does not authenticate the agent.
AGENT_API_KEY = "dummy"

# Claude Code behind the records proxy's Anthropic Messages route (agent_env).
CLAUDE_CODE_ENV: Mapping[str, str] = {
    # x-claude-code-request-class on every call: the gateway keeps sidecar calls
    # (compaction, auxiliary, subagent) out of the records
    "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
    # no attribution block in front of the system prompt (the gateway joins the system blocks)
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    # no tool search, context management or structured-output fields: the gateway refuses or ignores them
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    # the gateway streams a reply once it is complete; pings alone keep a stream up ~10 min by default
    "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "1800000",
}

# Harbor codex CLI flags: the gateway serves no reasoning summaries (it refuses
# ``reasoning.summary`` other than none) and no hosted web search.
CODEX_KWARGS: Mapping[str, str] = {"reasoning_summary": "none", "web_search": "disabled"}


@dataclass(frozen=True)
class HarborSettings:
    """Where Harbor finds tasks and writes trials, and backend-specific provider kwargs."""

    tasks_dir: Path
    trials_dir: Path = Path("/tmp/harbor_trials")
    provider_kwargs: Mapping[str, Any] = field(default_factory=dict)
    timeout_multiplier: float = 1.0
    setup_retries: int = 0  # HarborHarness retries of failures before the agent ran
    # The records proxy's signed per-turn max_tokens; agents that send max_tokens
    # on every call (pi) must send this value.  Set by the agentic round.
    turn_max_tokens: int | None = None
    # harness.sandbox_ttl (:func:`sandbox_ttl_s`): every trial sandbox's TTL (None: derived), the
    # margin an AgentENV trial gets over its wall clock, a boat trial's TTL
    sandbox_ttl_s: int | None = None
    sandbox_ttl_margin_s: float = 900.0
    sandbox_ttl_default_s: int = 3 * 3600

    @classmethod
    def from_env(cls) -> HarborSettings:
        """Worker settings from the environment; both backends read the same variables.

        ``HARBOR_TASKS_DIR`` (required), ``HARBOR_TRIALS_DIR`` (default
        ``/tmp/harbor_trials``), ``HARBOR_ENV_KWARGS`` (JSON object, provider
        kwargs), ``HARBOR_TIMEOUT_MULTIPLIER`` (default 1.0).  The setup retries
        and the sandbox TTL are the ``harness.setup_retries`` / ``harness.sandbox_ttl``
        breakers (:mod:`.breaker_settings`; env ``HARBOR_SETUP_RETRIES`` is their alias).
        """
        tasks_dir = os.environ.get("HARBOR_TASKS_DIR", "").strip()
        if not tasks_dir:
            raise HarnessConfigError("set HARBOR_TASKS_DIR to the Harbor task directories")
        try:
            provider_kwargs = json.loads(os.environ.get("HARBOR_ENV_KWARGS", "") or "{}")
            multiplier = float(os.environ.get("HARBOR_TIMEOUT_MULTIPLIER", "") or 1.0)
        except ValueError as exc:
            raise HarnessConfigError(f"bad Harbor environment variable: {exc}") from exc
        if not isinstance(provider_kwargs, dict):
            raise HarnessConfigError("HARBOR_ENV_KWARGS must be a JSON object")
        ttl_s = breaker_settings.setting("harness.sandbox_ttl.limit_s")
        if ttl_s is not None and provider_kwargs.get("ttl_s") not in (None, ttl_s):
            raise HarnessConfigError(f"HARBOR_ENV_KWARGS ttl_s {provider_kwargs['ttl_s']} disagrees with "
                                     f"harness.sandbox_ttl.limit_s {ttl_s} "
                                     f"({breaker_settings.source('harness.sandbox_ttl.limit_s')})")
        return cls(
            tasks_dir=Path(tasks_dir),
            trials_dir=Path(os.environ.get("HARBOR_TRIALS_DIR", "") or "/tmp/harbor_trials"),
            provider_kwargs=provider_kwargs,
            timeout_multiplier=multiplier,
            setup_retries=setup_retries_from_env(),
            sandbox_ttl_s=ttl_s,
            sandbox_ttl_margin_s=float(breaker_settings.setting("harness.sandbox_ttl.margin_s")),
            sandbox_ttl_default_s=int(breaker_settings.setting("harness.sandbox_ttl.default_s")),
        )


SETUP_RETRIES_ENV = "HARBOR_SETUP_RETRIES"  # alias of harness.setup_retries.max_n


def setup_retries_from_env() -> int:
    """``harness.setup_retries.max_n`` (default 0, env ``HARBOR_SETUP_RETRIES``): retries of
    a trial that failed before the agent ran."""
    return int(breaker_settings.setting("harness.setup_retries.max_n"))


def model_allowed_hosts(endpoint: str) -> list[str]:
    """The model endpoint's hostname, for ``AgentConfig.extra_allowed_hosts``.

    One host, not the internet and not ``host:port``. Pinned Harbor's
    ``normalize_allowed_hosts`` rejects ports ("not URLs, ports, or paths").
    """
    from harbor.models.task.config import normalize_allowed_hosts

    host = urlparse(endpoint).hostname
    if not host:
        raise HarnessConfigError(f"model endpoint {endpoint!r} has no host to allow")
    try:
        return normalize_allowed_hosts([host])
    except ValueError as exc:
        raise HarnessConfigError(f"model endpoint {endpoint!r} is not an allowlist host ({exc})") from exc


_POLICY_WARNED: set[str] = set()
_POLICY_WARNED_LOCK = threading.Lock()


def _environment_class(env_config: Any) -> Any:
    """The Harbor environment class a ``TrialConfig.environment`` names, or None."""
    try:
        import_path = getattr(env_config, "import_path", None)
        if import_path:
            from harbor.utils.import_path import import_symbol

            return import_symbol(import_path)
        env_type = getattr(env_config, "type", None)
        if env_type is None:
            return None
        from harbor.environments.factory import _load_environment_class

        return _load_environment_class(env_type)
    except Exception:  # noqa: BLE001 - unknown: the caller keeps Harbor's own validation
        return None


@functools.lru_cache(maxsize=1)
def _docker_egress_kernel_support() -> bool:
    from harbor.environments.docker.docker import DockerEnvironment

    return bool(DockerEnvironment._egress_control_kernel_support())


def environment_switches_policy(env_class: Any, task_config: Any) -> bool:
    """Whether ``env_class`` can change its network policy after start
    (``capabilities.dynamic_network_policy``) for a task whose agent runs under a
    non-public policy.  The capability is an instance property in Harbor; it is read
    here from the class: yeto's AgentENV provider always can, boat never; Harbor's
    docker (and remote-docker, its subclass) only with egress control, which a
    non-public policy turns on for a Linux container on a Linux host or a kernel
    with nftables fib rules (``DockerEnvironment.__init__``).  Another provider is
    assumed able (Harbor validates it when the trial is built)."""
    if env_class is None:
        return True
    from harbor.environments.docker.docker import DockerEnvironment

    from .agentenv_env import AgentenvEnvironment
    from .boat_env import BoatEnvironment

    if issubclass(env_class, AgentenvEnvironment):
        return True
    if issubclass(env_class, BoatEnvironment):
        return False
    if issubclass(env_class, DockerEnvironment):
        from harbor.models.task.config import TaskOS

        if task_config.environment.os == TaskOS.WINDOWS:
            return False
        return sys.platform == "linux" or _docker_egress_kernel_support()
    return True


def _agent_phase_policies(task_config: Any, config: Any) -> list[Any]:
    """The task's agent-phase network policies before any run-time host (one per step)."""
    from harbor.models.trial.config import AgentConfig
    from harbor.trial.network_policy import resolve_agent_env_baseline, resolve_agent_phase_policy

    baseline = resolve_agent_env_baseline(task_config, config.environment)
    bare = AgentConfig(name=getattr(config.agent, "name", None) or "nop")
    return [resolve_agent_phase_policy(task_config, bare, baseline, step)
            for step in (task_config.steps or [None])]


def model_host_allowed(config: Any) -> bool:
    """Whether the model endpoint host goes on the agent's allowlist.

    Yes when the task's agent phase is public (Harbor then ignores the host) or the
    provider can switch policy at run time (the agent phase becomes the allowlist).
    No when the agent runs under a non-public policy (no-network, a task allowlist)
    on a provider that cannot switch: the host would make the agent phase differ from
    the baseline and Harbor would refuse every such trial.  The agent then cannot
    reach the model on those tasks; that is logged once per provider.  A config
    without a readable ``task.toml`` (CPU fakes) keeps the host.
    """
    try:
        from harbor.models.task.config import NetworkMode, TaskConfig

        path = Path(config.task.path) / "task.toml"
        task_config = TaskConfig.model_validate_toml(path.read_text())
        policies = _agent_phase_policies(task_config, config)
    except Exception:  # noqa: BLE001 - not a readable Harbor task: keep the host, Harbor decides
        return True
    if all(p.network_mode == NetworkMode.PUBLIC for p in policies):
        return True
    env_class = _environment_class(config.environment)
    if environment_switches_policy(env_class, task_config):
        return True
    provider = getattr(env_class, "__name__", None) or str(getattr(config.environment, "type", "?"))
    with _POLICY_WARNED_LOCK:
        first = provider not in _POLICY_WARNED
        _POLICY_WARNED.add(provider)
    if first:
        modes = sorted({p.network_mode.value for p in policies if p.network_mode != NetworkMode.PUBLIC})
        logger.warning("Harbor provider %s cannot change network policy after start: tasks whose agent "
                       "runs under %s get no model-endpoint allowlist entry, so their agent cannot reach "
                       "the model (use a provider with dynamic_network_policy, e.g. agentenv); logged "
                       "once per provider", provider, "/".join(modes))
    return False


def bind_trial_runtime(config: Any, endpoint: str) -> str | None:
    """Hostname allowlist and verifier ``FLAG`` after whichever builder ran.

    Miles' built-in ``docker`` builder is not :func:`build_trial_config`, so
    :meth:`HarborHarness.run` calls this on the returned config. Dict fakes
    used by CPU tests have no ``agent`` / ``verifier`` and are left alone.

    Returns the FLAG to publish for compose interpolation, or ``None``.
    Does not write ``os.environ`` or ``EnvironmentConfig.env``.
    """
    agent = getattr(config, "agent", None)
    if agent is not None and hasattr(agent, "extra_allowed_hosts"):
        agent.extra_allowed_hosts = model_allowed_hosts(endpoint) if model_host_allowed(config) else []
    verifier = getattr(config, "verifier", None)
    if verifier is None or not hasattr(verifier, "env"):
        return None
    env = dict(verifier.env or {})
    flag = str(env.get("FLAG") or secrets.token_hex(16))
    if env.get("FLAG") != flag:
        verifier.env = {**env, "FLAG": flag}
    return flag


COMPOSE_FILE = "docker-compose.yaml"


def task_has_compose(tasks_dir: Path, task: AgentTask) -> bool:
    """The task carries an ``environment/docker-compose.yaml`` (a compose task).

    The one test of a compose task: the sampler start check (planner needed,
    :meth:`yeto.rl.engine.engine_sampler_entry.TaskDirCheck.compose_without_planner`)
    and the trial (FLAG on the compose interpolation slot) both use it.  A compose
    file under ``tests/`` alone does not make a compose task
    (:func:`compose_shape_error`)."""
    return (task_dir(tasks_dir, task) / "environment" / COMPOSE_FILE).is_file()


def compose_shape_error(tasks_dir: Path, task: AgentTask) -> str | None:
    """Why an AgentENV task's compose layout is not supported, or None.

    A ``tests/docker-compose.yaml`` (a separate verifier's project) is run only
    beside an ``environment/docker-compose.yaml``: without one the task is not a
    compose task (:func:`task_has_compose`), so its trial would plan no project
    and get no compose FLAG, and the verifier's project could not start."""
    root = task_dir(tasks_dir, task)
    if (root / "tests" / COMPOSE_FILE).is_file() and not (root / "environment" / COMPOSE_FILE).is_file():
        return (f"task {task.task_id} has tests/{COMPOSE_FILE} but no environment/{COMPOSE_FILE}; "
                "the agentenv provider runs a separate verifier's compose project only beside the "
                "task's own compose project (environment/), so add one or drop the tests/ project")
    return None


def _compose_interpolation_env(env_kwargs: dict[str, Any], flag: str) -> None:
    """Put ``FLAG`` on the compose-only kwargs slot, not the container env."""
    raw = env_kwargs.get(COMPOSE_INTERPOLATION_ENV)
    if raw is None:
        slot: dict[str, str] = {}
    elif isinstance(raw, Mapping):
        slot = {str(key): str(value) for key, value in raw.items()}
    else:
        raise HarnessConfigError(f"{COMPOSE_INTERPOLATION_ENV} must be a mapping")
    slot["FLAG"] = flag
    env_kwargs[COMPOSE_INTERPOLATION_ENV] = slot


def anthropic_base_url(endpoint: str) -> str:
    """The Anthropic base URL of an OpenAI base URL (``<base>/v1``): an Anthropic
    client appends ``/v1/messages`` itself."""
    base = endpoint.rstrip("/")
    if not base.endswith("/v1"):
        raise HarnessConfigError(f"model endpoint {endpoint!r} does not end in /v1")
    return base[:-len("/v1")]


def agent_env(agent: str, endpoint: str, *, max_tokens: int | None = None) -> dict[str, str]:
    """Environment that points an installed agent at ``endpoint`` (OpenAI base URL).

    yeto's codex agent (:mod:`.codex_agent`) writes ``OPENAI_BASE_URL`` into the
    ``yeto`` model provider in ``$CODEX_HOME/config.toml``.  Other OpenAI-protocol agents read one of the two
    names; yeto's pi agent (:mod:`.pi_agent`) writes it into pi's ``models.json``
    and runs pi offline (:data:`.pi_config.PI_PROCESS_ENV`).  Harbor's claude-code
    agent gets the records proxy's Anthropic Messages route (:func:`anthropic_base_url`),
    :data:`CLAUDE_CODE_ENV`, and ``max_tokens`` (the signed per-turn value, which
    Claude Code sends on every call) as ``CLAUDE_CODE_MAX_OUTPUT_TOKENS``.
    """
    if agent == "claude-code":
        env = {"ANTHROPIC_BASE_URL": anthropic_base_url(endpoint), "ANTHROPIC_API_KEY": AGENT_API_KEY,
               **CLAUDE_CODE_ENV}
        if max_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
        return check_agent_env(env)
    env = {"OPENAI_BASE_URL": endpoint, "OPENAI_API_BASE": endpoint, "OPENAI_API_KEY": AGENT_API_KEY}
    if agent == "pi":
        env.update(PI_PROCESS_ENV)
    return check_agent_env(env)


def build_trial_config(task: AgentTask, endpoint: str, settings: HarborSettings) -> Any:
    """yeto's own ``TrialConfig`` builder.

    verl uses it for every provider; Miles uses it for :data:`CUSTOM_PROVIDERS`
    (the Miles example only accepts Harbor's built-in ``EnvironmentType``).

    Each trial gets a new ``FLAG`` (``secrets.token_hex(16)``). The verifier
    receives that literal in ``TrialConfig.verifier.env`` (verifier exec only).
    Docker compose interpolation receives it through
    :data:`COMPOSE_INTERPOLATION_ENV` on ``docker`` and ``remote-docker``, and on
    ``agentenv`` when the task carries a compose project.
    It is not placed in the agent env or ``EnvironmentConfig.env``: those are
    copied into the main container.
    """
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
        VerifierConfig,
    )

    try:
        path = task_dir(settings.tasks_dir, task)
        import_path = provider_import_path(task.provider)
        if import_path is not None:
            env_target: dict[str, Any] = {"import_path": import_path}
        else:
            env_target = {"type": EnvironmentType(task.provider)}
    except (FileNotFoundError, ValueError) as exc:  # TrustViolation (escape) is not caught: it stops the run
        raise HarnessConfigError(str(exc)) from exc
    if import_path == CUSTOM_PROVIDERS["agentenv"]:
        shape = compose_shape_error(settings.tasks_dir, task)
        if shape is not None:  # the sampler start check refuses the same tasks
            raise HarnessConfigError(shape)
    kwargs: dict[str, Any] = {}
    version = task.agent_version or {"codex": CODEX_VERSION, "pi": PI_VERSION}.get(task.agent)
    if version is not None:
        kwargs["version"] = version
    if task.agent == "codex":
        kwargs.update(CODEX_KWARGS)
    if task.budget.max_seq_len is not None and task.agent.startswith("terminus"):
        kwargs["max_seq_len"] = task.budget.max_seq_len
    # pi: Harbor's ``--provider`` is the model-name prefix; ``yeto`` is the
    # provider pi_config writes (and Harbor copies no host key for it).
    # claude-code: Harbor passes the whole name as ANTHROPIC_MODEL behind a base
    # URL, and the gateway accepts its own model name only.
    model_provider = PI_PROVIDER_ID if task.agent == "pi" else "openai"
    model_name = task.model_name if task.agent == "claude-code" else f"{model_provider}/{task.model_name}"
    agent = AgentConfig(
        name=task.agent,
        model_name=model_name,
        override_timeout_sec=task.budget.agent_timeout_s,
        extra_allowed_hosts=model_allowed_hosts(endpoint),
        env=agent_env(task.agent, endpoint, max_tokens=settings.turn_max_tokens),
        kwargs=kwargs,
    )
    if task.agent == "codex":
        use_yeto_codex(agent)
    elif task.agent == "pi":
        use_yeto_pi(agent, max_tokens=settings.turn_max_tokens)
    env_kwargs = dict(settings.provider_kwargs)
    if import_path == CUSTOM_PROVIDERS["agentenv"] and task.agent_template is not None:
        env_kwargs["agent_template"] = task.agent_template
    ttl_s = sandbox_ttl_s(task.provider, task.budget.wall_clock_s, settings)
    if ttl_s is not None and "ttl_s" not in env_kwargs:
        env_kwargs["ttl_s"] = ttl_s
    flag = secrets.token_hex(16)
    # Shallow-copy the operator slot before writing FLAG: provider_kwargs is
    # shared by every trial in the process.
    compose_interpolates = (task.provider == "docker"
                            or import_path in (CUSTOM_PROVIDERS["remote-docker"],
                                               CUSTOM_PROVIDERS["agentenv"]))
    if compose_interpolates and (import_path != CUSTOM_PROVIDERS["agentenv"]
                                 or task_has_compose(settings.tasks_dir, task)):
        _compose_interpolation_env(env_kwargs, flag)
    config = TrialConfig(
        task=TaskConfig(path=path),
        agent=agent,
        environment=EnvironmentConfig(**env_target, delete=True, kwargs=env_kwargs),
        verifier=VerifierConfig(env={"FLAG": flag}, override_timeout_sec=task.budget.verifier_timeout_s),
        trials_dir=settings.trials_dir,
        timeout_multiplier=settings.timeout_multiplier,
    )
    if not model_host_allowed(config):  # no-network task on a provider that cannot switch policy
        config.agent.extra_allowed_hosts = []
    return config


AGENTENV_TTL_MARGIN_S = 900  # create (cold start, setup retries), verifier upload, delete
# providers whose environment takes a ``ttl_s`` kwarg (yeto's own); Harbor's would refuse it
TTL_PROVIDERS = frozenset({"agentenv", "boat"})


def agentenv_ttl_s(wall_clock_s: float, margin_s: float = AGENTENV_TTL_MARGIN_S) -> int:
    """An AgentENV trial microVM's TTL: the trial wall clock (the outer cap of the whole
    trial) plus ``margin_s`` (``harness.sandbox_ttl.margin_s``)."""
    return int(float(wall_clock_s)) + int(margin_s)


def sandbox_ttl_s(provider: str, wall_clock_s: float, settings: HarborSettings) -> int | None:
    """The ``ttl_s`` kwarg a trial's environment gets (``harness.sandbox_ttl``), None for none.

    The TTL is the backstop for a lost delete (a killed sampler).  An explicit
    ``limit_s`` applies to every :data:`TTL_PROVIDERS` provider; without it an AgentENV
    microVM lives the trial's wall clock plus the margin, not a fixed three hours, and a
    boat VM ``default_s`` (3 h, ``boat_sandbox.DEFAULT_TTL_S``)."""
    if provider not in TTL_PROVIDERS:
        return None
    if settings.sandbox_ttl_s is not None:
        return int(settings.sandbox_ttl_s)
    if provider == "agentenv":
        return agentenv_ttl_s(wall_clock_s, settings.sandbox_ttl_margin_s)
    return int(settings.sandbox_ttl_default_s)


def verdict_from_result(result: Any, *, trial_dir: str | None = None) -> TrialVerdict:
    """Harbor ``TrialResult`` -> :class:`TrialVerdict` (no classification here)."""
    exc = getattr(result, "exception_info", None)
    verifier = getattr(result, "verifier_result", None)
    rewards = getattr(verifier, "rewards", None) if verifier is not None else None
    timings: dict[str, float] = {}
    for name, phase in (("total_time", result),
                        ("env_setup_time", getattr(result, "environment_setup", None)),
                        ("agent_setup_time", getattr(result, "agent_setup", None)),
                        ("agent_run_time", getattr(result, "agent_execution", None)),
                        ("eval_time", getattr(result, "verifier", None))):
        started = getattr(phase, "started_at", None)
        finished = getattr(phase, "finished_at", None)
        if started is not None and finished is not None:
            timings[name] = (finished - started).total_seconds()
    metrics: dict[str, Any] = {}
    agent_result = getattr(result, "agent_result", None)
    for name in ("n_input_tokens", "n_output_tokens", "n_steps"):
        if (value := getattr(agent_result, name, None)) is not None:
            metrics[name] = value
    return TrialVerdict(
        rewards=dict(rewards) if rewards is not None else None,
        exception_type=getattr(exc, "exception_type", None) if exc is not None else None,
        exception_message=str(getattr(exc, "exception_message", "")) if exc is not None else "",
        timings_s=timings,
        agent_metrics=metrics,
        trial_dir=trial_dir,
    )


# Exceptions that are never retried even before the agent ran: the task or
# the configuration is wrong, so another sandbox fails the same way.  Matched by
# class name (Harbor records ``type(exc).__name__``), so a ValueError subclass
# such as the agentenv ComposeDefinitionError needs its own entry.
NOT_RETRIED_EXCEPTIONS = frozenset({"ValueError", "TypeError", "FileNotFoundError", "HarnessConfigError",
                                    "TrustViolation", "BoatQuotaError", "ComposeDefinitionError"})
# A provider or harness module missing from the image (boat_sdk, e2b, ...) is not
# retried either (:func:`missing_module`), except an import that raced another
# trial's first import of a package with an import cycle: "cannot import name ...
# from partially initialized module ... (most likely due to a circular import)" (or
# importlib's _DeadlockError, another name) succeeds on the next attempt.
IMPORT_EXCEPTIONS = frozenset({"ImportError", "ModuleNotFoundError"})
TRANSIENT_IMPORT_MARKERS = ("partially initialized module", "circular import", "deadlock detected")


def missing_module(name: Any, message: Any = "") -> bool:
    """``name`` / ``message`` (an exception) is a module the image does not have: an
    ``ImportError`` or ``ModuleNotFoundError`` that is not a concurrent first import of
    a package with an import cycle (:data:`TRANSIENT_IMPORT_MARKERS`)."""
    if name not in IMPORT_EXCEPTIONS:
        return False
    text = str(message or "").lower()
    return not any(marker in text for marker in TRANSIENT_IMPORT_MARKERS)


def retryable_setup_failure(result: Any) -> str | None:
    """Exception name when the trial failed before the agent ran, else ``None``.

    Before the agent's first command nothing the policy produced exists:
    the sandbox start, the image pull and the agent install (Codex: apt,
    nvm, npm) are infrastructure.  Such a failure is retried on a new
    sandbox; once the retries are spent it stays ABORTED (outcome.classify).
    A failure after the agent started is never retried here: its outcome
    (POLICY_LIMIT or ABORTED) is decided from the verdict.
    """
    exc = getattr(result, "exception_info", None)
    if exc is None:
        return None
    name = getattr(exc, "exception_type", None) or "unknown"
    agent_run = getattr(result, "agent_execution", None)
    if (getattr(agent_run, "started_at", None) is not None
            or getattr(result, "verifier_result", None) is not None
            or name in POLICY_LIMIT_EXCEPTIONS or name in NOT_RETRIED_EXCEPTIONS
            or missing_module(name, getattr(exc, "exception_message", ""))):
        return None
    return name


class HarborHarness:
    """``AgentHarness`` over Harbor ``Trial``; one sandbox per call.

    ``setup_retries`` (``harness.setup_retries``, default 0 = off): a trial that failed
    before the agent ran (:func:`retryable_setup_failure`) runs again from a new
    ``TrialConfig``, after ``retry_backoff_s * 2**attempt`` seconds (with jitter, capped
    at ``retry_backoff_max_s``).  ``None`` takes the registry value
    (:mod:`.breaker_settings`).  The verdict says how many attempts ran
    (``agent_metrics["setup_attempts"]``) and which exceptions were retried.

    Trips (setup retries spent, failed reach checks) are counted for the round's
    ``rl_breaker`` events (:meth:`take_trips`, :func:`.breaker_settings.trip_events`).
    """

    def __init__(self, build_config: TrialConfigBuilder, *, trial_cls: Any = None, setup_retries: int | None = None,
                 retry_backoff_s: float | None = None, retry_backoff_max_s: float | None = None,
                 sleep: Callable[[float], Any] = asyncio.sleep, limits: SandboxLimits | None = None) -> None:
        if setup_retries is None:
            setup_retries = int(breaker_settings.setting("harness.setup_retries.max_n"))
        if retry_backoff_s is None:
            retry_backoff_s = float(breaker_settings.setting("harness.setup_retries.backoff_initial_s"))
        if retry_backoff_max_s is None:
            retry_backoff_max_s = float(breaker_settings.setting("harness.setup_retries.backoff_max_s"))
        if setup_retries < 0:
            raise ValueError("setup_retries must be >= 0")
        self._limits = limits  # None: the process-wide sandbox caps (.capacity)
        self._build_config = build_config
        self._trial_cls = trial_cls
        self._setup_retries = setup_retries
        self._retry_backoff_s = retry_backoff_s
        self._retry_backoff_max_s = retry_backoff_max_s
        self._sleep = sleep
        self._trips: Counter[str] = Counter()
        self._trips_lock = threading.Lock()  # trials run on several loops' threads

    @property
    def setup_retries(self) -> int:
        return self._setup_retries

    def take_trips(self) -> dict[str, int]:
        """Breaker trips since the last call, by registry name (and reset them)."""
        with self._trips_lock:
            trips, self._trips = dict(self._trips), Counter()
        return trips

    def _count_trips(self, failure: str | None, retried: list[str]) -> None:
        reach = sum(1 for name in [*retried, failure] if name == breaker_settings.REACH_FAILURE)
        spent = failure is not None and self._setup_retries > 0
        with self._trips_lock:
            if reach:
                self._trips["harness.reach_check"] += reach
            if spent:
                self._trips["harness.setup_retries"] += 1

    def _trial(self) -> Any:
        if self._trial_cls is None:
            from yeto.launch.image_check import check_image_at_start

            check_image_at_start()  # the image's Harbor layer must match docker/harbor-layer
            from harbor.trial.trial import Trial

            from .verifier_workspace import install_verifier_workspace_hook

            install_verifier_workspace_hook()
            self._trial_cls = Trial
        return self._trial_cls

    async def _create_and_run(self, slots: Any, config: Any, flag: str | None, *,
                              trajectory_id: str = "") -> tuple[Any, Any]:
        from yeto.sandbox.handle import DetachedAgentSentinel, SANDBOX_HANDLE_CALLBACK

        from .compose_flag import compose_flag

        def _attach_handle_hook(trial: Any) -> None:
            cb = SANDBOX_HANDLE_CALLBACK.get()
            if cb is None:
                return
            env = getattr(trial, "environment", None)
            if env is None or not callable(getattr(env, "capture_handle", None)):
                return
            orig_start = getattr(env, "start", None)
            if not callable(orig_start):
                return

            async def _wrapped_start(*args: Any, **kwargs: Any) -> Any:
                out = await orig_start(*args, **kwargs)
                try:
                    handle = env.capture_handle(trajectory_id=trajectory_id)
                except TypeError:
                    handle = env.capture_handle()
                if handle is not None:
                    cb(handle, DetachedAgentSentinel().exit_path)
                return out

            env.start = _wrapped_start

        with compose_flag(flag):
            if slots is None:
                trial = await self._trial().create(config)
                _attach_handle_hook(trial)
                return trial, await trial.run()
            async with slots.slot():  # held from create to teardown (.capacity)
                trial = await self._trial().create(config)
                _attach_handle_hook(trial)
                return trial, await trial.run()

    async def run(self, task: AgentTask, endpoint: str) -> TrialVerdict:
        retried: list[str] = []
        attempt = 0
        provider = getattr(task, "provider", None)
        slots = None if provider is None else (self._limits or process_limits()).slots(provider)
        while True:
            config = self._build_config(task, endpoint)  # config errors raise: they fail every sample
            flag = bind_trial_runtime(config, endpoint)
            # Trial.run stops its environment on cancellation (the outer wall-clock cap).
            trial, result = await self._create_and_run(
                slots, config, flag, trajectory_id=str(getattr(task, "trajectory_id", "") or ""))
            failure = retryable_setup_failure(result)
            if failure is None or attempt >= self._setup_retries:
                break
            retried.append(failure)
            delay = min(self._retry_backoff_max_s, self._retry_backoff_s * 2 ** attempt) * random.uniform(0.5, 1.0)
            logger.warning("Harbor trial of %s failed before the agent ran (%s); retry %d/%d in %.1f s",
                           task.task_id, failure, attempt + 1, self._setup_retries, delay)
            attempt += 1
            await self._sleep(delay)
        self._count_trips(failure, retried)
        paths = getattr(trial, "paths", None)
        trial_dir = getattr(paths, "trial_dir", None)
        verdict = verdict_from_result(result, trial_dir=None if trial_dir is None else str(trial_dir))
        if not self._setup_retries:
            return verdict
        metrics = {**verdict.agent_metrics, "setup_attempts": attempt + 1}
        if retried:
            metrics["setup_retried"] = retried
        return replace(verdict, agent_metrics=metrics)

    async def reattach(
        self,
        task: AgentTask,
        endpoint: str,
        handle: Any,
        *,
        sentinel_path: str | None = None,
        poll_s: float = 1.5,
        verifier_fn: Callable[[Any, AgentTask], Any] | None = None,
    ) -> TrialVerdict:
        """Reattach to a live sandbox after a durable SessionHost restart, poll its
        detached agent sentinel to completion, run the verifier, and tear down."""
        from yeto.sandbox.handle import poll_detached_agent, sentinel_from_exit_path

        provider = str(getattr(handle, "provider", None) or getattr(task, "provider", ""))
        slots = None if not provider else (self._limits or process_limits()).slots(provider)

        async def _run_reattached() -> TrialVerdict:
            env = await _reattach_environment(provider, handle, task, endpoint, self._build_config)
            sentinel = sentinel_from_exit_path(sentinel_path)
            try:
                status = await poll_detached_agent(
                    lambda cmd: env.exec(command=cmd),
                    sentinel,
                    poll_s=poll_s,
                    timeout_s=task.budget.agent_timeout_s,
                )
                if status.state != "exited":
                    return TrialVerdict(
                        rewards=None,
                        exception_type="DetachedAgentLost",
                        exception_message=f"detached agent in sandbox {handle.sandbox_id} entered state {status.state}",
                    )
                if verifier_fn is not None:
                    rewards = await verifier_fn(env, task)
                    return TrialVerdict(rewards=dict(rewards) if rewards is not None else None)
                return await _verify_reattached_environment(env, task, endpoint, self._build_config)
            finally:
                try:
                    await env.stop(delete=True)
                except Exception as exc:  # noqa: BLE001 - best-effort cleanup after reattach
                    logger.warning("reattached sandbox %s teardown failed: %r", getattr(handle, "sandbox_id", "?"), exc)

        if slots is None:
            return await _run_reattached()
        async with slots.slot():
            return await _run_reattached()


async def _reattach_environment(provider: str, handle: Any, task: AgentTask, endpoint: str,
                                build_config: TrialConfigBuilder) -> Any:
    """Instantiate a provider's :class:`ReattachableSandbox` bound to ``handle``."""
    config = build_config(task, endpoint)
    env_cfg = getattr(config, "environment", None)
    kwargs = dict(getattr(env_cfg, "kwargs", None) or {})
    if provider == "remote-docker":
        from .remote_docker_env import RemoteDockerEnvironment

        return await RemoteDockerEnvironment.reattach(handle, **kwargs)
    if provider == "agentenv":
        from .agentenv_env import AgentenvEnvironment

        return await AgentenvEnvironment.reattach(handle, **kwargs)
    if provider == "boat":
        from .boat_env import BoatEnvironment

        return await BoatEnvironment.reattach(handle, **kwargs)
    raise HarnessConfigError(f"unsupported reattach sandbox provider {provider!r}")


async def _verify_reattached_environment(env: Any, task: AgentTask, endpoint: str,
                                         build_config: TrialConfigBuilder) -> TrialVerdict:
    """Run Harbor's ``Verifier`` against a reattached live environment."""
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from harbor.verifier.verifier import Verifier

    config = build_config(task, endpoint)
    bind_trial_runtime(config, endpoint)
    harbor_task = Task(config.task.path)
    trial_dir = Path(config.trials_dir) / f"reattach-{task.trajectory_id}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    paths = TrialPaths(trial_dir=trial_dir)
    verifier = Verifier(
        task=harbor_task,
        trial_paths=paths,
        environment=env,
        override_env=dict(getattr(getattr(config, "verifier", None), "env", None) or {}),
    )
    verifier_result = await verifier.verify()
    rewards = getattr(verifier_result, "rewards", None)
    return TrialVerdict(
        rewards=dict(rewards) if rewards is not None else None,
        trial_dir=str(trial_dir),
    )
