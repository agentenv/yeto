"""``vllm-agent``: a vLLM server on an engine node whose engine agent
(:mod:`yeto.rl.engine.engine_agent`) runs, fetches and loads the releases; the
adapter of a session host's engine pool.

It is :class:`~.vllm_remote.VllmRemoteEngine` split in two planes:

* data plane, straight to the vLLM server at ``ServerConfig.url`` (as
  ``vllm-remote``): ``generate_tokens`` / ``generate`` / ``score`` and
  ``abort_generations`` (the ``turn`` weight switch);
* control plane, to the agent at ``options.agent_url`` through the same HTTP call
  (:meth:`~.server.AttachedServer.send`) with the shared secret
  (``options.agent_secret_file``) in its header (only agent requests carry it; the
  vLLM server gets none): ``start`` (``POST /agent/attach``,
  again while the release downloads), ``load`` (``POST /agent/load``),
  ``served_version`` (the agent's ``served.version`` while it reports ``checked``;
  read at most every ``agent_state_ttl_s``; while this adapter's own load runs, the
  version it served before), ``check_health`` (vLLM ``/health`` and the agent's
  state answer) and ``healthy`` (also ``checked``, except while this adapter's own
  load runs).

An :class:`~yeto.rl.engine.engine_pool.EnginePool` takes an engine whose
``served_version()`` is None out at its next probe, so an agent that reports
``checked`` false is out of the routing; the probe of an engine that is out uses
``check_health`` (answers, not fatal), so it is attached again (the agent restarts
an unchecked engine on the release) once it answers. ``start`` attaches with
:meth:`~.server.AttachedServer.attach_checked` once the agent serves the release.
The server-restart detection and the reload planning of ``vllm-remote``
(``server_identity``, ``after_attach``) are left off: the agent restarts vLLM
itself on the release it was ordered to serve and reports what it serves, which is
what the pool reads. The pool's readmission calls :meth:`rejoin`, which asks the
agent what it serves and never blocks past ``options.agent_timeout_s``: a busy
agent or a release still downloading fails it, and the next probe tries again.
``abort_generations`` is vLLM's (``/pause?mode=abort`` then ``/resume``, within
the control-call timeout ``options.control_timeout_s``; needs
``server.in_place_reload``, i.e. the node's server runs the dev-mode routers).

``start`` / ``load`` take the release (a :class:`~yeto.rl.engine.policy_release.PolicyRelease`,
its record, or a handle with a ``release`` attribute), not a directory: the engine
node fetches the files into its own cache, the host never has them. ``None`` is
the agent's start weights (its base, or the release it started on with
``start_on_latest``) at the given version.

A release error the agent reports is raised as the follower's
(:func:`release_error`): ``incomplete`` / ``not_on_disk`` ->
:class:`~yeto.rl.engine.policy_release.ReleaseIncomplete`, ``delta`` ->
:class:`~yeto.rl.engine.release_delta.ReleaseDeltaError`, ``digest`` ->
:class:`~yeto.rl.engine.policy_release.ReleaseDigestMismatch`, ``download`` /
``not_loaded`` -> :class:`~yeto.rl.engine.policy_release.ReleaseNotLoaded` (the
loader's ``reason``); an agent that went fatal or does not answer ->
:class:`~yeto.rl.engine.sampler_engine.EngineUnavailable`.

The section takes the ``vllm-remote`` fields plus ``options.agent_url``,
``options.agent_secret_file``, ``options.agent_timeout_s`` (default 30: the
state, attach-while-downloading and ready answers; a load waits up to
``server.request_timeout_s``), ``options.agent_poll_s`` (5) and
``options.agent_state_ttl_s`` (1).
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yeto.rl.engine.engine_agent import (
    DELTA,
    DIGEST,
    DOWNLOAD,
    FATAL,
    INCOMPLETE,
    NOT_LOADED,
    NOT_ON_DISK,
    SECRET_HEADER,
)
from yeto.rl.engine.policy_release import (
    SCHEMA,
    PolicyRelease,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
)
from yeto.rl.engine.release_delta import ReleaseDeltaError
from yeto.rl.engine.sampler_engine import (
    RELOAD_IN_PLACE,
    RELOAD_RESTART,
    EngineUnavailable,
    LoadReport,
    SamplerEngineError,
)

from .server import ServerConfig
from .vllm_remote import VllmRemoteEngine, VllmRemoteOptions


def release_error(answer: Any, *, status: int = 0, what: str = "agent") -> Exception:
    """The follower's error for an agent's error answer (module doc)."""
    doc = answer if isinstance(answer, Mapping) else {}
    kind = doc.get("error_kind")
    message = f"{what}: {doc.get('message') or doc.get('error') or answer}"[:1000]
    file = doc.get("file") or (doc.get("ready") or {}).get("file")
    if kind in (INCOMPLETE, NOT_ON_DISK):
        return ReleaseIncomplete(message)
    if kind == DIGEST:
        return ReleaseDigestMismatch(message, file=file)
    if kind == DELTA:
        return ReleaseDeltaError(message, file=file)
    if kind == DOWNLOAD:
        return ReleaseNotLoaded(message, reason="download_failed", fields={"agent_error_kind": kind})
    if kind == NOT_LOADED:
        fields = dict(doc.get("fields") or {})
        fields["engine_touched"] = bool(doc.get("engine_touched", True))
        return ReleaseNotLoaded(message, reason=str(doc.get("reason") or NOT_LOADED), fields=fields)
    if kind == FATAL or status == 0 or status >= 500:
        return EngineUnavailable(message, status=503 if kind == FATAL else status)
    return SamplerEngineError(f"{message} (HTTP {status})")


def release_record(target: Any) -> dict[str, Any] | None:
    """The record the agent fetches and loads for a pool target (module doc)."""
    if target is None:
        return None
    if isinstance(target, PolicyRelease):
        return asdict(target)
    inner = getattr(target, "release", None)
    if isinstance(inner, PolicyRelease):
        return asdict(inner)
    if isinstance(target, Mapping) and target.get("schema") == SCHEMA:
        return dict(target)
    raise SamplerEngineError(f"vllm-agent: the engine node fetches the release itself and needs its record "
                             f"(a PolicyRelease), not {type(target).__name__} {str(target)[:200]!r}")


@dataclass
class VllmAgentOptions(VllmRemoteOptions):
    agent_url: str | None = None  # the engine agent, e.g. http://127.0.0.1:32000 (the reverse tunnel's end)
    agent_secret_file: str | None = None  # the shared secret (the file's content, stripped)
    agent_timeout_s: float = 30.0
    agent_poll_s: float = 5.0
    agent_state_ttl_s: float = 1.0


class AgentEngine(VllmRemoteEngine):
    """The adapter (module doc). ``http`` carries both planes (the agent requests
    with the secret header); ``secret``: the shared secret instead of reading
    ``options.agent_secret_file``."""

    ENGINE = "vllm"

    def __init__(self, config: ServerConfig, options: VllmAgentOptions | None = None, *,
                 secret: str | None = None, **kw: Any) -> None:
        options = options or VllmAgentOptions()
        if not options.agent_url or not str(options.agent_url).startswith(("http://", "https://")):
            raise SamplerEngineError(f"vllm-agent: options.agent_url must be the agent's http URL, "
                                     f"got {options.agent_url!r}")
        if secret is None:
            if not options.agent_secret_file:
                raise SamplerEngineError("vllm-agent: set options.agent_secret_file (the agent's shared secret)")
            try:
                secret = Path(options.agent_secret_file).expanduser().read_text(encoding="utf-8").strip()
            except OSError as error:
                raise SamplerEngineError(f"vllm-agent: cannot read options.agent_secret_file "
                                         f"{options.agent_secret_file}: {error.strerror or error}") from None
        if not secret:
            raise SamplerEngineError("vllm-agent: the agent secret is empty")
        for name in ("agent_timeout_s", "agent_poll_s"):
            if float(getattr(options, name)) <= 0:
                raise SamplerEngineError(f"vllm-agent: options.{name} must be > 0")
        if float(options.agent_state_ttl_s) < 0:
            raise SamplerEngineError("vllm-agent: options.agent_state_ttl_s must be >= 0")
        super().__init__(config, options, **kw)
        self.agent_url = str(options.agent_url).rstrip("/")
        self._secret = secret
        self._state_lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._state_at: float | None = None
        self._agent_loading = 0  # loads of this adapter in flight: the agent reports unchecked meanwhile
        self.last_agent_state: dict[str, Any] | None = None

    # ------------------------------------------------------------------ control plane
    def agent_call(self, method: str, path: str, body: Any = None, *,
                   timeout_s: float | None = None) -> tuple[int, Any]:
        """One agent request; raises :class:`EngineUnavailable` when nothing answered
        and :class:`SamplerEngineError` when the agent refused the secret."""
        status, data = self.send(method, f"{self.agent_url}{path}", body,
                                 float(timeout_s or self.options.agent_timeout_s), {SECRET_HEADER: self._secret})
        if status == 0:
            raise EngineUnavailable(f"engine agent at {self.agent_url} {method} {path}: no answer: "
                                    f"{str(data)[:300]}", status=0)
        if status in (401, 403):
            raise SamplerEngineError(f"engine agent at {self.agent_url} refused the secret (HTTP {status}); "
                                     "the host and the node must read the same secret file")
        return status, data

    def agent_state(self, *, fresh: bool = False) -> dict[str, Any]:
        """The agent's ``GET /agent/state`` (cached for ``agent_state_ttl_s`` unless
        ``fresh``); raises :class:`EngineUnavailable` when it does not answer."""
        with self._state_lock:
            now = self._clock()
            if (not fresh and self._state is not None and self._state_at is not None
                    and now - self._state_at < float(self.options.agent_state_ttl_s)):
                return self._state
        status, data = self.agent_call("GET", "/agent/state")
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} /agent/state")
        state = dict(data)
        with self._state_lock:
            self._state, self._state_at = state, self._clock()
            self.last_agent_state = state
        return state

    def _forget_state(self) -> None:
        with self._state_lock:
            self._state, self._state_at = None, None

    def served_version(self) -> int | None:
        """The version the agent reports serving, checked; None while detached,
        unchecked or not answering."""
        if self._process is None:
            return None
        if self._agent_loading:
            return self._version  # the agent reports unchecked until its load passes; the gate is closed
        try:
            state = self.agent_state()
        except SamplerEngineError:
            return None
        served = state.get("served") or {}
        if not state.get("checked") or served.get("version") is None:
            return None
        return int(served["version"])

    def check_health(self, timeout_s: float | None = None) -> None:
        """vLLM ``/health`` answers 200 and the agent answers its state without going
        down (the pool's probe of an engine that is out: it then attaches it, which
        restarts an unchecked engine on the agent)."""
        super().check_health(timeout_s)
        state = self.agent_state(fresh=True)
        if state.get("fatal"):
            raise EngineUnavailable(f"engine agent at {self.agent_url} is going down: {state['fatal']}", status=503)

    def healthy(self) -> bool:
        """Attached, both answer, and the agent reports ``checked`` (while this
        adapter's own load runs the agent reports unchecked: answering is enough)."""
        if self._process is None:
            return False
        try:
            self.check_health()
        except SamplerEngineError:
            return False
        if self._agent_loading:
            return True
        state = self._state or {}
        return bool(state.get("checked")) and (state.get("served") or {}).get("version") is not None

    # ------------------------------------------------------------------ lifecycle
    def start(self, release_dir: Any, version: int) -> LoadReport:
        """Have the agent serve ``release_dir`` (a release; None: its start weights) at
        ``version``, then attach to the vLLM server
        (:meth:`~.server.AttachedServer.attach_checked`)."""
        record = release_record(release_dir)
        began = self._clock()
        self._process, self._version = None, None
        self._forget_state()
        self.preflight(Path(self.config.base_dir))  # the R3 layer counts (vllm-remote's rule)
        answer = self._attach_agent(record, int(version), deadline=began + float(self.config.start_timeout_s))
        try:
            detail: dict[str, Any] = {"agent": self.agent_url, **self.attach_checked()}
            served = ((answer.get("state") or {}).get("served") or {}).get("version")
            if served is None or int(served) != int(version):
                raise SamplerEngineError(f"engine agent at {self.agent_url} serves v{served} after the attach, "
                                         f"not v{int(version)}")
        except BaseException:
            self._version = None
            raise
        self._version = int(version)
        report = answer.get("report") or {}
        detail["agent_report"] = report
        # no report: the agent served it already (nothing reloaded, as an attach-only start)
        mode = report.get("reload_mode") or (RELOAD_IN_PLACE if report else RELOAD_RESTART)
        return LoadReport(reload_mode=str(mode), pause_s=self._clock() - began, detail=detail)

    def rejoin(self, release_dir: Any, version: int) -> LoadReport:
        """Serve ``release_dir`` again after the pool took the engine out (its
        readmission, under the engine's op lock): the agent is asked, never assumed.
        Bounded by ``options.agent_timeout_s`` instead of ``start_timeout_s``: an agent
        that is busy (a load, an attach or its own restart of vLLM) or still downloads
        the release fails it at once with :class:`EngineUnavailable`, and an attach that
        does not answer in time goes on on the node; the pool's next probe tries again.
        One ``POST /agent/attach`` (it answers at once when the agent already serves
        the release, checked; else it loads it or restarts the unchecked engine on it),
        then the adapter attaches to vLLM when it was detached."""
        record = release_record(release_dir)
        began = self._clock()
        state = self.agent_state(fresh=True)
        if state.get("fatal"):
            raise EngineUnavailable(f"engine agent at {self.agent_url} is going down: {state['fatal']}", status=503)
        if state.get("busy"):
            raise EngineUnavailable(f"engine agent at {self.agent_url} is busy ({state['busy']}); "
                                    "the next probe tries again", status=0)
        timeout = float(self.options.agent_timeout_s)
        try:
            status, data = self.agent_call("POST", "/agent/attach", {"record": record, "version": int(version)},
                                           timeout_s=timeout)
        except EngineUnavailable as error:
            raise EngineUnavailable(f"engine agent at {self.agent_url} did not finish the attach within {timeout:g} s "
                                    f"(it goes on on the node; the next probe tries again): {error}",
                                    status=error.status) from None
        finally:
            self._forget_state()
        if status == 202:
            ready = (data or {}).get("ready") if isinstance(data, Mapping) else None
            raise EngineUnavailable(f"engine agent at {self.agent_url}: the release still downloads on the node "
                                    f"({ready}); the next probe tries again", status=0)
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} rejoin")
        served = ((data.get("state") or {}).get("served") or {}).get("version")
        if served is None or int(served) != int(version):
            raise SamplerEngineError(f"engine agent at {self.agent_url} serves v{served} after the attach, "
                                     f"not v{int(version)}")
        report = dict(data.get("report") or {})
        detail: dict[str, Any] = {"agent": self.agent_url, "agent_report": report or None,
                                  "rejoined": "serves it already" if not report else "the agent served it again"}
        if self._process is None:
            detail.update(self.attach_checked())
        self._version = int(version)
        return LoadReport(reload_mode=str(report.get("reload_mode") or RELOAD_IN_PLACE),
                          pause_s=self._clock() - began, detail=detail)

    def currently_serves(self) -> Path | None:
        """Unknown on the host (the release files are on the engine node): the agent
        reports what it serves (:meth:`rejoin`, :meth:`served_version`)."""
        return None

    def server_identity(self) -> dict[str, float | None] | None:
        """No restart detection (module doc): the agent reports what the server serves."""
        return None

    def after_attach(self) -> dict[str, Any]:
        """No reload planning here (module doc): the agent loaded the release."""
        return {"attached_serves": "the engine agent's report"}

    def _attach_agent(self, record: dict[str, Any] | None, version: int, *, deadline: float) -> dict[str, Any]:
        while True:
            status, data = self.agent_call("POST", "/agent/attach", {"record": record, "version": version},
                                           timeout_s=float(self.config.request_timeout_s))
            self._forget_state()
            if status == 200 and isinstance(data, Mapping):
                return dict(data)
            if status != 202:
                raise release_error(data, status=status, what=f"engine agent at {self.agent_url} attach")
            if self._clock() >= deadline:
                ready = (data or {}).get("ready") if isinstance(data, Mapping) else None
                raise EngineUnavailable(f"engine agent at {self.agent_url}: the release still downloads after "
                                        f"{self.config.start_timeout_s:g} s ({ready})", status=0)
            self._sleep(float(self.options.agent_poll_s))

    def load(self, release_dir: Any, version: int) -> LoadReport:
        """The agent loads and checks the release on its node (it must be on the
        node's disk: prefetched)."""
        record = release_record(release_dir)
        if record is None:
            raise SamplerEngineError("vllm-agent: a load needs a release (None is the start weights: use start)")
        if self._process is None:
            return self.start(release_dir, version)
        began = self._clock()
        self._agent_loading += 1
        try:
            status, data = self.agent_call("POST", "/agent/load", {"record": record},
                                           timeout_s=float(self.config.request_timeout_s))
        finally:
            self._agent_loading -= 1
            self._forget_state()
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} load")
        served = ((data.get("state") or {}).get("served") or {}).get("version")
        if served is None or int(served) != int(version):
            raise SamplerEngineError(f"engine agent at {self.agent_url} serves v{served} after the load, "
                                     f"not v{int(version)}")
        self._version = int(version)
        report = dict(data.get("report") or {})
        return LoadReport(reload_mode=str(report.get("reload_mode") or RELOAD_IN_PLACE),
                          pause_s=self._clock() - began, detail={"agent": self.agent_url, **report})

    def reload_in_place(self, model_dir: Path, version: int) -> dict[str, Any]:
        raise SamplerEngineError("vllm-agent: the engine node's agent loads releases; the host never reloads "
                                 "the server itself")

