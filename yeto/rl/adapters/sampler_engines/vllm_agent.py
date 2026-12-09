"""``vllm-agent``: a vLLM server on an engine node whose engine agent
(:mod:`yeto.rl.engine.engine_agent`) runs, fetches and loads the releases; the
adapter of a session host's engine pool.

It is :class:`~.vllm_remote.VllmRemoteEngine` split in two planes:

* data plane, straight to the vLLM server at ``ServerConfig.url`` (as
  ``vllm-remote``): ``generate_tokens`` / ``generate_tokens_stream`` /
  ``generate`` / ``score`` and ``abort_generations`` (the ``turn`` weight switch);
* control plane, to the agent at ``options.agent_url`` through the same HTTP call
  (:meth:`~.server.AttachedServer.send`) with the shared secret
  (``options.agent_secret_file``, or ``options.agent_secret_env``: the name of an
  environment variable that holds it; exactly one) in its header (only agent requests carry it; the
  vLLM server gets none): ``start`` (``POST /agent/attach``,
  again while the agent starts or the release downloads), ``load`` (``POST
  /agent/load``), ``served_version``, ``check_health`` (vLLM ``/health`` and the
  agent's state answer, not going down) and ``healthy`` (also serving what was
  ordered).

``served_version`` is the version this adapter ordered, and only while the agent
reports serving exactly that, checked: the same ``seq``, ``policy_hash`` and
``version`` as the answer of the last ``start`` / ``load`` / ``rejoin``, from the
same agent ``incarnation``. An agent that restarted (another incarnation, on its
start weights), rolled back, or was told by anybody else to serve another release
makes it None, so the pool's next probe takes the engine out instead of stamping
its completions with the wrong version. The agent's state is read at most every
``agent_state_ttl_s``, within ``agent_state_timeout_s`` (5).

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
Those dev-mode routes have no authentication: the tunnel that brings the vLLM and
agent ports to the session host must not make them reachable from the sandboxes.

R3 layer counts: the host holds no weights, so ``base_dir/config.json`` is usually
not readable here. This host's counts (``options.moe_layers`` /
``options.dense_layers``, else ``base_dir/config.json`` when readable here) come
first; a count this host does not know is taken from the agent (``r3_layers`` of its
state, in every attach answer: what the node's engine was started with, from the
checkpoint on the node). A count both give that differs refuses the attach, and so
do R3 with a MoE layer count neither gives (the message says how to fix it) and
counts other than those of the adapter's first attach (a node that serves another
model). The start report has them (``detail["r3_layers"]``).

A ``start`` that fails anywhere (the agent, ``/health``, the served model or the
R3 layer counts) leaves the adapter detached, so a later ``rejoin`` checks the
server again instead of skipping the checks. ``start`` and ``rejoin`` send
``/resume`` once they attached (idempotent, within the control-call timeout): a
host ``/resume`` that failed earlier detached the adapter and may have left the
server paused; a ``/resume`` that fails now fails the attach
(:class:`EngineUnavailable`; a 404: the node's vLLM runs without the dev-mode routes,
``in_place_reload`` off, :class:`SamplerEngineError`). The agent's watchdog is the
node-side guard against the same. While the agent's engine is down (it exited, or
its restart backs off: ``engine_exited`` in the agent's state), ``rejoin`` fails at
once and ``start`` waits for the agent's restart.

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
loader's ``reason``; ``fields`` keeps ``engine_touched``, ``release_error``,
``rolled_back`` and ``known_bad``); a load that failed because the engine failed
(``engine_error``, not the release's), an engine that is down, an agent that went
fatal or does not answer -> :class:`~yeto.rl.engine.sampler_engine.EngineUnavailable`.

The section takes the ``vllm-remote`` fields plus ``options.agent_url``,
``options.agent_secret_file``, ``options.agent_timeout_s`` (default 30: the
attach-while-downloading, rejoin and ready answers; a load waits up to
``server.request_timeout_s``), ``options.agent_state_timeout_s`` (5: the state
reads of ``served_version`` and the probes), ``options.agent_poll_s`` (5) and
``options.agent_state_ttl_s`` (1).
"""

from __future__ import annotations

import os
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

from .server import ServerConfig, is_non_delivery_data
from .vllm_remote import R3_LAYERS_FIX, VllmRemoteEngine, VllmRemoteOptions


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
    if kind == NOT_LOADED and doc.get("engine_error") and not doc.get("release_error"):
        return EngineUnavailable(f"{message} (the engine failed, not the release; the agent restarts it)",
                                 status=503)
    if kind == NOT_LOADED:
        fields = dict(doc.get("fields") or {})
        fields["engine_touched"] = bool(doc.get("engine_touched", True))
        for name in ("release_error", "rolled_back"):
            if name in doc:
                fields[name] = doc[name]
        return ReleaseNotLoaded(message, reason=str(doc.get("reason") or NOT_LOADED), fields=fields)
    if kind == FATAL or status == 0 or status >= 500:
        non_delivery = (kind != FATAL and is_non_delivery_data(answer)
                        and (status == 0 or status in (502, 503)))
        return EngineUnavailable(message, status=503 if kind == FATAL else status,
                                 non_delivery=non_delivery)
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


def agent_secret(options: "VllmAgentOptions", environ: Mapping[str, str] | None = None) -> str:
    """The shared secret of ``options``: the content of ``agent_secret_file`` or the
    value of the environment variable ``agent_secret_env`` (stripped; exactly one
    of the two). Never printed."""
    file, env_name = options.agent_secret_file, options.agent_secret_env
    if file and env_name:
        raise SamplerEngineError("vllm-agent: set one of options.agent_secret_file and options.agent_secret_env, "
                                 "not both")
    if not file and not env_name:
        raise SamplerEngineError("vllm-agent: set options.agent_secret_file (a file) or options.agent_secret_env "
                                 "(an environment variable) to the agent's shared secret")
    if env_name:
        value = (os.environ if environ is None else environ).get(str(env_name), "").strip()
        if not value:
            raise SamplerEngineError(f"vllm-agent: the environment variable {env_name} "
                                     "(options.agent_secret_env) is not set or empty")
        return value
    try:
        return Path(str(file)).expanduser().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise SamplerEngineError(f"vllm-agent: cannot read options.agent_secret_file {file}: "
                                 f"{error.strerror or error}") from None


@dataclass
class VllmAgentOptions(VllmRemoteOptions):
    agent_url: str | None = None  # the engine agent, e.g. http://127.0.0.1:32000 (the reverse tunnel's end)
    agent_secret_file: str | None = None  # the shared secret (the file's content, stripped)
    agent_secret_env: str | None = None  # or the environment variable that holds it (exactly one of the two)
    agent_timeout_s: float = 30.0
    agent_state_timeout_s: float = 5.0
    agent_poll_s: float = 5.0
    agent_state_ttl_s: float = 1.0


class AgentEngine(VllmRemoteEngine):
    """The adapter (module doc). ``http`` carries both planes (the agent requests
    with the secret header); ``secret``: the shared secret instead of reading
    ``options.agent_secret_file`` / ``options.agent_secret_env``."""

    ENGINE = "vllm"

    def __init__(self, config: ServerConfig, options: VllmAgentOptions | None = None, *,
                 secret: str | None = None, **kw: Any) -> None:
        options = options or VllmAgentOptions()
        if not options.agent_url or not str(options.agent_url).startswith(("http://", "https://")):
            raise SamplerEngineError(f"vllm-agent: options.agent_url must be the agent's http URL, "
                                     f"got {options.agent_url!r}")
        if secret is None:
            secret = agent_secret(options)
        if not secret:
            raise SamplerEngineError("vllm-agent: the agent secret is empty")
        for name in ("agent_timeout_s", "agent_state_timeout_s", "agent_poll_s"):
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
        self._state_generation = 0  # bumped by _forget_state: an older answer is not cached
        # what the agent answered serving after this adapter's last start / load / rejoin
        # (incarnation, seq, policy_hash, version); None: nothing ordered (module doc)
        self._expected: dict[str, Any] | None = None
        self.last_agent_state: dict[str, Any] | None = None
        self._r3_taken: tuple[int, int] | None = None  # the R3 counts of the first attach (module doc)

    # ------------------------------------------------------------------ control plane
    def agent_call(self, method: str, path: str, body: Any = None, *,
                   timeout_s: float | None = None) -> tuple[int, Any]:
        """One agent request; raises :class:`EngineUnavailable` when nothing answered
        and :class:`SamplerEngineError` when the agent refused the secret."""
        status, data = self.send(method, f"{self.agent_url}{path}", body,
                                 float(timeout_s or self.options.agent_timeout_s), {SECRET_HEADER: self._secret})
        if status == 0:
            raise EngineUnavailable(f"engine agent at {self.agent_url} {method} {path}: no answer: "
                                    f"{str(data)[:300]}", status=0, non_delivery=is_non_delivery_data(data))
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
            generation = self._state_generation
        status, data = self.agent_call("GET", "/agent/state", timeout_s=float(self.options.agent_state_timeout_s))
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} /agent/state")
        state = dict(data)
        with self._state_lock:
            if generation == self._state_generation:  # no start / load / attach answered meanwhile
                self._state, self._state_at = state, self._clock()
            self.last_agent_state = state
        return state

    def agent_stream_status(self, seq: int) -> dict[str, Any]:
        """The agent's ``GET /agent/stream_status?seq=N`` (direct-stream progress and fallback state)."""
        status, data = self.agent_call(
            "GET",
            f"/agent/stream_status?seq={int(seq)}",
            timeout_s=float(self.options.agent_state_timeout_s),
        )
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} /agent/stream_status")
        return dict(data)

    def _forget_state(self) -> None:
        with self._state_lock:
            self._state, self._state_at = None, None
            self._state_generation += 1

    def _ordered(self, state: Mapping[str, Any], record: Mapping[str, Any] | None, version: int, *,
                 what: str) -> dict[str, Any]:
        """What the agent's ``state`` (the answer of a start / load / rejoin) serves,
        checked; refused unless it is ``record`` (None: the start weights) at
        ``version``."""
        served = dict(state.get("served") or {})
        want: dict[str, Any] = {"version": int(version)}
        if record is not None:
            want.update(seq=int(record["seq"]), policy_hash=record.get("policy_hash"))
        if not state.get("checked") or any(served.get(key) != value for key, value in want.items()):
            raise SamplerEngineError(f"engine agent at {self.agent_url} serves {served or None} "
                                     f"({'checked' if state.get('checked') else 'unchecked'}) after the {what}, "
                                     f"not {want}")
        return {"incarnation": state.get("incarnation"), "seq": served.get("seq"),
                "policy_hash": served.get("policy_hash"), "version": int(version)}

    def _serves_ordered(self, state: Mapping[str, Any]) -> bool:
        expected = self._expected
        if expected is None or not state.get("checked") or state.get("incarnation") != expected["incarnation"]:
            return False
        served = state.get("served") or {}
        return all(served.get(key) == expected[key] for key in ("seq", "policy_hash", "version"))

    def served_version(self) -> int | None:
        """The version this adapter ordered while the agent serves exactly that,
        checked (module doc); None while detached, otherwise or not answering."""
        if self._process is None or self._expected is None:
            return None
        try:
            state = self.agent_state()
        except SamplerEngineError:
            return None
        return int(self._expected["version"]) if self._serves_ordered(state) else None

    def check_health(self, timeout_s: float | None = None) -> None:
        """vLLM ``/health`` answers 200 and the agent answers its state without going
        down (the pool's probe of an engine that is out: it then attaches it, which
        restarts an unchecked engine on the agent)."""
        super().check_health(timeout_s)
        state = self.agent_state(fresh=True)
        if state.get("fatal"):
            raise EngineUnavailable(f"engine agent at {self.agent_url} is going down: {state['fatal']}", status=503)

    def healthy(self) -> bool:
        """Attached, both answer, and the agent serves what this adapter ordered."""
        if self._process is None:
            return False
        try:
            self.check_health()
        except SamplerEngineError:
            return False
        return self._serves_ordered(self._state or {})

    # ------------------------------------------------------------------ lifecycle
    def start(self, release_dir: Any, version: int) -> LoadReport:
        """Have the agent serve ``release_dir`` (a release; None: its start weights) at
        ``version``, then attach to the vLLM server
        (:meth:`~.server.AttachedServer.attach_checked`)."""
        record = release_record(release_dir)
        began = self._clock()
        self._process, self._version, self._expected = None, None, None
        self._forget_state()
        try:
            self.preflight(Path(self.config.base_dir))  # this host's checks; the R3 counts it may not know
            answer = self._attach_agent(record, int(version), deadline=began + float(self.config.start_timeout_s))
            state = answer.get("state") or {}
            ordered = self._ordered(state, record, int(version), what="attach")
            r3 = self._take_r3_layers(state)
            detail: dict[str, Any] = {"agent": self.agent_url, **self.attach_checked()}
            if r3 is not None:
                detail["r3_layers"] = r3
            detail.update(self._resume_after_attach())
        except BaseException:
            self._process, self._version, self._expected = None, None, None  # detached: rejoin checks again
            raise
        self._expected = ordered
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
        if state.get("engine_exited"):
            raise EngineUnavailable(f"engine agent at {self.agent_url}: its engine is down "
                                    f"({str(state['engine_exited'])[:300]}; restart in "
                                    f"{state.get('heal_retry_in_s', 0)} s); the next probe tries again", status=0)
        timeout = float(self.options.agent_timeout_s)
        try:
            status, data = self.agent_call("POST", "/agent/attach", {"record": record, "version": int(version)},
                                           timeout_s=timeout)
        except EngineUnavailable as error:
            raise EngineUnavailable(f"engine agent at {self.agent_url} did not finish the attach within {timeout:g} s "
                                    f"(it goes on on the node; the next probe tries again): {error}",
                                    status=error.status, non_delivery=error.non_delivery) from None
        finally:
            self._forget_state()
        if status == 202:
            ready = (data or {}).get("ready") if isinstance(data, Mapping) else None
            why = ("its engine is down, the agent restarts it" if isinstance(ready, Mapping)
                   and ready.get("engine_exited") else "the agent still starts or the release still downloads")
            raise EngineUnavailable(f"engine agent at {self.agent_url}: {why} on the node ({ready}); "
                                    "the next probe tries again", status=0)
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} rejoin")
        ordered = self._ordered(data.get("state") or {}, record, int(version), what="rejoin")
        report = dict(data.get("report") or {})
        detail: dict[str, Any] = {"agent": self.agent_url, "agent_report": report or None,
                                  "rejoined": "serves it already" if not report else "the agent served it again"}
        previous = self._expected
        try:
            self._take_r3_layers(data.get("state") or {})  # another agent process may answer now
            if self._process is None or previous is None or previous.get("incarnation") != ordered["incarnation"]:
                # detached (a failed start: checked again, never skipped), or another agent
                # process (its vLLM restarted with it)
                detail.update(self.attach_checked())
            detail.update(self._resume_after_attach())
        except BaseException:
            self._process, self._version, self._expected = None, None, None
            raise
        self._expected = ordered
        self._version = int(version)
        return LoadReport(reload_mode=str(report.get("reload_mode") or RELOAD_IN_PLACE),
                          pause_s=self._clock() - began, detail=detail)

    def r3_layers_unknown(self, model_dir: Path) -> None:
        """Not known on this host: the agent's attach answer gives them (module doc)."""

    def check_this_host(self) -> None:
        """Nothing to refuse here: the R3 counts this host does not know come from the agent."""

    def _take_r3_layers(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """The R3 layer counts from this host and the agent's ``state`` (module doc),
        set on the adapter; None without R3."""
        if not self.options.return_routed_experts:
            return None
        base = Path(self.config.base_dir)
        here = dict(zip(("moe_layers", "dense_layers"), self.r3_layers_here(base)))
        reported = state.get("r3_layers")
        agent: dict[str, int] = {}
        for key, least in (("moe_layers", 1), ("dense_layers", 0)):
            value = reported.get(key) if isinstance(reported, Mapping) else None
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise SamplerEngineError(f"engine agent at {self.agent_url}: r3_layers.{key} is {value!r}, not an "
                                         f"integer >= {least}")
            agent[key] = value
        clash = {key: {"host": here[key], "agent": value} for key, value in agent.items()
                 if here[key] is not None and here[key] != value}
        if clash:
            raise SamplerEngineError(f"vllm-agent: the R3 layer counts of this host (options.moe_layers / "
                                     f"options.dense_layers, or {base}/config.json) and of the engine agent at "
                                     f"{self.agent_url} (the checkpoint its engine started on) differ: {clash}; the "
                                     "routed experts would be cut to another layout. Make options.moe_layers / "
                                     "options.dense_layers (or the config.json mounted here) match the model the "
                                     "engine nodes serve")
        moe = here["moe_layers"] if here["moe_layers"] is not None else agent.get("moe_layers")
        if moe is None:
            raise SamplerEngineError(f"vllm-agent: R3 needs the MoE layer count to shape the routed experts, and "
                                     f"neither this host nor the engine agent at {self.agent_url} gives it: "
                                     f"{base}/config.json gives none on this host (not readable here, or no MoE "
                                     "fields), options.moe_layers is not set, and the agent's state has no "
                                     "r3_layers (an agent of an older yeto, or "
                                     f"its engine runs without R3). {R3_LAYERS_FIX}; or run the engine agents from "
                                     "this yeto with the spec's engine section")
        dense = here["dense_layers"] if here["dense_layers"] is not None else agent.get("dense_layers", 0)
        counts = (int(moe), int(dense))
        if self._r3_taken is not None and counts != self._r3_taken:
            raise SamplerEngineError(f"vllm-agent: the engine agent at {self.agent_url} now gives the R3 layer counts "
                                     f"(moe_layers, dense_layers) {counts}, not {self._r3_taken} as at the last "
                                     "attach: the node serves another model")
        self._r3_taken = counts
        self._moe_layers, self._dense_layers = counts
        return {"moe_layers": int(moe), "dense_layers": int(dense),
                "from_agent": sorted(key for key in agent if here[key] is None)}

    def _resume_after_attach(self) -> dict[str, Any]:
        """``/resume`` once attached (module doc); a failure fails the attach."""
        status, data = self.send("POST", f"{self.config.url}/resume", None, float(self.CONTROL_TIMEOUT_S))
        if status == 404:
            raise SamplerEngineError(f"vllm at {self.config.url}: /resume after the attach answered 404: the node's "
                                     "vLLM has no dev-mode routes (server.in_place_reload off on the node); the "
                                     "engine agent needs in_place_reload: true")
        if status != 200:
            non_delivery = is_non_delivery_data(data) and (status == 0 or status in (502, 503))
            raise EngineUnavailable(f"vllm at {self.config.url}: /resume after the attach failed (the server may "
                                    f"be paused): {'no answer' if status == 0 else f'HTTP {status}'}: "
                                    f"{str(data)[:300]}", status=int(status), non_delivery=non_delivery)
        return {"resumed_after_attach": True}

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
                raise EngineUnavailable(f"engine agent at {self.agent_url}: the release still downloads (or the "
                                        f"agent still starts or restarts its engine) after "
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
        try:
            status, data = self.agent_call("POST", "/agent/load", {"record": record},
                                           timeout_s=float(self.config.request_timeout_s))
        finally:
            self._forget_state()
        if status != 200 or not isinstance(data, Mapping):
            raise release_error(data, status=status, what=f"engine agent at {self.agent_url} load")
        self._expected = self._ordered(data.get("state") or {}, record, int(version), what="load")
        self._version = int(version)
        report = dict(data.get("report") or {})
        return LoadReport(reload_mode=str(report.get("reload_mode") or RELOAD_IN_PLACE),
                          pause_s=self._clock() - began, detail={"agent": self.agent_url, **report})

    def reload_in_place(self, model_dir: Path, version: int) -> dict[str, Any]:
        raise SamplerEngineError("vllm-agent: the engine node's agent loads releases; the host never reloads "
                                 "the server itself")

