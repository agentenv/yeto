"""``vllm-remote``: a vLLM OpenAI-compatible server that runs elsewhere, behind
the ``SamplerEngine`` port. The adapter attaches to ``ServerConfig.url``
(:class:`~.server.AttachedServer`): it never starts, signals or kills the server;
the node's own lifecycle manager does (the session host of an agentic sampler
talks to its engines this way).

Everything on the wire is :class:`~.vllm_server.VllmServerEngine`'s:
``generate_tokens`` / ``generate`` / ``score`` (``POST /v1/completions``, R3 and
top-K decoding), ``GET /version`` recorded against ``pin_version`` and the in-place
reload (``/pause?mode=wait`` -> ``/collective_rpc`` -> ``/resume``). The section
takes the same ``server`` and ``options`` fields as ``vllm-server``; on this
adapter they describe the remote server (how it was started) rather than a
process to start, so ``python`` / ``extra_env`` / the start flags have no effect.

What differs from ``vllm-server``:

* paths: ``base_dir`` and every release directory are paths on the machine the
  server runs on (the reload RPC hands them to the server as they are). The plain
  ``reload_weights`` reload needs nothing on this host. The variants that plan the
  update from the release files here (``options.expert_reload``, a model preset's
  linear reload, tied word embeddings) also need the same path readable on this
  host (a shared mount); a release that is not is refused rather than reloaded the
  plain way, which would not serve the same weights. A model that ties its word
  embeddings and whose config is not readable here is taken as untied;
* checks that read this host (the release's ``config.json`` format check, the R3
  layer counts) run when the directory is readable here; otherwise the layer counts
  come from ``options.moe_layers`` / ``options.dense_layers``. With R3 and neither,
  the sampler's start refuses the engine before anything starts
  (:meth:`VllmRemoteEngine.check_this_host`; ``vllm-agent`` takes them from its
  engine agent instead). The card checks and the
  in-place reload memory guard read the cards of the engine's node, which this host
  cannot see: the card checks are skipped and the guard runs without a reading
  (it then lets the reload go as before) unless ``card_memory`` is given;
* ``start`` checks ``GET /v1/models``: ``served_model_name`` must be listed and the
  model's ``max_model_len``, when reported, must be at least ``server.max_model_len``;
* ``server.in_place_reload`` must be on: an attached server follows releases by
  in-place reloads only, and a reload path that would restart fails instead;
* a restart of the server behind the adapter's back is caught by the health check
  (:meth:`~.server.AttachedServer.check_health`) from ``GET /metrics``: the
  ``process_start_time_seconds`` of the Prometheus process collector when the
  server exports it (vLLM's multiprocess metrics mode may not), else the sum of
  ``vllm:prompt_tokens_total``, a counter that only grows while one server process
  lives (a restarted server starts it again from 0). The start report says which
  (``restart_detection``): ``process_start_time``; ``counter-weak`` (a restart is
  missed when the new process counts more prompt tokens before the next health
  check than the old one had, likely right after an attach); ``unavailable`` (read
  again at every health check). Between the restart and the next health check the
  server answers with its start weights;
* what the server serves (``_serving``: ``base_dir``, a release, or unknown) is what
  every reload is planned from. It is unknown at the first attach of a new adapter
  (the server may still serve a release of an earlier run) unless
  ``options.first_attach_serves_base`` gives the operator's word that it was started
  fresh on ``base_dir``, and after a reload that failed once it had sent a
  weight-writing RPC. Unknown is cleared only by a reload that succeeds and
  reloads every tensor: ``reload_weights`` (and the tied reload) do; the expert
  overlay and linear reloads patch only some, so they are refused while it is
  unknown. Attach-only engines with expert / linear reload therefore need a server
  started fresh on ``base_dir`` (``options.first_attach_serves_base``) or the engine
  agent (``vllm-agent``);
* attaching again (after a detach): the identity read now is compared with the one
  recorded at the last attach / load (the record moves to the current identity on
  every attach). The same ``process_start_time``: it still serves what it served;
  restarted (another start time, or the counter went down): ``base_dir``; cannot
  tell (no start time): unknown. An engine the pool took out without a detach comes
  back through :meth:`~.server.AttachedServer.rejoin` without attaching again;
* the adapter is a pool member (``pool_member``): an
  :class:`~yeto.rl.engine.engine_pool.EnginePool` can route around it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yeto.rl.engine.sampler_engine import SamplerEngineError

from .server import AttachedServer, ServerConfig
from .sglang_server import dense_layer_count, moe_layer_count
from . import vllm_expert_reload, vllm_linear_reload, vllm_tied_reload
from .vllm_server import VllmOptions, VllmServerEngine


@dataclass
class VllmRemoteOptions(VllmOptions):
    # the leading dense layers of the served model (the all-zero rows of the R3 array);
    # None: read first_k_dense_replace from config.json when it is readable here, else 0
    dense_layers: int | None = None
    # timeout of the abort / resume control calls (AttachedServer.CONTROL_TIMEOUT_S)
    control_timeout_s: float = 30.0
    # the operator's word that the server was started fresh on base_dir and nothing has
    # reloaded it before this adapter's first attach (module doc); False: unknown then
    first_attach_serves_base: bool = False


UNKNOWN = "unknown"  # VllmRemoteEngine._serving after a reload that failed part way
R3_LAYERS_FIX = ("Mount the model's config.json on this host under the same path, or set engine.options.moe_layers "
                 "(and options.dense_layers, the leading dense layers)")
# the collective RPCs that write weights (a reload that fails after one leaves them unknown)
WRITE_METHODS = frozenset({"reload_weights", vllm_expert_reload.RELOAD_METHOD, vllm_linear_reload.RELOAD_METHOD,
                           vllm_tied_reload.SYNC_METHOD})
START_TIME_METRIC = "process_start_time_seconds"
COUNTER_METRIC = "vllm:prompt_tokens_total"
_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def metrics_identity(text: str) -> dict[str, float | None] | None:
    """``{"start_time", "counter"}`` from Prometheus text (module doc); None when
    neither metric is there."""
    start, counter = None, None
    for line in text.splitlines():
        match = _SAMPLE.match(line)
        if match is None:
            continue
        name, value = match.group(1), match.group(3)
        try:
            number = float(value)
        except ValueError:
            continue
        if name == START_TIME_METRIC and start is None:
            start = number
        elif name == COUNTER_METRIC:
            counter = (counter or 0.0) + number
    if start is None and counter is None:
        return None
    return {"start_time": start, "counter": counter}


def _visible(model_dir: Path) -> bool:
    return (Path(model_dir) / "config.json").is_file()


class VllmRemoteEngine(AttachedServer, VllmServerEngine):
    ENGINE = "vllm"
    pool_member = True  # EnginePool may route around it (module doc)

    def __init__(self, config: ServerConfig, options: VllmRemoteOptions | None = None, **kw: Any) -> None:
        options = options or VllmRemoteOptions()
        if not config.in_place_reload:
            raise SamplerEngineError("vllm-remote: set server.in_place_reload true; an attached server follows "
                                     "releases by in-place reloads only (it cannot be restarted from here)")
        if options.dense_layers is not None and (isinstance(options.dense_layers, bool)
                                                 or not isinstance(options.dense_layers, int)
                                                 or options.dense_layers < 0):
            raise SamplerEngineError(f"vllm-remote: options.dense_layers must be an integer >= 0 or None, "
                                     f"got {options.dense_layers!r}")
        if not float(options.control_timeout_s) > 0:
            raise SamplerEngineError(f"vllm-remote: options.control_timeout_s must be > 0, "
                                     f"got {options.control_timeout_s!r}")
        super().__init__(config, options, **kw)
        if options.dense_layers is not None:
            self._dense_layers = int(options.dense_layers)
        self.CONTROL_TIMEOUT_S = float(options.control_timeout_s)
        # what the server is known to serve beyond base_dir: None (base_dir), a release
        # directory, or UNKNOWN (a reload failed part way); and the server identity then
        self._serving: Path | str | None = UNKNOWN
        self._serving_identity: dict[str, float | None] | None = None
        self._full_reload = False  # the next reload must reload every tensor (module doc)
        self._attached_before = False

    # ------------------------------------------------------------------ start
    def preflight(self, model_dir: Path) -> None:
        """The checks that read this host, where they can (module doc)."""
        model_dir = Path(model_dir)
        visible = _visible(model_dir)
        if visible:
            self.check_format(model_dir)
        if not self.options.return_routed_experts:
            return
        moe, dense = self.r3_layers_here(model_dir)
        if dense is not None:
            self._dense_layers = dense
        if moe is not None:
            self._moe_layers = moe
        if self._moe_layers is None:
            self.r3_layers_unknown(model_dir)

    def r3_layers_here(self, model_dir: Path) -> tuple[int | None, int | None]:
        """``(moe_layers, dense_layers)`` of R3 as this host knows them:
        ``options.moe_layers`` / ``options.dense_layers`` first, else
        ``model_dir/config.json`` when it is readable here; None for a count this
        host does not know."""
        visible = _visible(Path(model_dir))
        moe = self.options.moe_layers
        if moe is None and visible:
            moe = moe_layer_count(Path(model_dir))
        dense = self.options.dense_layers
        if dense is None and visible:
            dense = dense_layer_count(Path(model_dir))
        return moe, dense

    def r3_layers_unknown(self, model_dir: Path) -> None:
        """R3 is on and this host does not know the MoE layer count: refused (module doc)."""
        raise SamplerEngineError(f"vllm-remote: {model_dir}/config.json is not readable on this host and "
                                 f"options.moe_layers is not set; R3 needs the MoE layer count to shape the "
                                 f"routed experts. {R3_LAYERS_FIX}")

    def check_this_host(self) -> None:
        """The sampler's start check of this host, before anything starts: with R3 the
        MoE layer count must be known here (``options.moe_layers``, or
        ``base_dir/config.json`` readable here), else the start is refused now
        instead of at the server's attach."""
        base = Path(self.config.base_dir)
        if self.options.return_routed_experts and self.r3_layers_here(base)[0] is None:
            self.r3_layers_unknown(base)

    def verify_attached(self) -> dict[str, Any]:
        """``GET /v1/models`` lists ``served_model_name`` with a context of at least
        ``server.max_model_len`` (when the server reports one)."""
        data = self.call("GET", "/v1/models")
        models = [m for m in (data or {}).get("data") or [] if isinstance(m, dict)]
        names = [str(m.get("id")) for m in models]
        want = self.options.served_model_name
        if want not in names:
            raise SamplerEngineError(f"vllm-remote at {self.config.url} serves {names}, not "
                                     f"{want!r} (options.served_model_name)")
        model = models[names.index(want)]
        served_len = model.get("max_model_len")
        if served_len is not None and int(served_len) < int(self.config.max_model_len):
            raise SamplerEngineError(f"vllm-remote at {self.config.url}: {want!r} serves max_model_len {served_len}, "
                                     f"below server.max_model_len {self.config.max_model_len}")
        self.attached_info = {"url": self.config.url, "model": want, "root": model.get("root"),
                              "max_model_len": served_len}
        return {"attached_model": dict(self.attached_info)}

    def server_identity(self) -> dict[str, float | None] | None:
        """From ``GET /metrics`` (module doc); None when the server does not answer it."""
        headers = self.request_headers()
        url = f"{self.config.url}/metrics"
        status, text = (self._http_text(url, self.HEALTH_TIMEOUT_S, headers=headers) if headers
                        else self._http_text(url, self.HEALTH_TIMEOUT_S))
        if status != 200:
            return None
        return metrics_identity(text)

    def after_attach(self) -> dict[str, Any]:
        """What the server serves now (module doc: attaching again) and the served
        word-embedding layout (the tied extension) of its base, read before a release
        is reloaded onto it."""
        base = Path(self.config.base_dir)
        known, now = self._serving_identity, self._server_identity
        first, self._attached_before = not self._attached_before, True
        if first and self.options.first_attach_serves_base:
            self._serving, basis = None, "first attach: base_dir (options.first_attach_serves_base)"
        elif self._serving == UNKNOWN:  # only a successful full reload clears it, no identity reading
            basis = ("first attach: unknown weights, full reload" if first
                     else "unknown weights (a reload failed part way): full reload")
        elif known and now and known.get("start_time") is not None and known.get("start_time") == now.get("start_time"):
            basis = f"same process: still serves {self._serving or base}"
        elif known and now and self.restarted(known, now):
            self._serving, basis = None, "restarted: base_dir"
        else:
            self._serving, basis = UNKNOWN, "cannot tell whether the server restarted: unknown weights, full reload"
        self._serving_identity = dict(now) if now else None  # every attach: the identity it serves this under
        self._full_reload = self._serving == UNKNOWN
        self._served_dir = None if self._full_reload else Path(self._serving or base)
        self._log_tie(base)
        return {"attached_serves": basis}

    def attached_serves(self) -> Path | None:
        return None if self._full_reload else self._served_dir

    def reload_failed(self) -> None:
        self._serving, self._served_dir, self._full_reload = UNKNOWN, None, True
        self._serving_identity = dict(self._server_identity) if self._server_identity else None

    def currently_serves(self) -> Path | None:
        return self.attached_serves()

    def writes_weights(self, path: str, body: Any) -> bool:
        """Only the RPCs that write weights (not e.g. the memory guard's cache release
        or the tied state read)."""
        return path in self.WEIGHT_PATHS and isinstance(body, dict) and body.get("method") in WRITE_METHODS

    def _remember(self, model_dir: Path) -> None:
        base = Path(self.config.base_dir)
        self._serving = None if Path(model_dir) == base else Path(model_dir)
        self._serving_identity = dict(self._server_identity) if self._server_identity else None
        self._served_dir = Path(model_dir)
        self._full_reload = False

    def start(self, release_dir: Path | None, version: int):
        if self._loading:  # a reload path asked for a restart: refused before any state changes
            return AttachedServer.start(self, release_dir, version)
        self._tied_layout = None
        report = AttachedServer.start(self, release_dir, version)
        self._remember(Path(release_dir) if release_dir is not None else Path(self.config.base_dir))
        return report

    def load(self, release_dir: Path, version: int):
        report = AttachedServer.load(self, release_dir, version)
        self._remember(Path(release_dir))
        return report

    # ------------------------------------------------------------------ reload
    def reload_in_place(self, model_dir: Path, version: int) -> dict[str, Any]:
        """The adapter's in-place reload; the variants that plan from the release
        files need ``model_dir`` readable on this host too, and a full reload is
        refused for the variants that patch only some tensors (module doc)."""
        if self._full_reload and (self.options.expert_reload or self._linear_reload()):
            variant = "options.expert_reload" if self.options.expert_reload else "the model preset's linear reload"
            raise SamplerEngineError(f"vllm-remote at {self.config.url}: the weights the server serves are unknown "
                                     f"(first attach, a restart it cannot tell, or a reload that failed part way), "
                                     f"and {variant} only patches the tensors a release changes. Attach-only engines "
                                     "with expert/linear reload need a server freshly started on base_dir "
                                     "(options.first_attach_serves_base), or the engine agent (vllm-agent)")
        if self._tied_layout is None and vllm_tied_reload.config_ties(model_dir) \
                and not _visible(Path(self.config.base_dir)):
            raise SamplerEngineError(f"vllm-remote: {model_dir} ties its word embeddings, but "
                                     f"{self.config.base_dir}/config.json is not readable on this host, so the "
                                     "served embedding layout was not read at attach; mount the base checkpoint "
                                     "here under the same path")
        if not _visible(model_dir):
            variant = ("options.expert_reload" if self.options.expert_reload
                       else "the model preset's linear reload" if self._linear_reload()
                       else "the tied-embeddings reload" if self._tied_layout is not None else None)
            if variant is not None:
                raise SamplerEngineError(f"vllm-remote: {variant} plans the update from the release files, and "
                                         f"{model_dir} is not readable on this host; mount the release here under "
                                         "the same path")
        return super().reload_in_place(model_dir, version)

    def _free_bytes(self) -> int | None:
        """No reading unless ``card_memory`` was given: the cards are on the engine's node."""
        if self._card_memory is None:
            return None
        return super()._free_bytes()
