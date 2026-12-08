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
  come from ``options.moe_layers`` / ``options.dense_layers``. The card checks and the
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
  lives (a restarted server starts it again from 0). Between the restart and the
  next health check the server answers with its start weights;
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
from .vllm_server import VllmOptions, VllmServerEngine


@dataclass
class VllmRemoteOptions(VllmOptions):
    # the leading dense layers of the served model (the all-zero rows of the R3 array);
    # None: read first_k_dense_replace from config.json when it is readable here, else 0
    dense_layers: int | None = None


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
        super().__init__(config, options, **kw)
        if options.dense_layers is not None:
            self._dense_layers = int(options.dense_layers)

    # ------------------------------------------------------------------ start
    def preflight(self, model_dir: Path) -> None:
        """The checks that read this host, where they can (module doc)."""
        model_dir = Path(model_dir)
        visible = _visible(model_dir)
        if visible:
            self.check_format(model_dir)
        if not self.options.return_routed_experts:
            return
        if visible:
            if self.options.dense_layers is None:
                self._dense_layers = dense_layer_count(model_dir)
            if self.options.moe_layers is None:
                self._moe_layers = moe_layer_count(model_dir) or self._moe_layers
        if self._moe_layers is None:
            raise SamplerEngineError(f"vllm-remote: {model_dir}/config.json is not readable on this host and "
                                     "options.moe_layers is not set; R3 needs the MoE layer count to shape the "
                                     "routed experts")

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
        status, text = self._http_text(f"{self.config.url}/metrics", self.HEALTH_TIMEOUT_S)
        if status != 200:
            return None
        return metrics_identity(text)

    def after_attach(self) -> dict[str, Any]:
        """The served word-embedding layout (the tied extension) of the base the server
        started on, read before a release is reloaded onto it."""
        self._served_dir = Path(self.config.base_dir)
        self._log_tie(self._served_dir)
        return {}

    def start(self, release_dir: Path | None, version: int):
        if self._loading:  # a reload path asked for a restart: refused before any state changes
            return AttachedServer.start(self, release_dir, version)
        self._tied_layout = None
        self._served_dir = None  # an attached server serves base_dir until reloaded
        report = AttachedServer.start(self, release_dir, version)
        self._served_dir = Path(release_dir) if release_dir is not None else Path(self.config.base_dir)
        return report

    # ------------------------------------------------------------------ reload
    def reload_in_place(self, model_dir: Path, version: int) -> dict[str, Any]:
        """The adapter's in-place reload; the variants that plan from the release
        files need ``model_dir`` readable on this host too (module doc)."""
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
