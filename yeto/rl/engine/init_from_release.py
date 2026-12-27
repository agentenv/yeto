"""Start a trainer from a policy release of its own store (``--rl-init-from-release``).

A trainer relaunched over a store that holds releases continues the *numbering* at
the highest release vK (``merged_release.ResumedReleases``), but without a round
cut its weights are the base checkpoint's. A round cut of a full-parameter
Kimi-K3.1 trainer holds the bf16 copy, the fp32 master and both Adam moments of
every trained expert (about 5 TB), so runs go without one. This entry makes the
cheap restart: the trainer loads release vK's weights instead of the base and
starts its optimizer fresh, so the numbering it continues at names the weights it
holds.

The release is the store's highest version (a lower one is refused: vK would then
name weights the trainer does not hold, and its next release would follow weights
other than vK). Every node of the island runs :func:`prepare` before its Ray
starts (``python -m yeto.rl.engine.init_from_release``): it downloads the release
with the store's object API (``PolicyReleaseStore.resolve``: the files in
parallel, sizes checked), checks the files against the digests the record
carries (:func:`resolve_checked`: ``file_sha256`` of a full release in a delta
chain, ``sha256`` of a LoRA release; ``YETO_VERIFY`` full / fast / off, as a
sampler before it loads; a delta release's rebuilt files were checked against
the record while they were rebuilt and are not hashed again) and lays it over
the base checkpoint
(``release_overlay.overlay_release`` into :data:`MODEL_SUBDIR` for a partial-experts
release; a full release is used as it is) and writes :data:`RECORD` (the release
record) beside it; the island entry takes that model directory (:func:`island_model_path`) and the
release wiring checks that the resumed numbering starts at that very release
(:func:`check_resumed`).

A LoRA release (``weights: lora``, an adapter directory) is not a model: the base
checkpoint stays the trainer's model and the release's adapter is loaded on top
(:func:`island_model_path` keeps the base, :func:`init_adapter_dir` names the
adapter; the Miles island passes it as ``--lora-adapter-path``).

Pipeline stages (``--layers``): a trainer node loads only the decoder layers of
the pipeline stages its GPUs run, so it downloads only the release files that hold
a tensor of those layers, plus every file outside them (config, index, a tensor
outside the decoder layers) (:func:`stage_files`; layers at or above the decoder's
count, e.g. an MTP layer, go with the last stage). ``--layers a:b`` names the
layers ``a`` .. ``b - 1``; ``--layers node`` derives them on the node from the same
split as the base weights' stage copy (``ssh_weights.node_stages``: the trainer's
ranks are the island's GPUs ordered by node address, ``SKYPILOT_NODE_IPS`` /
``SKYPILOT_NODE_RANK``; Megatron's uneven split from ``YETO_MILES_TRAIN_EXTRA_ARGV``),
given ``--pipeline-parallel`` and ``--cards-per-node``. The overlay still lists every
released tensor; those of other stages point at files this node does not hold, as
the base files of other stages are absent after a stage copy. A delta release is
rebuilt whole (its chain needs every file), and a store mount has every file already.

Not restored: the optimizer state (fp32 master rebuilt from the loaded bf16
weights, Adam moments and step from zero), the LR schedule position and the RNG.
The reference model (``--ref-load``) is the release as well.

The loaded weights are checked at the trainer's first publication, before it trains
(:func:`check_loaded_release`, event ``rl_trainer_init_from_release``): their policy
hash must equal the release's when both were hashed the same way and the release
loads back bit-exactly (a bf16 export); otherwise the trainer refuses to start
(``--rl-init-from-release-hash-check warn``: it warns and trains on). A lossy release
(Kimi-K3.1's MXFP4 experts) or one of an earlier yeto is not compared: the event
carries both hashes and the reason.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from yeto.exact_argparse import ExactArgumentParser
from .full_parameter_identity import LOSSLESS_EXPORT, POLICY_DIGEST_KEY, POLICY_HASH_SCHEME
from .policy_release import (
    FULL,
    LORA,
    PolicyRelease,
    PolicyReleaseError,
    PolicyReleaseStore,
    check_release_files,
    part_of,
    trained_releases,
)
from .release_delta import ReleaseDeltaError
from .release_overlay import INDEX_FILE, is_partial_release, overlay_release

RECORD = "INIT_RELEASE.json"
# ``--if-released`` found no trained release: the island starts from the base checkpoint
# (--rl-round-cuts off, the run's first launch). Without RECORD or this marker the
# island refuses to start (the node did not prepare).
NO_RELEASE = "NO_RELEASE.json"
MODEL_SUBDIR = "model"  # the overlay, beside the record
LATEST_SELECTOR = "latest"
_NAME = re.compile(r"r(\d+)-v(\d+)")


# under --out: the last error of a failed prepare, one line (the run script's failure
# line quotes it, so the reason reaches the launcher's output); removed on a new start
FAILURE_FILE = ".init-release-failed"
FAILURE_REASON_MAX = 500  # characters of the reason line kept (the launcher prints it)

# a reason reaches the launcher's output and logs: no credentials in it
_URL_QUERY = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^\s?#'\"]*)\?[^\s'\"]*", re.I)
_URL_USERINFO = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/\s@'\"]+@", re.I)
_SECRET_PAIR = re.compile(r"((?:secret|token|password|passwd|credential|signature|authorization|"
                          r"access[_-]?key|api[_-]?key)[a-z0-9_-]{0,40}['\"]?\s*[:=]\s*['\"]?)(?!\d+\b)[^\s'\",;&]+", re.I)
# bounded suffix: an unbounded one backtracks quadratically on long keyword-dense words;
# an all-digit value (``max_tokens=8192``) is a count, kept for diagnosis
_AUTH_SCHEME = re.compile(r"\b(bearer|authorization['\"]?\s*[:=]\s*['\"]?[a-z]+)\s+[a-z0-9._~+/=-]{8,}", re.I)
_PEM_BLOCK = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)
_SECRET_ENV = re.compile(r"SECRET|TOKEN|PASSWORD|KEY|CREDENTIAL", re.I)


def redact_text(text: str, environ: Mapping[str, str] | None = None) -> str:
    """``text`` without credentials (secret env values, URL queries such as presigned
    signatures, URL userinfo, ``key=value`` secrets); lines and length kept otherwise."""
    env = os.environ if environ is None else environ
    for name, value in env.items():
        if value and len(value) >= 8 and _SECRET_ENV.search(name):
            text = text.replace(value, "<redacted>")
    text = _URL_QUERY.sub(r"\1?<redacted>", text)
    text = _URL_USERINFO.sub(r"\1<redacted>@", text)
    text = _PEM_BLOCK.sub("<redacted private key>", text)
    text = _AUTH_SCHEME.sub(r"\1 <redacted>", text)
    return _SECRET_PAIR.sub(r"\1<redacted>", text)


def redact_reason(text: str, environ: Mapping[str, str] | None = None) -> str:
    """:func:`redact_text` of ``text`` as one line, at most :data:`FAILURE_REASON_MAX`
    characters."""
    text = " ".join(redact_text(text, environ).split())
    return text if len(text) <= FAILURE_REASON_MAX else text[:FAILURE_REASON_MAX - 3] + "..."


_URL_TAIL = re.compile(r"\b([a-z][a-z0-9+.-]*://)([^/\s'\"?#]+)[^\s'\"]*", re.I)
DETAIL_MAX = 200  # characters of an error detail an event carries


def redact_detail(text: Any, environ: Mapping[str, str] | None = None, *, limit: int = DETAIL_MAX) -> str:
    """An exception message short enough for an event: :func:`redact_text`, every URL cut
    to its scheme and host (no userinfo, path or query: a path can hold a token), one
    line, at most ``limit`` characters."""
    text = redact_text(str(text or ""), environ)
    text = _URL_TAIL.sub(lambda m: m.group(1) + m.group(2).rpartition("@")[2], text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


LOG_TAIL_MAX = 4000  # characters of a log tail an event carries


def redact_log_tail(text: Any, environ: Mapping[str, str] | None = None, *,
                    limit: int = LOG_TAIL_MAX) -> tuple[str, bool]:
    """``(tail, truncated)``: the last ``limit`` characters of ``text`` without credentials.

    :func:`redact_text` plus the URL cut of :func:`redact_detail` (scheme and host only:
    a path or query can hold a token), but the lines are kept -- this is a log excerpt,
    not a one-line reason. The *end* is what is kept (the failure is there); ``truncated``
    says the front was dropped, and the returned text then starts with ``...``."""
    text = redact_text(str(text or ""), environ)
    text = _URL_TAIL.sub(lambda m: m.group(1) + m.group(2).rpartition("@")[2], text)
    if len(text) <= limit:
        return text, False
    return "..." + text[-max(0, limit - 3):], True


class InitFromReleaseError(ValueError):
    pass


def select_release(records: Iterable[PolicyRelease], selector: str) -> PolicyRelease:
    """The release to start from: the trained release (not derived) with the highest
    version, of the highest seq among those. ``selector``: ``latest``, or that
    release's ``r<seq>-v<version>`` / version number (checked against it)."""
    trained = trained_releases(records)
    if not trained:
        raise InitFromReleaseError("the store holds no trained release to start from")
    top = max(trained, key=lambda r: (int(r.version), int(r.seq)))
    selector = str(selector).strip()
    if selector == LATEST_SELECTOR:
        return top
    match = _NAME.fullmatch(selector)
    if match:
        wanted = next((r for r in trained if (int(r.seq), int(r.version)) == tuple(map(int, match.groups()))), None)
    elif selector.isdigit():
        wanted = max((r for r in trained if int(r.version) == int(selector)), key=lambda r: int(r.seq), default=None)
    else:
        raise InitFromReleaseError(f"release selector {selector!r}: 'latest', 'r<seq>-v<version>' or a version")
    if wanted is None:
        raise InitFromReleaseError(f"the store holds no release {selector}")
    if wanted.path != top.path:
        raise InitFromReleaseError(
            f"release {wanted.path} is not the store's highest version ({top.path}): the trainer "
            f"continues its numbering at v{top.version}, which would then name weights it does not hold")
    return wanted


def check_selection(release: PolicyRelease, expected_selection_sha256: str | None) -> None:
    """A partial-experts release must carry the running expert selection."""
    if not is_partial_release(release.manifest):
        return
    actual = (release.manifest or {}).get("expert_selection_sha256")
    if expected_selection_sha256 is None:
        raise InitFromReleaseError(f"{release.path} is a partial-experts release: the trainer needs "
                                   "--rl-expert-selection")
    if actual != expected_selection_sha256:
        raise InitFromReleaseError(f"{release.path} was trained with expert selection {actual}, "
                                   f"the trainer runs {expected_selection_sha256}")


def resolve_checked(releases: PolicyReleaseStore, release: PolicyRelease, *,
                    verify: str | None = None, only: Iterable[str] | None = None) -> Path:
    """``releases.resolve(release)``, its weight files checked against the record's
    digests (``check_release_files``; ``verify``: ``YETO_VERIFY`` full / fast /
    off, None reads the environment). A delta release is not hashed again: its
    rebuild checked every file against the record (``ReleaseDeltaError``
    otherwise). A downloaded copy that fails is downloaded once more from the
    store (an earlier, damaged download on this node's disk); raises
    :class:`InitFromReleaseError` when the files still differ. ``only``: these files
    of the release (a pipeline stage's, :func:`stage_files`), checked alone."""
    if release.delta is not None or releases.store.objects is None:
        only = None  # rebuilt whole / every file is in the mount
    weights = Path(releases.resolve(release, only=only))
    if release.delta is not None:
        return weights
    checked = release if only is None else part_of(release, only)
    try:
        check_release_files(checked, weights, mode=verify)
        return weights
    except (PolicyReleaseError, ReleaseDeltaError) as error:
        if releases.store.objects is None:  # the store's own files: nothing to fetch again
            raise _mismatch(release, error) from error
    weights = Path(releases.resolve(release, from_store=True, only=only))
    try:
        check_release_files(checked, weights, mode=verify)
    except (PolicyReleaseError, ReleaseDeltaError) as error:
        raise _mismatch(release, error, downloads=2) from error
    return weights


def _mismatch(release: PolicyRelease, error: BaseException, *, downloads: int = 1) -> InitFromReleaseError:
    again = " (also after a fresh download from the store)" if downloads > 1 else ""
    return InitFromReleaseError(
        f"release {release.path}: the weight files differ from the digests in its record{again}: "
        f"{error}; the trainer does not start from them")


def prepare(releases: PolicyReleaseStore, selector: str, base_dir: str | os.PathLike[str],
            out_dir: str | os.PathLike[str], *, expected_selection_sha256: str | None = None,
            verify: str | None = None, layers: "LayerChoice | None" = None) -> dict[str, Any]:
    """Download the selected release, check its files (:func:`resolve_checked`,
    ``verify``) and make ``out_dir`` the trainer's model directory (module doc).
    ``layers``: download only the files of these decoder layers (module doc,
    pipeline stages). Returns the record written to ``out_dir/RECORD``; a
    preparation that fails leaves no record (nor the overlay of an earlier one)."""
    release = select_release(releases.records(), selector)
    check_selection(release, expected_selection_sha256)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD).unlink(missing_ok=True)  # before any download: a failure leaves none
    _remove_model_dir(out)
    only = None
    if layers is not None and is_partial_release(release.manifest) and release.delta is None \
            and releases.store.objects is not None:
        only = stage_files(releases, release, layers.resolve(base_dir))
        print(f"[yeto-init-release] layers {layers.describe()}: {len(only)} of "
              f"{len(release.files or {})} release files", flush=True)
    weights = resolve_checked(releases, release, verify=verify, only=only)
    if is_partial_release(release.manifest):
        # the record stays outside the model directory: the trainer's exports copy
        # its non-weight files into every release
        directory = _replace_model_dir(out, lambda tmp: overlay_release(base_dir, weights, tmp))
    else:
        directory = Path(weights)  # an earlier overlay was removed above
    record = {"path": release.path, "seq": int(release.seq), "version": int(release.version),
              "policy_hash": release.policy_hash, "model_dir": str(directory),
              "weights": str(release.weights or FULL),
              "base_dir": str(Path(base_dir)), "partial": is_partial_release(release.manifest),
              "expert_selection_sha256": (release.manifest or {}).get("expert_selection_sha256"),
              # how the trainer that released it hashed it (check_loaded_release); None: undeclared
              POLICY_DIGEST_KEY: (release.manifest or {}).get(POLICY_DIGEST_KEY)}
    if only is not None:
        record["files"] = sorted(only)
    (out / RECORD).write_text(json.dumps(record, indent=1, sort_keys=True))
    return record


_TMP_PREFIX = f".{MODEL_SUBDIR}.tmp-"
_OLD_PREFIX = f".{MODEL_SUBDIR}.old-"


def _remove_model_dir(out: Path) -> None:
    """Remove the overlay :data:`MODEL_SUBDIR` of an earlier preparation and any
    leftover of an interrupted one (the node's disk may outlive a launch)."""
    for child in out.iterdir() if out.is_dir() else ():
        if child.name == MODEL_SUBDIR or child.name.startswith((_TMP_PREFIX, _OLD_PREFIX)):
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)  # holds symlinks to the base and the release: not followed


def _replace_model_dir(out: Path, build: Callable[[Path], Any]) -> Path:
    """Build the overlay in a temporary directory beside :data:`MODEL_SUBDIR`, then
    rename it into place: a reader never sees a half-written or an earlier overlay
    under that name."""
    _remove_model_dir(out)
    tmp = out / f"{_TMP_PREFIX}{os.getpid()}"
    build(tmp)
    final = out / MODEL_SUBDIR
    if final.exists():  # a concurrent writer; move it aside, then swap
        old = out / f"{_OLD_PREFIX}{os.getpid()}"
        final.rename(old)
        shutil.rmtree(old)
    tmp.rename(final)
    return final


def prepare_if_released(releases: PolicyReleaseStore, base_dir: str | os.PathLike[str] | Callable[[], str],
                        out_dir: str | os.PathLike[str], *,
                        expected_selection_sha256: str | None = None,
                        verify: str | None = None, layers: "LayerChoice | None" = None) -> dict[str, Any] | None:
    """``--rl-round-cuts off`` without ``--rl-init-from-release``: prepare the newest
    release when the store holds a trained one (a relaunch: :func:`prepare` with
    ``latest``), else write :data:`NO_RELEASE` (the run's first start, from the base).
    ``base_dir`` may be a callable (resolved only when a release is laid over it).
    A record and overlay of an earlier preparation in ``out_dir`` are removed first
    (a node's disk may outlive a launch). Returns the release record, or None."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (RECORD, NO_RELEASE):
        (out / name).unlink(missing_ok=True)
    _remove_model_dir(out)
    if not trained_releases(releases.records()):
        (out / NO_RELEASE).write_text(json.dumps({"selector": LATEST_SELECTOR, "release": None}))
        print("[yeto-init-release] --rl-round-cuts off: the store holds no policy release yet; "
              "the trainer starts from the base checkpoint", flush=True)
        return None
    print("[yeto-init-release] --rl-round-cuts off: the store holds policy releases; adding "
          "--rl-init-from-release latest (the newest release's weights, a fresh optimizer)", flush=True)
    base = base_dir() if callable(base_dir) else base_dir
    return prepare(releases, LATEST_SELECTOR, base, out, expected_selection_sha256=expected_selection_sha256,
                   verify=verify, layers=layers)


# ---------------------------------------------------------------- pipeline stages
class LayerChoice:
    """The decoder layers a node loads (module doc, pipeline stages): an explicit
    ``a:b`` range, or ``node`` (derived on the node from its rank in the island)."""

    def __init__(self, text: str, *, pipeline_parallel: int | None = None, cards_per_node: int | None = None,
                 environ: Mapping[str, str] | None = None) -> None:
        self.text = str(text).strip()
        self.pipeline_parallel = pipeline_parallel
        self.cards_per_node = cards_per_node
        self.environ = os.environ if environ is None else environ
        self._range: range | None = None
        self.stages: tuple[int, ...] | None = None
        if self.text != NODE_LAYERS:
            start, sep, stop = self.text.partition(":")
            if not sep or not start.strip().isdigit() or not stop.strip().isdigit() or int(stop) <= int(start):
                raise InitFromReleaseError(f"--layers {self.text!r}: expected a:b (layers a .. b-1) or 'node'")
            self._range = range(int(start), int(stop))
        elif not pipeline_parallel or not cards_per_node:
            raise InitFromReleaseError("--layers node needs --pipeline-parallel and --cards-per-node")

    def resolve(self, base_dir: str | os.PathLike[str]) -> tuple[range, int]:
        """``(layers, decoder layer count)``; the count is the base checkpoint's."""
        from yeto.launch import ssh_weights, weights_sync

        config = json.loads((Path(base_dir) / "config.json").read_text())
        num_layers = weights_sync.num_decoder_layers(config)
        if self._range is not None:
            return self._range, num_layers
        env = self.environ
        addresses = [a.strip() for a in str(env.get("SKYPILOT_NODE_IPS") or "").splitlines() if a.strip()]
        rank = str(env.get("SKYPILOT_NODE_RANK") or "")
        if not addresses or not rank.isdigit() or int(rank) >= len(addresses):
            raise InitFromReleaseError("--layers node needs SKYPILOT_NODE_IPS and SKYPILOT_NODE_RANK (the "
                                       "island's run script sets both)")
        pp = int(self.pipeline_parallel)
        self.stages = ssh_weights.node_stages(addresses, int(self.cards_per_node), pp)[int(rank)]
        first, last = ssh_weights.pipeline_split(env.get(ssh_weights.TRAIN_EXTRA_ENV))
        ranges = weights_sync.stage_layer_ranges(num_layers, pp, first, last)
        held = [ranges[s] for s in self.stages]
        self._range = range(min(r.start for r in held), max(r.stop for r in held))
        return self._range, num_layers

    def describe(self) -> str:
        if self._range is None:
            return self.text
        stages = "" if self.stages is None else f" (stage {','.join(map(str, self.stages))})"
        return f"{self._range.start}:{self._range.stop}{stages}"


NODE_LAYERS = "node"


def stage_files(releases: PolicyReleaseStore, release: PolicyRelease, layers: tuple[range, int]) -> set[str]:
    """The files of ``release`` a node of decoder ``layers`` needs (module doc): from
    the release's index, those holding a tensor of these layers or a tensor outside
    the decoder layers; every file that is not safetensors."""
    from yeto.launch.weights_sync import LAYER_RE

    wanted, num_layers = layers
    raw = releases.read_release_file(release, INDEX_FILE)
    if raw is None:
        raise InitFromReleaseError(f"release {release.path} has no {INDEX_FILE}: it cannot be cut to a stage")
    weight_map = json.loads(raw)["weight_map"]
    last_stage = wanted.stop >= num_layers
    out = {name for name in (release.files or {}) if not name.endswith(".safetensors")}
    for tensor, filename in weight_map.items():
        match = LAYER_RE.search(tensor)
        layer = None if match is None else int(match.group(1))
        if layer is None or layer in wanted or (layer >= num_layers and last_stage):
            out.add(filename)
    out.add(INDEX_FILE)
    return out


def read_record(out_dir: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(out_dir).expanduser() / RECORD
    if not path.is_file():
        raise InitFromReleaseError(f"{path} is missing: the node did not prepare the release")
    return json.loads(path.read_text())


def island_model_path(out_dir: str | os.PathLike[str],
                      base_path: str | os.PathLike[str]) -> tuple[str, dict | None]:
    """The model directory the island loads instead of ``base_path`` and the record;
    raises when the release was laid over another base. ``(base_path, None)`` when
    :func:`prepare_if_released` found no release (:data:`NO_RELEASE`)."""
    out = Path(out_dir).expanduser()
    if not (out / RECORD).is_file() and (out / NO_RELEASE).is_file():
        return str(base_path), None
    record = read_record(out_dir)
    if init_adapter_dir(record) is not None:
        return str(base_path), record  # a LoRA release: the base stays the model
    if record["partial"] and Path(record["base_dir"]).resolve() != Path(base_path).resolve():
        raise InitFromReleaseError(f"{record['path']} was laid over {record['base_dir']}, "
                                   f"the island's base is {base_path}")
    return str(record["model_dir"]), record


def init_adapter_dir(record: Mapping[str, Any] | None) -> str | None:
    """The adapter directory of a LoRA release record (None: the base, or a full release)."""
    if record is None or str(record.get("weights") or FULL) != LORA:
        return None
    return str(record["model_dir"])


def check_parameter_mode(record: Mapping[str, Any] | None, parameter_mode: str | None) -> None:
    """A LoRA release holds only an adapter: a full-parameter trainer cannot start from it."""
    if init_adapter_dir(record) is not None and str(parameter_mode or "") == "full":
        raise InitFromReleaseError(f"{record['path']} is a LoRA adapter release; a full-parameter trainer "
                                   "cannot start from it")


RELEASE_KEY = ("path", "seq", "version", "policy_hash")


def release_key(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What every node of an island must have prepared alike (None: the base)."""
    return None if record is None else {k: record.get(k) for k in RELEASE_KEY}


def node_release(out_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """This node's preparation: ``{"release": key-or-None}`` or ``{"error": ...}``."""
    out = Path(out_dir).expanduser()
    try:
        if not (out / RECORD).is_file() and (out / NO_RELEASE).is_file():
            return {"release": None}
        return {"release": release_key(read_record(out))}
    except (OSError, ValueError) as exc:  # InitFromReleaseError, a torn json
        return {"error": str(exc)}


def check_nodes_agree(head: Mapping[str, Any] | None, nodes: Mapping[str, Mapping[str, Any]]) -> None:
    """Every node loads the release the head selected (``head``: the head's record,
    None for the start from the base); ``nodes``: :func:`node_release` per node."""
    want = release_key(head)
    bad = {node: row.get("error") or row.get("release") for node, row in nodes.items()
           if "error" in row or row.get("release") != want}
    if bad:
        name = "the base checkpoint (no release)" if want is None else want
        rows = "; ".join(f"{node}: {got if got is not None else 'the base checkpoint (no release)'}"
                         for node, got in sorted(bad.items()))
        raise InitFromReleaseError(f"nodes prepared different releases: the head loads {name}, "
                                   f"but {rows}")


def check_resumed(record: Mapping[str, Any], base_version: int | None, history: Iterable[tuple[int, str]]) -> None:
    """The resumed numbering (``ResumedReleases``) must start at the loaded release:
    same version, and the store names that version with the release's policy hash."""
    if base_version is None or int(base_version) != int(record["version"]):
        raise InitFromReleaseError(f"the trainer loaded {record['path']} but resumes its numbering at "
                                   f"v{base_version}")
    hashes = dict(history)
    if hashes.get(int(record["version"])) != record["policy_hash"]:
        raise InitFromReleaseError(f"the store names v{record['version']} with policy hash "
                                   f"{hashes.get(int(record['version']))}, the loaded release has "
                                   f"{record['policy_hash']}")


# why the loaded weights' hash is not compared with the release's (check_loaded_release)
NOT_COMPARED_CUT = "round_cut_restored"  # the trainer holds a round cut's weights, not the release's
NOT_COMPARED_UNVERIFIED = "unverified_publication"  # the first publication hashed no weights
NOT_COMPARED_UNDECLARED = "release_declares_no_hash_scheme"  # an earlier yeto's release, or LoRA
NOT_COMPARED_LEGACY_TRAINER = "trainer_hashes_with_the_legacy_identity"  # full_parameter_identity
NOT_COMPARED_LOSSY = "lossy_export"  # MXFP4 experts (Kimi-K3.1), FP8, a raw converter: not bit-exact
NOT_COMPARED_LAYOUT = "parallel_layout_changed"  # each rank hashes its shard
# --rl-init-from-release-hash-check: what a compared hash that differs does
HASH_CHECK_REFUSE = "refuse"  # the default: the trainer does not train from the loaded weights
HASH_CHECK_WARN = "warn"  # reported (mismatch_allowed) and trained on
HASH_CHECKS = (HASH_CHECK_REFUSE, HASH_CHECK_WARN)


def check_loaded_release(record: Mapping[str, Any], loaded_hash: str, *, version: int,
                         trainer_digest: Mapping[str, Any] | None, verified: bool = True,
                         cut_restored: bool = False, hash_check: str | None = None,
                         ) -> tuple[dict[str, Any], InitFromReleaseError | None]:
    """The weights a trainer loaded from release ``record`` (:func:`prepare`) against the
    policy hash the release records, at its first publication (``loaded_hash``, policy
    ``version``), before it trains.

    Returns ``(fields of rl_trainer_init_from_release, error)``. ``error`` (raise it) when
    the hashes differ although they must be equal: the release and this trainer both hash
    with :data:`~.full_parameter_identity.POLICY_HASH_SCHEME` in the same parallel layout
    and the release is a lossless export (``export`` ==
    :data:`~.full_parameter_identity.LOSSLESS_EXPORT`, declared by the trainer that wrote
    it). Otherwise both hashes are reported and ``not_compared_reason`` says why they
    are not compared: the weights are a round cut's (``cut_restored``, or a first
    publication of another version), the publication was not hashed (``verified``), the
    release declares no hash scheme (an earlier yeto, LoRA), this trainer hashes with the
    legacy identity (``trainer_digest`` None), the export is lossy (MXFP4, FP8 or another
    format that does not load back bit-exactly), or the parallel layout changed.

    ``hash_check`` (``--rl-init-from-release-hash-check``, None: :data:`HASH_CHECK_REFUSE`):
    with :data:`HASH_CHECK_WARN` no error is returned and the fields also carry
    ``hash_check`` and ``mismatch_allowed`` (True: the hashes differ and the switch let
    the trainer go on)."""
    hash_check = hash_check or HASH_CHECK_REFUSE
    if hash_check not in HASH_CHECKS:
        raise ValueError(f"--rl-init-from-release-hash-check {hash_check!r}: expected one of {HASH_CHECKS}")
    declared = record.get(POLICY_DIGEST_KEY) or None
    export = None if declared is None else declared.get("export")
    reason = None
    if cut_restored or int(version) != int(record["version"]):
        reason = NOT_COMPARED_CUT
    elif not verified:
        reason = NOT_COMPARED_UNVERIFIED
    elif declared is None or declared.get("scheme") != POLICY_HASH_SCHEME:
        reason = NOT_COMPARED_UNDECLARED
    elif not trainer_digest or trainer_digest.get("scheme") != POLICY_HASH_SCHEME:
        reason = NOT_COMPARED_LEGACY_TRAINER
    elif export != LOSSLESS_EXPORT:
        reason = NOT_COMPARED_LOSSY
    elif declared.get("layout") != trainer_digest.get("layout"):
        reason = NOT_COMPARED_LAYOUT
    recorded = str(record["policy_hash"])
    match = None if reason is not None else str(loaded_hash) == recorded
    seq = record.get("seq")
    fields = {"release": record["path"], "seq": None if seq is None else int(seq),
              "version": int(record["version"]),
              "policy_hash": recorded, "loaded_policy_hash": str(loaded_hash),
              "hash_compared": reason is None, "hash_match": match, "not_compared_reason": reason,
              "release_export": export}
    if hash_check == HASH_CHECK_WARN:
        fields.update(hash_check=hash_check, mismatch_allowed=match is False)
        return fields, None
    if match is False:
        return fields, InitFromReleaseError(
            f"release {record['path']} (seq {seq}, v{record['version']}, loaded from "
            f"{record.get('model_dir')}): the trainer's weights hash to {loaded_hash}, the release "
            f"records {recorded}. It is a lossless {export} export hashed the same way in the same "
            "layout, so the two must be equal: the trainer loaded other weights than the "
            "release's and does not train from them")
    return fields, None


def selection_sha256(path: str | None) -> str | None:
    """The sha256 of the expert selection file at ``path`` (None without one)."""
    if not path:
        return None
    from . import backends  # the selection file format is the backend's (never imported statically)

    return backends.module("expert_selection").ExpertSelection.load_file(Path(path).expanduser()).sha256


def base_path(model: str, revision: str | None) -> str:
    """The local directory of ``model`` (an HF repo is resolved and downloaded)."""
    from yeto.models import resolve

    return _base_path(resolve(model), revision)


def _base_path(model: str, revision: str | None) -> str:
    if Path(model).expanduser().is_dir():
        return str(Path(model).expanduser().resolve())
    from yeto.models import snapshot_path

    # a model store hit (storage.model_store_env) is the snapshot: the Hub is not asked
    return snapshot_path(model, revision)  # store hit: local cache only


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = ExactArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", required=True, help="latest, r<seq>-v<version> or a version")
    parser.add_argument("--store", default=None, help="the island's store path (default: the object stage)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--expert-selection", default=None, help="the trainer's selection file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--if-released", action="store_true",
                        help="--rl-round-cuts off: prepare the newest release only when the store "
                        "holds one (with --release latest); else mark the start from the base")
    parser.add_argument("--layers", default=None,
                        help="download only the release files of these decoder layers: a:b (layers a "
                        "to b-1), or 'node' (this node's pipeline stages, with --pipeline-parallel and "
                        "--cards-per-node); default: every file")
    parser.add_argument("--pipeline-parallel", type=int, default=None, help="the trainer's PP (--layers node)")
    parser.add_argument("--cards-per-node", type=int, default=None,
                        help="the trainer's GPUs per node (--layers node)")
    args = parser.parse_args(argv)
    if args.if_released and args.release != LATEST_SELECTOR:
        raise InitFromReleaseError("--if-released selects the newest release: use --release latest")
    env = os.environ if environ is None else environ
    layers = None if args.layers is None else LayerChoice(
        args.layers, pipeline_parallel=args.pipeline_parallel, cards_per_node=args.cards_per_node, environ=env)
    from .resume import store_for

    store_path = args.store or env.get("YETO_RL_STORE_WEKA_URI") or env.get("YETO_RL_STORE_S3_STAGE")
    if not store_path:
        raise InitFromReleaseError("no store path: pass --store or set YETO_RL_STORE_WEKA_URI or YETO_RL_STORE_S3_STAGE")
    selection = selection_sha256(args.expert_selection)
    out = Path(args.out).expanduser()
    from .release_delta import DeltaMirror

    # a delta release (--rl-release-delta-full-every) is rebuilt from its chain here
    # one process per node owns it: surplus copies go before a rebuild, not after
    mirror = DeltaMirror(out / "mirror", keep=1, exclusive=True)
    # the node's disk outlives a launch: a rebuild killed by an earlier one left a
    # release-sized scratch directory that the mirror's pruning never touches
    for leftover in mirror.clear_interrupted():
        print(f"[yeto-init-release] removed an interrupted rebuild: {leftover.name}", flush=True)
    releases = PolicyReleaseStore(store_for(store_path, environ=env), cache_dir=out / "files", mirror=mirror)
    from .file_verify import verify_mode

    verify = verify_mode(env)  # YETO_VERIFY of this node, as its samplers check a release
    if args.if_released:
        record = prepare_if_released(releases, lambda: _base_path(args.model, args.model_revision), out,
                                     expected_selection_sha256=selection, verify=verify, layers=layers)
        if record is None:
            return 0
    else:
        record = prepare(releases, args.release, _base_path(args.model, args.model_revision), out,
                         expected_selection_sha256=selection, verify=verify, layers=layers)
    print(f"[yeto-init-release] {json.dumps(record, sort_keys=True)}", flush=True)
    return 0


def cli(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """:func:`main` for the run script: a failure prints its last error line
    (``[yeto-init-release] FAILED: <type>: <message>``) and leaves it in
    :data:`FAILURE_FILE` under ``--out``, then returns 1."""
    import sys
    import traceback

    probe = ExactArgumentParser(add_help=False)
    probe.add_argument("--out", default=None)
    out = probe.parse_known_args(argv)[0].out
    failure = None if out is None else Path(out).expanduser() / FAILURE_FILE
    if failure is not None:
        failure.unlink(missing_ok=True)
    try:
        return main(argv, environ)
    except Exception as error:  # noqa: BLE001 - every failure ends the node with its reason
        traceback.print_exc()
        reason = redact_reason(f"{type(error).__name__}: {error}",
                               {**os.environ, **(environ or {})})
        print(f"[yeto-init-release] FAILED: {reason}", file=sys.stderr, flush=True)
        if failure is not None:
            try:
                failure.parent.mkdir(parents=True, exist_ok=True)
                failure.write_text(reason + "\n", encoding="utf-8")
            except OSError:
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
