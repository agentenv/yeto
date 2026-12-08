"""What a lost agentic trial looked like: a bounded, redacted summary for the tape.

A trial left out of its group ("lost": ABORTED on an infrastructure failure, cut by
the wall clock, served by another weight version) kept its only evidence inside the
container -- the harness exception and whatever the trial wrote under its Harbor
trial directory.  A Modal container's ``/tmp`` goes with the container, so once it
exits nothing says whether a ``NetworkConnectionError`` was the model gateway
refusing the policy's call or a network command the agent itself ran (12-07: three
such trials, and neither could be told from the other afterwards).  That is the
difference between an infrastructure failure and a task/agent failure, so the
summary has to leave the container with the group.

:func:`lost_trial_detail` turns one lost trial into a small JSON-safe mapping that
the agentic round puts on its ``rl_agentic_group`` event, and the tape uploader
copies into the run store (``tapes/<island>/<incarnation>/``): the store the group
data goes to, over the channel that is already there.  The group event is written
for *every* settled group, written or dropped, so the worst case -- a group that
lost all its trials and therefore wrote no group data at all -- is attributable too.

Purely additive diagnosis: the group, its samples, rewards, counters and breaker
verdicts are what they were, and a group with no lost trial carries no new field.

Bounded three times over, so one agent writing gigabytes cannot fill the store:

* per trial: the exception is one redacted line of at most :data:`MESSAGE_MAX`
  characters, the log tail at most :data:`LOG_TAIL_MAX` characters over at most
  :data:`LOG_FILES_MAX` files (newest first, at most :data:`FILE_READ_BYTES` read
  from the end of each) -- about 6 KB;
* per group: at most :data:`DETAILS_PER_GROUP` lost trials carry a detail
  (the round's ``lost_details_omitted`` counts the rest) -- about 19 KB;
* per island: a :class:`DetailBudget` of :data:`BUDGET_BYTES`; once it is spent
  every further detail is the short reason line alone, with ``budget_spent`` set
  and no log tail.

Redaction is the run's one implementation, not a second one
(:func:`yeto.rl.engine.init_from_release.redact_text` through ``redact_detail`` and
``redact_log_tail``): secret environment values, URL userinfo / path / query,
``key=value`` secrets, bearer tokens and PEM blocks.  A trial log can hold the
model API key, the AgentENV key and the R2 credentials, so nothing leaves
unredacted -- and a detail that cannot be redacted is not emitted.

Nothing here raises: :func:`lost_trial_detail` returns ``None`` on any failure
(the caller logs it).  A missing diagnostic is a missing diagnostic, never a group
that would have trained and now does not.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MESSAGE_MAX = 2000  # characters of the redacted, one-line exception message
LOG_TAIL_MAX = 4000  # characters of trial log tail, over all files together
LOG_FILES_MAX = 4  # trial log files read (the most recently written first)
FILE_READ_BYTES = 256 << 10  # bytes read from the end of one log file, before redaction
DETAILS_PER_GROUP = 3  # lost trials of one group that carry a detail
BUDGET_BYTES = 32 << 20  # diagnostic bytes one island may put on its tape
SPENT_MESSAGE_MAX = 200  # characters of the message once the budget is spent

# Text files of a Harbor trial directory (agent logs, pane captures, post-agent
# output, the result records).  Harbor's layout is not pinned here on purpose: a
# renamed log still matches by suffix, and nothing without one is ever read.
LOG_SUFFIXES = frozenset({".log", ".txt", ".out", ".err", ".json", ".jsonl", ".yaml", ".yml", ".md"})
_WALK_ENTRIES_MAX = 2000  # directory entries looked at before the search stops
_MESSAGE_READ_MAX = 16384  # characters of the raw exception redaction is run over


class DetailBudget:
    """How many diagnostic bytes an island may still put on its tape (module doc).

    Not thread-safe by design: the agentic round settles its groups on the sampler
    loop's own thread, and a miscount would cost a few KB, not correctness."""

    def __init__(self, limit: int = BUDGET_BYTES) -> None:
        self.limit = int(limit)
        self.spent = 0

    @property
    def exhausted(self) -> bool:
        return self.spent >= self.limit

    def take(self, size: int) -> None:
        self.spent += max(0, int(size))


def _read_tail(path: Path, read_bytes: int) -> tuple[str, bool]:
    """``(text, cut)``: the last ``read_bytes`` of ``path`` as text (undecodable bytes
    replaced), ``cut`` when the file was longer."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            start = max(0, handle.tell() - int(read_bytes))
            handle.seek(start)
            raw = handle.read(int(read_bytes))
    except OSError:
        return "", False
    return raw.decode("utf-8", errors="replace"), start > 0


def _log_files(root: Path, files_max: int) -> list[Path]:
    """The ``files_max`` most recently written non-empty text files under ``root``
    (:data:`LOG_SUFFIXES`), newest first; symlinks are not followed."""
    found: list[tuple[float, str, Path]] = []
    seen = 0
    for base, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            seen += 1
            if seen > _WALK_ENTRIES_MAX:
                break
            path = Path(base) / name
            if path.suffix.lower() not in LOG_SUFFIXES or path.is_symlink():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if not stat.st_size:
                continue
            found.append((-stat.st_mtime, str(path), path))
        if seen > _WALK_ENTRIES_MAX:
            break
    found.sort(key=lambda row: row[:2])
    return [path for _, _, path in found[:int(files_max)]]


def log_tail(trial_dir: Any, *, limit: int = LOG_TAIL_MAX, files_max: int = LOG_FILES_MAX,
             read_bytes: int = FILE_READ_BYTES, environ: Mapping[str, str] | None = None,
             ) -> tuple[str, bool, list[str]]:
    """``(tail, truncated, files)`` of the trial directory ``trial_dir``.

    The newest log files first, each block headed by ``== <relative path> ==``, the
    whole excerpt redacted and at most ``limit`` characters; ``truncated`` says
    something was left out (the front of a file, or a file that no longer fit).
    An unreadable or missing directory gives ``("", False, [])``."""
    from yeto.rl.engine.init_from_release import redact_log_tail  # noqa: PLC0415

    root = Path(str(trial_dir)).expanduser()
    if not root.is_dir():
        return "", False, []
    blocks: list[str] = []
    files: list[str] = []
    truncated = False
    left = int(limit)
    for path in _log_files(root, files_max):
        try:
            name = str(path.relative_to(root))
        except ValueError:  # pragma: no cover - os.walk stays under root
            name = path.name
        header = f"== {name} ==\n"
        if left - len(header) < 80:  # no room for an excerpt worth reading
            truncated = True
            break
        raw, cut = _read_tail(path, read_bytes)
        if not raw.strip():
            continue
        text, cut_again = redact_log_tail(raw, environ, limit=left - len(header))
        blocks.append(header + text)
        files.append(name)
        truncated = truncated or cut or cut_again
        left -= len(header) + len(text) + 1
    return "\n".join(blocks), truncated, files


def _json_bytes(detail: Mapping[str, Any]) -> int:
    try:
        return len(json.dumps(detail, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):  # pragma: no cover - every field is JSON-safe
        return sum(len(str(key)) + len(str(value)) for key, value in detail.items())


def _detail(result: Any, *, reason: str, trial: int | None, budget: DetailBudget | None,
            environ: Mapping[str, str] | None, message_max: int, tail_max: int) -> dict[str, Any]:
    from yeto.rl.engine.init_from_release import redact_detail  # noqa: PLC0415

    trajectory = getattr(result, "trajectory", None)
    verdict = getattr(trajectory, "verdict", None)
    task = getattr(trajectory, "task", None)
    spent = budget is not None and budget.exhausted
    limit = SPENT_MESSAGE_MAX if spent else int(message_max)
    detail: dict[str, Any] = {"reason": str(reason)}
    if trial is not None:
        detail["trial"] = int(trial)
    error_type = str(getattr(verdict, "exception_type", None) or "") or None
    if error_type:
        detail["error_type"] = error_type
    # the harness's own message when a verdict exists, else the exception that aborted
    # the trial before one did (``AgentTrajectory.error_detail``)
    raw = str(getattr(verdict, "exception_message", "") or "") or str(getattr(trajectory, "error_detail", "") or "")
    if raw:
        # redaction can grow text (a short secret becomes "<redacted>"): run it with
        # room to spare, then cut, so ``message_truncated`` is the truth
        full = redact_detail(raw[:_MESSAGE_READ_MAX], environ, limit=4 * _MESSAGE_READ_MAX)
        detail["message"] = full if len(full) <= limit else full[:limit - 3] + "..."
        if len(raw) > _MESSAGE_READ_MAX or len(full) > limit:
            detail["message_truncated"] = True
    # 0 model calls = nothing of the policy's ever reached the gateway: the trial failed
    # around the agent (sandbox, install, the agent's own commands), not in a model call
    detail["model_calls"] = len(getattr(result, "turns", ()) or ())
    trajectory_id = getattr(task, "trajectory_id", None)
    if trajectory_id:
        detail["trajectory_id"] = str(trajectory_id)
    trial_dir = getattr(verdict, "trial_dir", None)
    if trial_dir:
        detail["trial_dir"] = str(trial_dir)
        if not spent:
            tail, cut, files = log_tail(trial_dir, limit=int(tail_max), environ=environ)
            if tail:
                detail["log_tail"] = tail
                detail["log_files"] = files
                if cut:
                    detail["log_truncated"] = True
    if spent:
        detail["budget_spent"] = True
    if budget is not None:
        budget.take(_json_bytes(detail))
    return detail


def lost_trial_detail(result: Any, *, reason: str, trial: int | None = None,
                      budget: DetailBudget | None = None, environ: Mapping[str, str] | None = None,
                      message_max: int = MESSAGE_MAX, tail_max: int = LOG_TAIL_MAX) -> dict[str, Any] | None:
    """One lost trial's evidence, bounded and redacted (module doc), or ``None``.

    ``result``: the finished trial (a ``FinishedSample``, or anything with the same
    ``trajectory`` / ``turns`` shape); ``reason``: the key it is counted under in the
    group's ``lost`` histogram; ``trial``: its slot in the group.  ``budget``: the
    island's remaining diagnostic bytes, charged here.

    Never raises: the caller is on the path that writes a group, and a diagnostic is
    worth nothing if collecting it can lose the group."""
    try:
        return _detail(result, reason=reason, trial=trial, budget=budget, environ=environ,
                       message_max=message_max, tail_max=tail_max)
    except Exception as exc:  # noqa: BLE001 - a diagnostic never fails its group
        logger.warning("lost trial %s (%s): no diagnostic, %r", trial, reason, exc)
        return None
