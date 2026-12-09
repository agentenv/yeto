"""Island side of the task dispenser: which rows of ``--data`` this island trains.

With ``--rl-data-split dispense`` the actor syncer runs a dispenser
(``syncer/src/dispense.rs``) and every training island takes its rows from it
instead of from a fixed slot. Plain rules:

* The dispenser hands out *positions* of one global sequence. Position ``p``
  is row ``pass_order(rows, seed, p // rows)[p % rows]`` of ``--data``
  (:class:`PositionMap`): pass 0 in data order, every later pass reshuffled
  (``data_split.pass_order``). The sequence does not depend on how many
  islands there are, so islands may join, leave and restart at any time.
* An island process (:class:`TaskSource`) claims a *block* of positions at a
  time (its own round size: a fast island claims more often, so it trains
  more rows), keeps up to ``prefetch_blocks`` blocks ready, and reports every
  position it took: trained, dropped (consumed, not trained), requeue (a
  stale group, trained again at most ``--dispense-max-redo`` times) or
  release (never used).
* An island process that dies, or is silent for the dispenser lease, loses
  the positions it did not report; they go first to the next claim of any
  island. A restarted island is a new process (new incarnation): it simply
  claims new blocks, it needs no data cursor of its own.
* Head unreachable: the island keeps taking from the blocks it already holds
  while its lease is still valid on its own clock, then waits (it never
  reports the data as ended). Reports wait in a queue until the head answers.
* The data ends only when the dispenser says so (``--rl-data-passes``);
  :meth:`TaskSource.take` then raises :class:`DispenseEnded`.
* Streams (:class:`StreamTable`): with ``--data-mix`` (several source
  data sets with weights) or task labels (a row's ``task_label``), the rows
  are split into streams, one per (source, label). A position then carries
  its stream in its high bits (``position >> STREAM_SHIFT``) and counts the
  stream's own rows: position ``(s << 40) | k`` is row
  ``rows_s[pass_order(len(rows_s), seed, k // len(rows_s), stream=s)[k % len(rows_s)]]``.
  The dispenser interleaves fresh positions across the streams by their
  weights (within one position of the mix when every island takes every
  stream) and gives an island with task labels (``--rl-island-task-labels``)
  only the positions of its labels. One stream without a label and a mix is
  exactly the single-stream dispenser (the wire then speaks protocol version 1).

Wire format: ``docs/PROTOCOL.md`` "Task dispenser"; the golden bytes are
pinned on both sides (``syncer/src/dispense_service.rs`` and
``tests/test_dispense_syncer.py``). Import-light: runs inside the Miles rollout
executor process; nothing here imports torch, numpy or Miles.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import socket
import ssl
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from yeto.protocol import SyncerTlsConfig, connect_syncer_socket, set_tcp_notsent_lowat

from .data_split import pass_order

logger = logging.getLogger(__name__)

MAGIC = 0xD170C0DE
MSG_ERROR = 10
MSG_TASK_HELLO = 50
MSG_TASK_WELCOME = 51
MSG_TASK_CLAIM = 52
MSG_TASK_GRANT = 53
MSG_TASK_REPORT = 54
MSG_TASK_ACK = 55
MSG_TASK_HEARTBEAT = 56
MSG_TASK_HOLDS = 68  # still_holds: which positions this incarnation still holds
MSG_TASK_HELD = 69
MAX_TASK_HOLDS = 4096
TASK_PROTOCOL_VERSION = 1
TASK_PROTOCOL_VERSION_STREAMS = 2  # TASK_HELLO with streams
TASK_HELLO_MAC_DOMAIN = b"yeto-task-hello-mac-v1\0"
# MEMBER_RETIRE (syncer/src/member_retire.rs): the controller retires a member now
MSG_MEMBER_RETIRE = 57
MSG_MEMBER_RETIRED = 58
MEMBER_RETIRE_VERSION = 1
MEMBER_RETIRE_MAC_DOMAIN = b"yeto-member-retire-mac-v1\0"
MAX_RETIRE_REASON = 256
RETIRE_STATUS = {0: "retired", 1: "already_retired", 2: "no_member", 3: "draining", 4: "drained", 5: "resumed"}
RETIRE_MODES = {"retire": 0, "drain": 1, "undrain": 2}

# streams (syncer/src/dispense.rs)
STREAM_SHIFT = 40
STREAM_POSITIONS = 1 << STREAM_SHIFT
MAX_STREAMS = 256
MAX_STREAM_NAME = 64
MAX_LABEL = 48  # bytes of one task label (the stream name adds the source)
# a row's task label: top level or metadata (prepare_prompt_data copies the top level in)
TASK_LABEL_KEY = "task_label"
# --data-mix: the row's source (index into the mix), in the row's metadata
DATA_SOURCE_KEY = "yeto_data_source"
# an island label that matches the rows without a task label
UNLABELED = "-"
# the weight scale of a --data-mix stream (weights are integers on the wire)
MIX_WEIGHT_SCALE = 1 << 50
# sampler islands: holder ids from here up, apart from the training
# islands' learner ids (:func:`sampler_holder_id`)
SAMPLER_HOLDER_BASE = 1 << 31

GRANT, WAIT, END = 0, 1, 2
TRAINED, DROPPED, REQUEUE, RELEASE = 1, 2, 3, 4
KIND_NAMES = {TRAINED: "trained", DROPPED: "dropped", REQUEUE: "requeue", RELEASE: "release"}

# refusal prefixes (syncer/src/dispense.rs)
FENCED_PREFIX = "fenced: dispense"
MISMATCH_PREFIX = "dispense mismatch:"
REFUSED_PREFIX = "dispense refused:"

_HEADER = struct.Struct("<IBQ")
_MAX_ANSWER = 1 << 21

# a sample's metadata key: its dispenser position
DISPENSE_POSITION_KEY = "yeto_dispense_position"


class DispenseError(RuntimeError):
    """The dispenser refused a request (fatal for this island)."""


class DispenseMismatch(DispenseError):
    """The island's data (row count or fingerprint) differs from the run's."""


class DispenseFenced(ConnectionError):
    """This incarnation's lease is gone; its unreported positions went to others."""


# The syncer's member table names why it retired a member (syncer members.rs
# ``Retired::name``). A superseded member has a newer process of the same
# island on the head: it must not come back under a new incarnation (that
# would supersede the newer process on every channel), so it stops.
SUPERSEDED_MARK = "(superseded)"
# The controller retired this process (MEMBER_RETIRE: scale-down, evict): it
# must not come back under a new incarnation either (WorkContract ``retire``).
RETIRED_MARK = "(retired by the controller)"


def is_superseded(error: BaseException) -> bool:
    """The fence names a newer incarnation of this island (not a lease expiry)."""
    return str(error).endswith(SUPERSEDED_MARK)


def is_retired_by_controller(error: BaseException) -> bool:
    """The fence says the controller retired this process."""
    return str(error).endswith(RETIRED_MARK)


class DispenseEnded(RuntimeError):
    """Every pass was given out and reported (``--rl-data-passes``): the data ended."""


class DispenseFencedEnd(DispenseEnded):
    """This incarnation was fenced: it takes no more tasks (the data did not end)."""


# ---------------------------------------------------------------- wire codec


def encode_task_hello(learner_id: int, incarnation: int, rows: int, fingerprint: bytes) -> bytes:
    if len(fingerprint) != 32:
        raise ValueError("the data fingerprint must be 32 bytes")
    return struct.pack("<HIQQ", TASK_PROTOCOL_VERSION, int(learner_id), int(incarnation), int(rows)) + fingerprint


def encode_task_hello_streams(learner_id: int, incarnation: int, fingerprint: bytes,
                              streams: Sequence[tuple[int, int, str]],
                              accept: Sequence[int] | None) -> bytes:
    """TASK_HELLO version 2: ``streams`` are ``(rows, weight, name)``;
    ``accept`` the stream ids this island takes (None: every stream)."""
    if len(fingerprint) != 32:
        raise ValueError("the data fingerprint must be 32 bytes")
    if not 1 <= len(streams) <= MAX_STREAMS:
        raise ValueError(f"{len(streams)} streams (1..{MAX_STREAMS} allowed)")
    out = [struct.pack("<HIQ", TASK_PROTOCOL_VERSION_STREAMS, int(learner_id), int(incarnation)),
           fingerprint, struct.pack("<H", len(streams))]
    for rows, weight, name in streams:
        raw = str(name).encode("utf-8")
        if len(raw) > MAX_STREAM_NAME:
            raise ValueError(f"stream name {name!r} is longer than {MAX_STREAM_NAME} bytes")
        out.append(struct.pack("<QQH", int(rows), int(weight), len(raw)) + raw)
    ids = [] if accept is None else [int(a) for a in accept]
    out.append(struct.pack("<H", len(ids)) + b"".join(struct.pack("<H", a) for a in ids))
    return b"".join(out)


def seal_task_hello(body: bytes, key: bytes | None) -> bytes:
    """``body | HMAC-SHA256(key, TASK_HELLO_MAC_DOMAIN | body)``; no-op without a key."""
    if not key:
        return body
    return body + hmac.new(key, TASK_HELLO_MAC_DOMAIN + body, hashlib.sha256).digest()


@dataclass(frozen=True)
class Welcome:
    lease_s: float
    passes: int | None
    max_block: int
    reconnect: bool
    superseded: int | None
    reclaimed: int
    next: int


def decode_welcome(payload: bytes, version: int = TASK_PROTOCOL_VERSION) -> Welcome:
    """``version``: the TASK_HELLO version this island sent (the WELCOME answers in it)."""
    fmt = "<HQQIBBQQQ"
    if len(payload) != struct.calcsize(fmt):
        raise DispenseError(f"TASK_WELCOME has {len(payload)} bytes")
    got, lease_ms, passes, max_block, reconnect, has_sup, sup, reclaimed, nxt = struct.unpack(fmt, payload)
    if got != int(version):
        raise DispenseError(f"the syncer speaks task protocol {got}, this island {version}")
    return Welcome(lease_ms / 1000.0, passes or None, max_block, bool(reconnect),
                   sup if has_sup else None, reclaimed, nxt)


def encode_claim(seq: int, count: int) -> bytes:
    """``seq`` numbers this incarnation's CLAIM / REPORT requests (strictly
    increasing); a request resent after a lost answer repeats its ``seq``."""
    return struct.pack("<QI", int(seq), int(count))


@dataclass(frozen=True)
class Grant:
    status: int
    block: int
    retry_s: float
    ranges: tuple[tuple[int, int], ...]


def _ranges(payload: bytes, offset: int) -> tuple[tuple[tuple[int, int], ...], int]:
    (n,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    if n > (len(payload) - offset) // 16:
        raise DispenseError(f"range count {n} exceeds the payload")
    out = tuple(struct.unpack_from("<QQ", payload, offset + 16 * i) for i in range(n))
    return out, offset + 16 * n


def decode_grant(payload: bytes) -> Grant:
    status, block, retry_ms = struct.unpack_from("<BQI", payload, 0)
    ranges, end = _ranges(payload, 13)
    if end != len(payload) or status not in (GRANT, WAIT, END):
        raise DispenseError("malformed TASK_GRANT")
    return Grant(status, block, retry_ms / 1000.0, ranges)


def encode_report(seq: int, entries: Sequence[tuple[int, int, Sequence[tuple[int, int]]]]) -> bytes:
    """``entries``: ``(block, kind, ranges)``; ``seq`` as in :func:`encode_claim`."""
    out = [struct.pack("<QI", int(seq), len(entries))]
    for block, kind, ranges in entries:
        out.append(struct.pack("<QBI", int(block), int(kind), len(ranges)))
        out.extend(struct.pack("<QQ", int(a), int(b)) for a, b in ranges)
    return b"".join(out)


@dataclass(frozen=True)
class Ack:
    settled: int
    requeued: int
    exhausted: int


def decode_ack(payload: bytes) -> Ack:
    if len(payload) != 24:
        raise DispenseError(f"TASK_ACK has {len(payload)} bytes")
    return Ack(*struct.unpack("<QQQ", payload))


def ranges_of(positions: Iterable[int]) -> list[tuple[int, int]]:
    """Sorted distinct positions as ``[start, end)`` ranges."""
    out: list[tuple[int, int]] = []
    for p in sorted(set(int(p) for p in positions)):
        if out and out[-1][1] == p:
            out[-1] = (out[-1][0], p + 1)
        else:
            out.append((p, p + 1))
    return out


# ------------------------------------------------------------- positions -> rows


def sampler_holder_id(sampler_id: str) -> int:
    """The dispenser island id of the sampler island ``sampler_id`` (its buffer
    shard name, unique in the run): ``SAMPLER_HOLDER_BASE`` plus 31 bits of its
    SHA-256. The same sampler id after a relaunch is the same island, so its new
    process takes over the old one's rows at once."""
    digest = hashlib.sha256(f"yeto-sampler:{sampler_id}".encode()).digest()
    return SAMPLER_HOLDER_BASE | (int.from_bytes(digest[:4], "big") & 0x7FFFFFFF)


# the sampler process id string (sampler_resume.new_incarnation; forwarded to Ray workers)
SAMPLER_INCARNATION_ENV = "YETO_SAMPLER_INCARNATION"
MEMBER_INCARNATION_ENV = "YETO_MEMBER_INCARNATION"  # set here when the above is not


def member_incarnation(environ: Any = None) -> int:
    """This island process's member incarnation (docs/PROTOCOL.md "Sampler
    members"): one nonzero u64 for every channel the process opens to the head
    (task dispenser, spot rollout subscriber and relay), so that the head sees
    one member. From the sampler process id (``YETO_SAMPLER_INCARNATION``) when
    set, else a random value kept in ``YETO_MEMBER_INCARNATION``."""
    env = os.environ if environ is None else environ
    text = env.get(SAMPLER_INCARNATION_ENV)
    if text:
        value = int.from_bytes(hashlib.sha256(f"yeto-member:{text}".encode()).digest()[:8], "little")
        return value or 1
    text = env.get(MEMBER_INCARNATION_ENV)
    if not text:
        text = f"{int.from_bytes(os.urandom(8), 'little') or 1:016x}"
        env[MEMBER_INCARNATION_ENV] = text
    return int(text, 16)


def member_incarnations(environ: Any = None) -> Callable[[], int]:
    """``TaskSource(incarnation=...)`` for a sampler member: the process's member
    incarnation first; after a fence (the head retired it) a new random one."""
    first = [member_incarnation(environ)]

    def next_incarnation() -> int:
        return first.pop() if first else (int.from_bytes(os.urandom(8), "little") or 1)

    return next_incarnation


def stream_of(position: int) -> int:
    return int(position) >> STREAM_SHIFT


def local_of(position: int) -> int:
    return int(position) & (STREAM_POSITIONS - 1)


def position_of(stream: int, local: int) -> int:
    return (int(stream) << STREAM_SHIFT) | int(local)


def row_label(row: Mapping[str, Any]) -> str:
    """A row's task label (``task_label`` at the top level or in its metadata;
    "" when it has none). Raises on a label that is not a short string."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    value = row.get(TASK_LABEL_KEY, metadata.get(TASK_LABEL_KEY))
    if value is None or value == "":
        return ""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str):
        raise ValueError(f"task_label {value!r}: a row has one task label (a string)")
    check_label(value)
    return value


def check_label(label: str) -> str:
    raw = str(label).encode("utf-8")
    if (not raw or len(raw) > MAX_LABEL or label == UNLABELED or any(c in label for c in ",;=*")
            or any(ord(c) < 32 for c in label)):
        raise ValueError(f"task label {label!r}: 1..{MAX_LABEL} bytes, no control character, "
                         f"no ',;=*', not {UNLABELED!r}")
    return label


def parse_island_labels(spec: str) -> dict[int, list[str] | None]:
    """``--rl-island-task-labels 'l0=web;l1=pwn,crypto;2=-'`` -> {island: labels}
    (``-``: rows without a task label; ``*``: every row, None). Raises ValueError."""
    out: dict[int, list[str] | None] = {}
    for item in str(spec).split(";"):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        key = key.strip()
        island = key[1:] if key[:1] in ("l", "L") else key
        if not sep or not island.isdigit():
            raise ValueError(f"--rl-island-task-labels item {item!r}: expected lM=LABEL[,LABEL...]")
        if int(island) in out:
            raise ValueError(f"--rl-island-task-labels names island {int(island)} twice")
        labels = [v.strip() for v in value.split(",") if v.strip()]
        if not labels:
            raise ValueError(f"--rl-island-task-labels item {item!r}: no label")
        if "*" in labels:
            if len(labels) > 1:
                raise ValueError(f"--rl-island-task-labels item {item!r}: '*' stands alone")
            out[int(island)] = None
            continue
        for label in labels:
            if label != UNLABELED:
                check_label(label)
        out[int(island)] = sorted(set(labels))
    if not out:
        raise ValueError("--rl-island-task-labels is empty")
    return out


def unmatched_labels(data_labels: Iterable[str], islands: Iterable[int],
                     labels: Mapping[int, list[str] | None]) -> list[str]:
    """The row labels ("" = no label) that no island of ``islands`` takes
    (an island not in ``labels``, or with None, takes every row)."""
    taken: set[str] = set()
    for island in islands:
        accepted = labels.get(int(island))
        if accepted is None:
            return []
        taken.update("" if label == UNLABELED else label for label in accepted)
    return sorted(set(data_labels) - taken)


@dataclass(frozen=True)
class Stream:
    """One stream (module doc): the rows of one source with one task label."""

    source: int
    label: str
    rows: tuple[int, ...]  # row numbers of the prompt file, ascending
    weight: int
    name: str


class StreamTable:
    """The streams of the run's rows (module doc); every island builds the same
    table from the same prompt file (the dispenser refuses another one)."""

    def __init__(self, streams: Sequence[Stream], fingerprint: bytes) -> None:
        if not streams or len(streams) > MAX_STREAMS:
            raise ValueError(f"{len(streams)} streams (1..{MAX_STREAMS} allowed)")
        self.streams = tuple(streams)
        self.fingerprint = bytes(fingerprint)
        self.total_rows = sum(len(s.rows) for s in self.streams)

    @classmethod
    def build(cls, keys: Sequence[tuple[int, str]], fingerprint: bytes, *,
              mix: Sequence[Any] | None = None) -> "StreamTable":
        """``keys[i]``: ``(source, label)`` of row ``i``. ``mix``: the weight of each
        source (``--data-mix``; None: one source, the streams weighted by their row
        counts). A stream's weight is its source's weight split over the source's
        labels by row count (:data:`MIX_WEIGHT_SCALE` integers)."""
        from fractions import Fraction

        groups: dict[tuple[int, str], list[int]] = {}
        for row, (source, label) in enumerate(keys):
            groups.setdefault((int(source), str(label)), []).append(row)
        if not groups:
            raise ValueError("the data has no rows")
        ordered = sorted(groups)
        sources = sorted({source for source, _ in ordered})
        if mix is None:
            if sources != [0]:
                raise ValueError(f"rows of sources {sources} without --data-mix weights")
            if ordered == [(0, "")]:
                weights = [1]  # the plain single stream
            else:
                weights = [len(groups[key]) for key in ordered]
        else:
            mix = [Fraction(str(w)) for w in mix]
            if any(w <= 0 for w in mix):
                raise ValueError("--data-mix weights must be positive")
            missing = sorted(set(range(len(mix))) - set(sources))
            if missing or sources[-1] >= len(mix):
                raise ValueError(f"--data-mix has {len(mix)} sources; the rows have sources "
                                 f"{sources} (a source without rows: {missing})")
            per_source = {src: sum(len(groups[k]) for k in ordered if k[0] == src) for src in sources}
            shares = [mix[src] * len(groups[(src, label)]) / per_source[src] for src, label in ordered]
            total = sum(shares)
            weights = [max(1, round(share / total * MIX_WEIGHT_SCALE)) for share in shares]
        streams = []
        for (source, label), weight in zip(ordered, weights):
            name = label if mix is None else f"s{source}" + (f"/{label}" if label else "")
            streams.append(Stream(source, label, tuple(groups[(source, label)]), int(weight), name))
        return cls(streams, fingerprint)

    @classmethod
    def from_prompts(cls, path: str | os.PathLike[str], *, mix: Sequence[Any] | None = None,
                     by_label: bool = False) -> "StreamTable":
        """The table of an island's prompt file (``prepare_prompt_data`` rows: the
        source in ``metadata["yeto_data_source"]``, the label in ``task_label``);
        ``by_label``: one stream per (source, label), else one per source."""
        import json

        digest, keys = hashlib.sha256(), []
        with open(os.path.expanduser(str(path)), "rb") as handle:
            for line in handle:
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                metadata = row.get("metadata") or {}
                keys.append((int(metadata.get(DATA_SOURCE_KEY, 0) or 0) if mix is not None else 0,
                             row_label(row) if by_label else ""))
        return cls.build(keys, digest.digest(), mix=mix)

    @property
    def single(self) -> bool:
        """The plain single-stream data: one stream, no label, no mix (wire version 1)."""
        only = self.streams[0]
        return len(self.streams) == 1 and only.weight == 1 and not only.name

    def decl(self) -> list[tuple[int, int, str]]:
        return [(len(s.rows), s.weight, s.name) for s in self.streams]

    def labels(self) -> set[str]:
        return {s.label for s in self.streams}

    def accept(self, labels: Iterable[str] | None) -> list[int] | None:
        """The stream ids of rows with one of ``labels`` (``"-"``: rows without a
        label); None: every stream. Raises when no stream matches."""
        if labels is None:
            return None
        wanted = {"" if label == UNLABELED else str(label) for label in labels}
        ids = [i for i, s in enumerate(self.streams) if s.label in wanted]
        if not ids:
            have = sorted(UNLABELED if s.label == "" else s.label for s in self.streams)
            raise ValueError(f"no row of the data has task label(s) {sorted(labels)} (the data has {have})")
        return None if len(ids) == len(self.streams) else ids

    def record(self) -> list[dict[str, Any]]:
        return [{"stream": i, "name": s.name, "source": s.source, "label": s.label,
                 "rows": len(s.rows), "weight": s.weight} for i, s in enumerate(self.streams)]

    def to_config(self) -> dict[str, Any]:
        """A compact form for the rollout executor (rows as runs)."""
        from .data_split import row_runs

        return {"fingerprint": self.fingerprint.hex(),
                "streams": [{"source": s.source, "label": s.label, "weight": s.weight, "name": s.name,
                             "rows": row_runs(s.rows)} for s in self.streams]}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "StreamTable":
        from .data_split import rows_of_runs

        return cls([Stream(int(s["source"]), str(s["label"]), tuple(rows_of_runs(s["rows"])),
                           int(s["weight"]), str(s["name"])) for s in config["streams"]],
                   bytes.fromhex(str(config["fingerprint"])))


class PositionMap:
    """Position -> row of the prompt file (module doc). Caches the two latest
    pass orders of each stream. ``PositionMap(rows, seed=...)``: the single-stream data
    (one stream of ``rows`` rows); ``table``: a :class:`StreamTable`."""

    def __init__(self, rows: int | None = None, *, seed: int, table: StreamTable | None = None) -> None:
        if table is None:
            if rows is None or int(rows) < 1:
                raise ValueError("the data has no rows")
            self._rows: list[Sequence[int] | None] = [None]  # None: row k is row k
            self._counts = [int(rows)]
        else:
            self._rows = [s.rows for s in table.streams]
            self._counts = [len(s.rows) for s in table.streams]
        self.rows = sum(self._counts)
        self.seed = int(seed)
        self._orders: dict[tuple[int, int], list[int]] = {}

    def data_pass(self, position: int) -> int:
        return local_of(position) // self._counts[stream_of(position)]

    def stream(self, position: int) -> int:
        return stream_of(position)

    def row(self, position: int) -> int:
        stream = stream_of(position)
        if stream >= len(self._counts):
            raise ValueError(f"position {position} is in stream {stream}; the data has {len(self._counts)}")
        count = self._counts[stream]
        data_pass, index = divmod(local_of(position), count)
        order = self._orders.get((stream, data_pass))
        if order is None:
            order = pass_order(count, seed=self.seed, data_pass=data_pass, stream=stream)
            self._orders[(stream, data_pass)] = order
            for old in [k for k in self._orders if k[0] == stream and k[1] < data_pass - 1]:
                del self._orders[old]
        local_row = order[index]
        rows = self._rows[stream]
        return local_row if rows is None else int(rows[local_row])


def file_fingerprint(path: str | os.PathLike[str]) -> tuple[int, bytes]:
    """``(row count, SHA-256)`` of a JSONL prompt file: what every island must agree on."""
    digest, rows = hashlib.sha256(), 0
    with open(os.path.expanduser(str(path)), "rb") as handle:
        for line in handle:
            digest.update(line)
            rows += bool(line.strip())
    return rows, digest.digest()


# ------------------------------------------------------------------ connection


def _refusal(text: str) -> Exception:
    if text.startswith(FENCED_PREFIX):
        return DispenseFenced(text)
    if text.startswith(MISMATCH_PREFIX):
        return DispenseMismatch(text)
    return DispenseError(text)


def encode_member_retire(learner_id: int, incarnation: int | None, reason: str = "", *,
                         mode: str = "retire") -> bytes:
    """The MEMBER_RETIRE body (``syncer/src/member_retire.rs``)."""
    text = str(reason).encode("utf-8")
    if len(text) > MAX_RETIRE_REASON:
        raise ValueError(f"retire reason longer than {MAX_RETIRE_REASON} bytes")
    return struct.pack("<HIBBQH", MEMBER_RETIRE_VERSION, int(learner_id), RETIRE_MODES[mode],
                       int(incarnation is not None), int(incarnation or 0), len(text)) + text


_MEMBER_RETIRED = struct.Struct("<BQQQ")


def seal_member_retire(body: bytes, key: bytes | None) -> bytes:
    if key is None:
        return body
    return body + hmac.new(key, MEMBER_RETIRE_MAC_DOMAIN + body, hashlib.sha256).digest()


def decode_member_retired(payload: bytes) -> dict[str, Any]:
    if len(payload) != _MEMBER_RETIRED.size:
        raise ConnectionError(f"MEMBER_RETIRED has {len(payload)} bytes, expected {_MEMBER_RETIRED.size}")
    status, incarnation, reclaimed, held = _MEMBER_RETIRED.unpack(payload)
    return {"status": RETIRE_STATUS.get(status, str(status)), "incarnation": incarnation, "reclaimed": reclaimed,
            "held": held}


def retire_member(address: tuple[str, int], learner_id: int, incarnation: int | None = None, *,
                  reason: str = "scale_down", key: bytes | None = None, timeout_s: float = 10.0,
                  mode: str = "retire", tls_config: SyncerTlsConfig | None = None) -> dict[str, Any]:
    """Retire syncer member ``learner_id`` (``incarnation=None``: its current
    one) now: the WorkContract's ``retire`` on the syncer data path. The
    dispenser puts its unreported positions back at the queue front (not
    counted), the relay refuses its PUTs, its subscriber connection closes.
    ``key``: the island HMAC key (without one the syncer accepts only its own
    host). ``mode="drain"``: claim nothing new, finish what it holds (status
    ``draining`` with ``held`` > 0, then ``drained``: repeat until drained, then
    retire); ``"undrain"``: claim again. Returns ``{"status", "incarnation",
    "reclaimed", "held"}``; idempotent."""
    payload = seal_member_retire(encode_member_retire(learner_id, incarnation, reason, mode=mode), key)
    with connect_syncer_socket(
        address, timeout=timeout_s, tls_config=tls_config, keepalive=False
    ) as sock:
        sock.sendall(_HEADER.pack(MAGIC, MSG_MEMBER_RETIRE, len(payload)) + payload)
        head = b""
        while len(head) < _HEADER.size:
            chunk = sock.recv(_HEADER.size - len(head))
            if not chunk:
                raise ConnectionError("the syncer closed the retire connection")
            head += chunk
        magic, msg_type, length = _HEADER.unpack(head)
        if magic != MAGIC or length > 4096:
            raise ConnectionError(f"bad frame from the syncer (magic {magic:#x}, {length} bytes)")
        body = b""
        while len(body) < length:
            chunk = sock.recv(length - len(body))
            if not chunk:
                raise ConnectionError("the syncer closed the retire connection")
            body += chunk
    if msg_type == MSG_ERROR:
        raise DispenseError(body.decode("utf-8", "replace"))
    if msg_type != MSG_MEMBER_RETIRED:
        raise ConnectionError(f"the syncer answered type {msg_type}, expected {MSG_MEMBER_RETIRED}")
    return decode_member_retired(body)


def encode_holds(positions: Sequence[int]) -> bytes:
    if len(positions) > MAX_TASK_HOLDS:
        raise ValueError(f"TASK_HOLDS of {len(positions)} positions (at most {MAX_TASK_HOLDS})")
    return struct.pack(f"<I{len(positions)}Q", len(positions), *[int(p) for p in positions])


def decode_held(payload: bytes) -> list[bool]:
    (n,) = struct.unpack_from("<I", payload)
    if len(payload) != 4 + n:
        raise DispenseError(f"TASK_HELD of {len(payload)} bytes for {n} positions")
    return [b == 1 for b in payload[4:]]


class DispenseConnection:
    """One TCP connection to the dispenser; one answer per request, in order."""

    def __init__(self, address: tuple[str, int], *, learner_id: int, incarnation: int, rows: int,
                 fingerprint: bytes, key: bytes | None, timeout_s: float = 30.0,
                 streams: Sequence[tuple[int, int, str]] | None = None,
                 accept: Sequence[int] | None = None,
                 tls_config: SyncerTlsConfig | None = None) -> None:
        """``streams``/``accept``: the data's streams and this island's
        accepted stream ids; without them (or for the plain single stream that
        every island takes) the TASK_HELLO is the single-stream one (version 1)."""
        plain = streams is None or (len(streams) == 1 and int(streams[0][1]) == 1 and not streams[0][2])
        if plain and accept is None:
            version, body = TASK_PROTOCOL_VERSION, encode_task_hello(learner_id, incarnation, rows, fingerprint)
        else:
            version = TASK_PROTOCOL_VERSION_STREAMS
            body = encode_task_hello_streams(learner_id, incarnation, fingerprint,
                                             streams or [(int(rows), 1, "")], accept)
        self.sock = connect_syncer_socket(
            address, timeout=timeout_s, tls_config=tls_config, keepalive=False
        )
        try:
            self._send(MSG_TASK_HELLO, seal_task_hello(body, key))
            self.welcome = decode_welcome(self._answer(MSG_TASK_WELCOME), version)
        except BaseException:
            self.close()
            raise

    def _send(self, msg_type: int, payload: bytes) -> None:
        self.sock.sendall(_HEADER.pack(MAGIC, msg_type, len(payload)) + payload)

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the dispenser closed the connection")
            buf += chunk
        return bytes(buf)

    def _answer(self, expected: int) -> bytes:
        magic, msg_type, length = _HEADER.unpack(self._read(_HEADER.size))
        if magic != MAGIC or length > _MAX_ANSWER:
            raise ConnectionError(f"bad frame from the dispenser (magic {magic:#x}, {length} bytes)")
        payload = self._read(length)
        if msg_type == MSG_ERROR:
            raise _refusal(payload.decode("utf-8", "replace"))
        if msg_type != expected:
            raise ConnectionError(f"the dispenser answered type {msg_type}, expected {expected}")
        return payload

    def claim(self, seq: int, count: int) -> Grant:
        self._send(MSG_TASK_CLAIM, encode_claim(seq, count))
        return decode_grant(self._answer(MSG_TASK_GRANT))

    def report(self, seq: int, entries: Sequence[tuple[int, int, Sequence[tuple[int, int]]]]) -> Ack:
        self._send(MSG_TASK_REPORT, encode_report(seq, entries))
        return decode_ack(self._answer(MSG_TASK_ACK))

    def heartbeat(self) -> None:
        self._send(MSG_TASK_HEARTBEAT, b"")
        decode_ack(self._answer(MSG_TASK_ACK))

    def holds(self, positions: Sequence[int]) -> list[bool]:
        """TASK_HOLDS: which of ``positions`` this incarnation still holds (a
        query, not a lease renewal; a retired incarnation is refused fenced)."""
        self._send(MSG_TASK_HOLDS, encode_holds(positions))
        return decode_held(self._answer(MSG_TASK_HELD))

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# ----------------------------------------------------------------- task source


class TaskSource:
    """The island's positions (module doc): prefetch, offline wait, reports.

    ``take`` and ``report`` are called by the rollout; one background thread
    talks to the dispenser (claims, reports, heartbeats, reconnects).
    ``connect(incarnation) -> DispenseConnection`` is injectable for tests."""

    def __init__(self, *, connect: Callable[[int], DispenseConnection], block: int,
                 prefetch_blocks: int = 2, lease_margin: float = 0.2,
                 clock: Callable[[], float] = time.monotonic,
                 emit: Callable[..., None] | None = None,
                 incarnation: Callable[[], int] | None = None,
                 retry_s: float = 1.0) -> None:
        if int(block) < 1 or int(prefetch_blocks) < 1:
            raise ValueError("block and prefetch_blocks must be >= 1")
        self._connect = connect
        self.block = int(block)
        self.prefetch_blocks = int(prefetch_blocks)
        self.lease_margin = float(lease_margin)
        self._clock = clock
        self._emit = emit or (lambda kind, **fields: None)
        self._new_incarnation = incarnation or (lambda: int.from_bytes(os.urandom(8), "little") or 1)
        self._retry_s = float(retry_s)
        self._cv = threading.Condition()
        self._ready: deque[tuple[int, int]] = deque()  # (position, block)
        self._owner: dict[int, int] = {}  # taken, unreported position -> block
        self._pending: list[tuple[int, int, list[int]]] = []  # (block, kind, positions) to send
        # the CLAIM / REPORT on the wire: (seq, "claim", count) or (seq, "report", entries);
        # kept across a reconnect and resent with the same seq
        self._inflight: tuple[int, str, Any] | None = None
        self._seq = 0
        self._ended = False
        # the latest claim got WAIT: with limited passes nothing fresh is left
        # (an unlimited dispenser never answers WAIT), so a draw returns short
        self._starved = False
        self._fatal: BaseException | None = None
        self._stopped = False
        self._closing = False  # no more claims
        self._conn: DispenseConnection | None = None
        # still_holds queries for the worker: {"positions", "answer"} (answer None: open)
        self._queries: list[dict[str, Any]] = []
        self.incarnation = self._new_incarnation()
        self.lease_s: float | None = None
        self._contact: float | None = None  # last answer from the dispenser
        self._wait_until = 0.0
        self.stats = {"claims": 0, "granted": 0, "waits": 0, "fenced": 0, "reconnects": 0,
                      "offline_waits": 0, "lost_reports": 0}
        for kind in KIND_NAMES.values():
            self.stats[kind] = 0
        self._thread = threading.Thread(target=self._run, name="yeto-task-dispense", daemon=True)

    # ------------------------------------------------------------ public API

    def start(self) -> "TaskSource":
        """Open the first connection (raises on refusal) and start the worker."""
        self._open()
        self._thread.start()
        return self

    def take(self, count: int, *, timeout_s: float | None = None,
             drained_ok: bool = False) -> list[int]:
        """``count`` positions, in grant order. Waits while none are ready or the
        lease is not valid on this island's clock (head unreachable). Raises
        :class:`DispenseEnded` when the data ended and nothing is ready.
        ``drained_ok``: when nothing fresh is left (the latest claim got WAIT)
        return what there is at once, possibly nothing, instead of waiting for
        rows other islands may give back."""
        count = int(count)
        out: list[int] = []
        deadline = None if timeout_s is None else self._clock() + float(timeout_s)
        with self._cv:
            while len(out) < count:
                if self._fatal is not None:
                    raise self._fatal
                if self._ready and self._lease_valid():
                    position, block = self._ready.popleft()
                    self._owner[position] = block
                    out.append(position)
                    self._cv.notify_all()  # the worker may prefetch now
                    continue
                if not self._ready and (self._ended or self._starved) and out:
                    break  # a short draw at the end of the data: hand back what there is
                if not self._ready and self._ended:
                    raise DispenseEnded("the dispenser gave out every pass and every row was reported")
                if not self._ready and self._starved and drained_ok:
                    break  # nothing fresh is left: the caller decides (it holds rows)
                if self._ready:
                    self.stats["offline_waits"] += 1
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(f"no dispensed rows within {timeout_s} s "
                                       f"({len(out)} of {count} taken)")
                self._cv.notify_all()
                self._cv.wait(timeout=0.5 if remaining is None else min(0.5, remaining))
        return out

    def report(self, *, trained: Iterable[int] = (), dropped: Iterable[int] = (),
               requeue: Iterable[int] = (), release: Iterable[int] = ()) -> None:
        """Queue reports of taken positions (sent by the worker; never blocks).
        A position this incarnation does not hold (taken before a fence) is
        counted in ``stats["lost_reports"]`` and ignored."""
        with self._cv:
            for kind, positions in ((TRAINED, trained), (DROPPED, dropped),
                                    (REQUEUE, requeue), (RELEASE, release)):
                by_block: dict[int, list[int]] = {}
                for position in positions:
                    block = self._owner.pop(int(position), None)
                    if block is None:
                        self.stats["lost_reports"] += 1
                        continue
                    by_block.setdefault(block, []).append(int(position))
                for block, items in by_block.items():
                    self._pending.append((block, kind, items))
            self._cv.notify_all()

    def still_holds(self, position: int, *, timeout_s: float = 10.0) -> bool:
        """This incarnation still holds ``position`` on the dispenser (the
        WorkContract's ``still_holds``, checked before a group is written): taken
        here, not reported, and the syncer answers TASK_HOLDS yes. False once the
        incarnation was fenced, retired or superseded (the dispenser gave the
        row to another island). Head unreachable for ``timeout_s``: True while
        this island's lease is still valid on its own clock."""
        position = int(position)
        query: dict[str, Any] = {"positions": [position], "answer": None}
        with self._cv:
            if self._fatal is not None or position not in self._owner:
                return False
            incarnation = self.incarnation
            self._queries.append(query)
            self._cv.notify_all()
            deadline = self._clock() + float(timeout_s)
            while query["answer"] is None:
                if self._fatal is not None or self.incarnation != incarnation:
                    return False
                remaining = deadline - self._clock()
                if remaining <= 0:
                    if query in self._queries:
                        self._queries.remove(query)
                    return position in self._owner and self._lease_valid()
                self._cv.wait(timeout=min(0.1, remaining))
            return bool(query["answer"][0]) and position in self._owner

    def holds_batch(self, positions: Sequence[int], *, timeout_s: float = 10.0) -> dict[int, bool]:
        """Query the dispenser via TASK_HOLDS for ``positions`` without requiring
        them to be registered in ``_owner`` yet (used during durable host recovery
        when reconnecting under a continued incarnation)."""
        unique = sorted({int(p) for p in positions})
        if not unique:
            return {}
        out: dict[int, bool] = {}
        deadline = self._clock() + float(timeout_s)
        for i in range(0, len(unique), MAX_TASK_HOLDS):
            chunk = unique[i : i + MAX_TASK_HOLDS]
            query: dict[str, Any] = {"positions": chunk, "answer": None}
            with self._cv:
                if self._fatal is not None:
                    for p in chunk:
                        out[p] = False
                    continue
                incarnation = self.incarnation
                self._queries.append(query)
                self._cv.notify_all()
                while query["answer"] is None:
                    if self._fatal is not None or self.incarnation != incarnation:
                        query["answer"] = [False] * len(chunk)
                        break
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        if query in self._queries:
                            self._queries.remove(query)
                        valid = self._lease_valid()
                        query["answer"] = [p in self._owner and valid for p in chunk]
                        break
                    self._cv.wait(timeout=min(0.1, remaining))
                for p, held in zip(chunk, query["answer"]):
                    out[p] = bool(held)
        return out

    def adopt(self, positions: Iterable[int], *, block: int = 0) -> int:
        """Register recovered positions in ``_owner`` so ``still_holds``, ``taken``,
        and ``report`` track them after a restart."""
        added = 0
        with self._cv:
            for p in positions:
                pos = int(p)
                if pos not in self._owner:
                    self._owner[pos] = int(block)
                    added += 1
        return added

    def taken(self) -> set[int]:
        """Positions taken and not reported yet."""
        with self._cv:
            return set(self._owner)

    def ready_count(self) -> int:
        """Positions granted and not taken yet (prefetched)."""
        with self._cv:
            return len(self._ready)

    def release_ready(self, *, stop_claims: bool = False) -> int:
        """Release the prefetched positions (granted, not taken); with
        ``stop_claims`` no new block is claimed afterwards. Returns how many."""
        with self._cv:
            if stop_claims:
                self._closing = True
            ready = [p for p, _ in self._ready]
            for position, block in self._ready:
                self._owner[position] = block
            self._ready.clear()
        if ready:
            self.report(release=ready)
        return len(ready)

    def flush(self, timeout_s: float = 30.0) -> bool:
        """Wait until every queued report is acknowledged; False on timeout."""
        deadline = self._clock() + float(timeout_s)
        with self._cv:
            while self._pending or self._inflight is not None:
                if self._fatal is not None:
                    raise self._fatal
                if self._clock() >= deadline:
                    return False
                self._cv.notify_all()
                self._cv.wait(timeout=0.1)
        return True

    def close(self, *, release: bool = True, timeout_s: float = 10.0) -> None:
        """Stop: with ``release`` every ready and taken, unreported position is
        released first (they go to the other islands at once)."""
        with self._cv:
            self._closing = True
            # a claim on the wire may still land; wait for it so its block is released too
            deadline = self._clock() + float(timeout_s)
            while (self._inflight is not None and self._inflight[1] == "claim"
                   and self._thread.is_alive() and self._clock() < deadline):
                self._cv.wait(timeout=0.05)
        if release and self._thread.is_alive():
            self.release_ready()
            self.report(release=sorted(self.taken()))
            try:
                self.flush(timeout_s)
            except BaseException as error:  # noqa: BLE001 - closing anyway
                logger.warning("task dispenser: release at close failed: %r", error)
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        if self._conn is not None:
            self._conn.close()

    # --------------------------------------------------------------- worker

    def _lease_valid(self) -> bool:
        if self._contact is None or self.lease_s is None:
            return False
        return self._clock() - self._contact < self.lease_s * (1.0 - self.lease_margin)

    def _touch(self) -> None:
        self._contact = self._clock()

    def _open(self) -> None:
        conn = self._connect(self.incarnation)
        welcome = conn.welcome
        with self._cv:
            self._conn, self.lease_s = conn, welcome.lease_s
            self._touch()
            self._cv.notify_all()
        self._emit("rl_dispense_open", incarnation=f"{self.incarnation:016x}",
                   reconnect=welcome.reconnect, lease_s=welcome.lease_s, passes=welcome.passes,
                   superseded=None if welcome.superseded is None else f"{welcome.superseded:016x}",
                   reclaimed=welcome.reclaimed)

    def _reset_after_fence(self, error: BaseException) -> None:
        """The dispenser retired this incarnation: drop its blocks, open a new one."""
        with self._cv:
            dropped = len(self._ready)
            self._ready.clear()
            self._owner.clear()
            self._pending.clear()
            self._inflight = None
            for query in self._queries:  # nothing is held any more
                query["answer"] = [False] * len(query["positions"])
            self._queries.clear()
            self.stats["fenced"] += 1
            old = self.incarnation
            self.incarnation = self._new_incarnation()
            self._contact = None
        logger.warning("task dispenser fenced incarnation %016x (%s); %d ready positions dropped",
                       old, error, dropped)
        self._note("rl_dispense_fenced", incarnation=f"{old:016x}", dropped_ready=dropped,
                   error=str(error))

    def _want_claim(self) -> bool:
        return (not self._ended and not self._closing and self._clock() >= self._wait_until
                and len(self._ready) < self.block * self.prefetch_blocks)

    def _step(self) -> bool:
        """One request to the dispenser; False when there was nothing to do."""
        with self._cv:
            conn = self._conn
            if conn is None:
                raise ConnectionError("no dispenser connection")
            query = self._queries.pop(0) if self._queries and self._inflight is None else None
        if query is not None:
            try:
                held = conn.holds(query["positions"])
            except DispenseFenced:
                with self._cv:
                    query["answer"] = [False] * len(query["positions"])
                    self._cv.notify_all()
                raise
            except BaseException:
                with self._cv:
                    self._queries.insert(0, query)  # asked again after the reconnect
                raise
            with self._cv:
                query["answer"] = held
                self._cv.notify_all()
            return True
        with self._cv:
            if self._inflight is None:
                if self._pending:
                    self._seq += 1
                    self._inflight = (self._seq, "report", self._pending)
                    self._pending = []
                elif self._want_claim():
                    self._seq += 1
                    self._inflight = (self._seq, "claim", self.block)
            request = self._inflight
            beat = (request is None and self.lease_s is not None and self._contact is not None
                    and self._clock() - self._contact >= self.lease_s / 3.0)
        if request is None:
            if not beat:
                return False
            conn.heartbeat()
            with self._cv:
                self._touch()
            return True
        seq, what, body = request
        if what == "report":
            conn.report(seq, [(block, kind, ranges_of(items)) for block, kind, items in body])
            with self._cv:
                for _block, kind, items in body:
                    self.stats[KIND_NAMES[kind]] += len(items)
                self._inflight = None
                self._touch()
                self._cv.notify_all()
            return True
        grant = conn.claim(seq, body)
        with self._cv:
            self._inflight = None
            self._touch()
            self.stats["claims"] += 1
            self._starved = grant.status == WAIT
            if grant.status == GRANT:
                for start, end in grant.ranges:
                    self._ready.extend((p, grant.block) for p in range(start, end))
                self.stats["granted"] += sum(e - s for s, e in grant.ranges)
            elif grant.status == WAIT:
                self.stats["waits"] += 1
                self._wait_until = self._clock() + max(grant.retry_s, 0.05)
            else:
                self._ended = True
            self._cv.notify_all()
        return True

    def _note(self, kind: str, **fields: Any) -> None:
        """Emit from the worker: a failing emit (a closed tape) must not end it."""
        try:
            self._emit(kind, **fields)
        except Exception as error:  # noqa: BLE001 - observation only
            logger.warning("task dispenser: emit %s failed: %r", kind, error)

    def _run(self) -> None:
        """The worker; an unexpected error ends the source with that error
        (``take`` / ``flush`` raise it) instead of killing the thread silently."""
        try:
            self._work()
        except BaseException as error:  # noqa: BLE001 - handed to the takers
            logger.error("task dispenser worker died: %r", error)
            with self._cv:
                if self._fatal is None:
                    self._fatal = error
                self._cv.notify_all()
            self._note("rl_dispense_worker_died", error=f"{type(error).__name__}: {str(error)[:300]}")

    def _work(self) -> None:
        backoff = self._retry_s
        while True:
            with self._cv:
                if self._stopped:
                    return
            try:
                if self._conn is None:
                    self._open()
                    self.stats["reconnects"] += 1
                    backoff = self._retry_s
                busy = self._step()
            except DispenseFenced as error:
                if self._conn is not None:
                    self._conn.close()
                self._conn = None
                if is_superseded(error) or is_retired_by_controller(error):
                    # A newer process of this island joined (on any channel
                    # of the head's member table), or the controller retired
                    # this one; it stops for good.
                    # emit before waking takers so the event is recorded by the
                    # time take() raises the fence
                    retired = is_retired_by_controller(error)
                    logger.error("task dispenser: %s: %s", "the controller retired this island" if retired
                                 else "a newer incarnation superseded this island", error)
                    self._note("rl_dispense_retired" if retired else "rl_dispense_superseded",
                               incarnation=f"{self.incarnation:016x}", error=str(error))
                    with self._cv:
                        self._fatal = error
                        for query in self._queries:
                            query["answer"] = [False] * len(query["positions"])
                        self._queries.clear()
                        self._cv.notify_all()
                    return
                self._reset_after_fence(error)
                continue
            except (DispenseError, ssl.SSLCertVerificationError) as error:
                logger.error("task dispenser refused this island: %s", error)
                self._note("rl_dispense_refused", error=str(error))
                with self._cv:
                    self._fatal = error
                    self._cv.notify_all()
                return
            except (OSError, ConnectionError, struct.error) as error:
                if self._conn is not None:
                    self._conn.close()
                self._conn = None
                logger.warning("task dispenser unreachable (%r); retrying in %.1f s", error, backoff)
                with self._cv:
                    self._cv.wait(timeout=backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            if not busy:
                with self._cv:
                    if not self._stopped:
                        self._cv.wait(timeout=0.2)


# ------------------------------------------------------- dispensed rows (neutral)

# how long a round's commit waits for the dispenser's answer; on timeout the
# report stays queued (sent when the head answers again) and the round goes on
COMMIT_ACK_TIMEOUT_S = 30.0


class DispensedRows:
    """The bookkeeping of the rows one island process took from the dispenser,
    whatever its backend (Miles data source, verl, the engine sampler): which
    taken positions wait for their round's commit (kept by the round's filter),
    which are drop candidates, and the reports trained / dropped / released.

    A backend port subclasses it, takes positions with :meth:`take_rows`,
    builds its own samples from :attr:`positions` (``PositionMap``) and calls
    :meth:`kept` (the round's filter kept these), :meth:`commit` (the round
    passed its sync boundary), :meth:`written` (a sampler: the groups are in
    the sample buffer) and :meth:`close`. :meth:`held_back` names positions the
    backend put back into its own buffer (not dropped); :meth:`_hook_round`
    the round a filter call belongs to. Rules: ``adapters.miles.task_dispense``
    module doc (the single-stream Miles port, the first one)."""

    def __init__(self, tasks: TaskSource, positions: PositionMap) -> None:
        self.tasks = tasks
        self.positions = positions
        # positions the last round took and did not keep: dropped at the next
        # draw or filter call unless the backend put their group back
        self._candidates: set[int] = set()
        # round id -> kept positions waiting for that round's commit
        self._pending: dict[int, set[int]] = {}
        self._hooks = 0
        self.gave_up: str | None = None
        # the generation thread draws and filters; the driver's commit and close
        # may arrive on another thread
        self._lock = threading.RLock()

    def held_back(self) -> set[int]:
        """Positions whose group the backend put back into its own buffer."""
        return set()

    def still_holds(self, position: int) -> bool:
        """The syncer still gives this island ``position`` (WorkContract
        ``still_holds``; the sampler checks it before it writes a group)."""
        return self.tasks.still_holds(int(position))

    def recover(
        self,
        entries: Iterable[Any] = (),
        *,
        keep_positions: Collection[int] = (),
        timeout_s: float = COMMIT_ACK_TIMEOUT_S,
    ) -> dict[str, int]:
        """Reconcile taken/recovered dispenser positions after a restart.

        Settles any held positions already present in buffer ``entries`` as
        ``trained``, preserves (and adopts if confirmed by TASK_HOLDS) active
        positions listed in ``keep_positions``, and releases all other unkept
        held positions. When ``keep_positions`` is empty and nothing is taken,
        this is a zero-RPC no-op returning ``{"recovered": 0, "released": 0}``.
        """
        written: set[int] = set()
        for entry in entries:
            record = getattr(entry, "sampler_round", None) or {}
            if record.get("dispense_position") is not None:
                written.add(int(record["dispense_position"]))
        keep = frozenset(int(p) for p in keep_positions)
        with self._lock:
            taken = self.tasks.taken()
            if not keep and not taken:
                return {"recovered": 0, "released": 0}
            confirmed_remote: dict[int, bool] = {}
            if keep:
                missing = sorted((written | keep) - taken)
                holds_batch = getattr(self.tasks, "holds_batch", None)
                if missing and callable(holds_batch):
                    confirmed_remote = holds_batch(missing, timeout_s=min(float(timeout_s), 10.0))
                adopt = getattr(self.tasks, "adopt", None)
                if callable(adopt):
                    to_adopt = [p for p in missing if confirmed_remote.get(p)]
                    if to_adopt:
                        adopt(to_adopt)
                        taken = self.tasks.taken()
            done = sorted(written & taken)
            if done:
                done_set = set(done)
                self._pending = {r: kept - done_set for r, kept in self._pending.items() if kept - done_set}
                self._candidates -= done_set
                self.tasks.report(trained=done)
            kept_set = (keep - written) & self.tasks.taken()
            to_release = sorted(self.tasks.taken() - kept_set - self.pending_positions())
            if to_release:
                self._candidates -= set(to_release)
                self.tasks.report(release=to_release)
        if done or to_release:
            self.tasks.flush(timeout_s)
        if keep:
            return {"recovered": len(done), "released": len(to_release), "kept": len(kept_set)}
        return {"recovered": len(done), "released": len(to_release)}

    def _hook_round(self) -> int:
        """The round of a filter call (default: filter calls in this process)."""
        return self._hooks

    def take_rows(self, need: int) -> list[int]:
        """``need`` positions for the round being drawn; gives up (raises
        :class:`DispenseEnded`) when the dispenser cannot fill it any more while
        this island holds rows of the round (module doc of the Miles port)."""
        holding = self._holds_rows()
        taken = self.tasks.take(need, drained_ok=holding)
        if not taken:
            self._give_up(need)
        return taken

    def pending_positions(self) -> set[int]:
        """Kept positions waiting for their round's commit."""
        with self._lock:
            return set().union(*self._pending.values()) if self._pending else set()

    def _holds_rows(self) -> bool:
        """Whether this island holds rows besides those waiting for a commit: rows
        of the rollout being drawn, or groups back in Miles' buffer."""
        return bool(self.tasks.taken() - self.pending_positions())

    def _give_up(self, need: int) -> None:
        """The data ended for this rollout (module doc): release what it holds."""
        with self._lock:
            pending = self.pending_positions()
            prefetched = self.tasks.release_ready(stop_claims=True)
            held = sorted(self.tasks.taken() - pending)
            self.tasks.report(release=held)
            self._candidates = set()
            self.gave_up = (f"the dispenser has no rows left to fill this rollout ({need} more "
                            f"wanted): {len(held)} drawn and {prefetched} prefetched rows released")
        logger.info("task dispenser: %s", self.gave_up)
        raise DispenseEnded(self.gave_up)

    def _settle(self) -> int:
        """Report the previous rollout's taken, unkept positions dropped unless
        their group is back in Miles' buffer; returns how many. Under the lock."""
        if not self._candidates:
            return 0
        dropped = ((self._candidates & self.tasks.taken()) - self.held_back()
                   - self.pending_positions())
        self._candidates = set()
        if dropped:
            self.tasks.report(dropped=sorted(dropped))
        return len(dropped)

    def kept(self, kept: Iterable[int], rollout_id: int | None = None) -> dict[str, int]:
        """The round's filter kept the groups of ``kept`` (positions): they wait
        for the round's commit; the other taken positions become drop
        candidates. Returns the counts."""
        with self._lock:
            dropped = self._settle()
            round_id = self._hook_round() if rollout_id is None else int(rollout_id)
            self._hooks += 1
            pending = self.pending_positions()
            taken = self.tasks.taken()
            kept_now = {int(p) for p in kept} & taken
            kept_now -= pending
            if kept_now:
                self._pending.setdefault(round_id, set()).update(kept_now)
            self._candidates = taken - kept_now - pending
            return {"kept": len(kept_now), "dropped": dropped, "rollout_id": round_id}

    def commit(self, rollout_id: int, *, timeout_s: float = COMMIT_ACK_TIMEOUT_S) -> dict[str, Any]:
        """Report the kept positions of rounds <= ``rollout_id`` trained and wait
        (``timeout_s``) for the dispenser's answer (module doc)."""
        with self._lock:
            due = sorted(r for r in self._pending if r <= int(rollout_id))
            positions: set[int] = set()
            for round_id in due:
                positions |= self._pending.pop(round_id)
            taken = self.tasks.taken()
            trained = sorted(positions & taken)
            self.tasks.report(trained=trained)
        acked = self.tasks.flush(timeout_s) if trained else True
        return {"rounds": due, "trained": len(trained), "acked": bool(acked),
                # fenced while they waited: the dispenser gave them out again
                "lost": len(positions) - len(trained)}

    def written(self, rollout_id: int, positions: Iterable[int], *,
                timeout_s: float = COMMIT_ACK_TIMEOUT_S, unwritten: str = "drop",
                keep: Iterable[int] = (), requeue: Iterable[int] = (),
                outcome: Mapping[int, Any] | None = None) -> dict[str, Any]:
        """Sampler island: the groups of ``positions`` are in the sample
        buffer, so their rows are done: report them trained (the sampler's
        "trained" is "written for the trainers") and wait (``timeout_s``) for
        the dispenser's answer. Every other position of the round that is still
        taken becomes a drop candidate (dropped at the next draw unless Miles put
        its group back into its buffer, as for a training island). ``keep``:
        taken positions whose groups are still generating (a streaming
        sampler): neither released nor drop candidates. ``requeue``: groups
        lost to infrastructure, reported REQUEUE (given out again at most
        ``--dispense-max-redo`` times). ``outcome``: log detail (unused here)."""
        del outcome
        with self._lock:
            done = {int(p) for p in positions} & self.tasks.taken()
            again = ({int(p) for p in requeue} & self.tasks.taken()) - done
            self._pending = {r: kept - done for r, kept in self._pending.items()
                             if r > int(rollout_id) and kept - done}
            self.tasks.report(trained=sorted(done))
            if again:
                self.tasks.report(requeue=sorted(again))
            rest = self.tasks.taken() - done - self.pending_positions() - {int(p) for p in keep}
            released = 0
            if unwritten == "release":  # never in the buffer: give them out again now
                rest -= self.held_back()
                self.tasks.report(release=sorted(rest))
                released, rest = len(rest), set()
            self._candidates = rest
        acked = self.tasks.flush(timeout_s) if done or released or again else True
        return {"rollout_id": int(rollout_id), "trained": len(done), "released": released,
                "requeued": len(again),
                "acked": bool(acked)}

    def close(self) -> dict[str, Any]:
        """Release every position not trained yet and stop (module doc)."""
        with self._lock:
            pending = self.pending_positions()
            self._pending.clear()
            self._candidates = set()
            held = len(self.tasks.taken()) + self.tasks.ready_count()
        self.tasks.close(release=True)
        return {"released": held, "uncommitted": len(pending),
                **{k: self.tasks.stats[k] for k in ("granted", "trained", "dropped", "release",
                                                     "fenced", "lost_reports")}}


class DispensedPrompts(DispensedRows):
    """The engine sampler's prompts (``engine_sampler_entry.JsonlPrompts``'s
    interface) from the task dispenser: a sampler island of any
    backend (the verl sampler island, the engine sampler) takes one block of
    positions per round, maps them to rows of its prompt file and reports a
    position trained once its group is in the sample buffer (``EngineRound``
    calls :meth:`written`); the rows of a round it did not write go back at
    once (released).

    ``task_key``: the row field holding the agent task mapping (prompt format
    ``agentic``); it goes into the item metadata as ``agent_task``, as
    ``JsonlPrompts`` does. A row without one is reported dropped, as a row
    without ``input_key`` is."""

    def __init__(self, path: str | os.PathLike[str], tasks: TaskSource, positions: PositionMap, *,
                 input_key: str, label_key: str | None, groups_per_round: int,
                 render: Callable[[Any], str] = str, task_key: str | None = None) -> None:
        import json

        super().__init__(tasks, positions)
        with open(os.path.expanduser(str(path)), encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]
        if len(self.rows) != positions.rows:
            raise ValueError(f"the prompt file has {len(self.rows)} rows, the dispenser {positions.rows}")
        self.input_key, self.label_key = input_key, label_key
        self.groups_per_round = int(groups_per_round)
        self.render = render
        self.task_key = task_key
        self.drawn = 0

    @classmethod
    def open(cls, path: str | os.PathLike[str], config: Mapping[str, Any], *, input_key: str,
             label_key: str | None, groups_per_round: int, render: Callable[[Any], str] = str,
             key: bytes | None = None, connect: Callable[[int], DispenseConnection] | None = None,
             environ: Any = None, task_key: str | None = None) -> "DispensedPrompts":
        """Open the island's connection (``config``: ``address``, ``learner_id``,
        ``seed``, ``prefetch_blocks``, and ``mix`` / ``by_label`` / ``labels`` for
        the streams) and start taking rows."""
        tasks, positions = open_task_source(path, config, block=int(groups_per_round), key=key,
                                            connect=connect, incarnation=member_incarnations(environ))
        try:
            return cls(path, tasks, positions, input_key=input_key, label_key=label_key,
                       groups_per_round=groups_per_round, render=render, task_key=task_key)
        except BaseException:
            tasks.close(release=True)
            raise

    def cursor(self, rollout_id: int) -> dict[str, int]:
        """The rows drawn so far (the ``sampler_round`` record documents it; the
        dispenser keeps the data position)."""
        del rollout_id
        return {"dispensed": int(self.drawn)}

    def __call__(self, rollout_id: int) -> list[Any]:
        from .engine_sampler import PromptItem  # noqa: PLC0415 - engine_sampler imports this module

        del rollout_id
        with self._lock:
            self._settle()
        items = []
        while len(items) < self.groups_per_round:
            for position in self.take_rows(self.groups_per_round - len(items)):
                index = self.positions.row(position)
                row = self.rows[index]
                task = row.get(self.task_key) if self.task_key is not None else None
                if self.input_key not in row or (self.task_key is not None and not isinstance(task, Mapping)):
                    self.tasks.report(dropped=[position])
                    continue
                metadata: dict[str, Any] = {"row": index, DISPENSE_POSITION_KEY: int(position)}
                if task is not None:
                    metadata["agent_task"] = dict(task)
                items.append(PromptItem(prompt_id=f"row{index}", prompt=self.render(row[self.input_key]),
                                        label=row.get(self.label_key) if self.label_key else None,
                                        metadata=metadata))
                self.drawn += 1
        return items


def open_task_source(path: str | os.PathLike[str], config: Mapping[str, Any], *, block: int,
                     key: bytes | None = None, connect: Callable[[int], DispenseConnection] | None = None,
                     incarnation: Callable[[], int] | None = None,
                     emit: Callable[..., None] | None = None,
                     tls_config: SyncerTlsConfig | None = None) -> tuple[TaskSource, PositionMap]:
    """The started :class:`TaskSource` and the :class:`PositionMap` of one island
    process whose rows are the lines of the prompt file ``path`` (row count and
    fingerprint from the file). ``config``: ``address``, ``learner_id``, ``seed``,
    ``prefetch_blocks``, and ``mix`` / ``by_label`` / ``labels`` for the streams.
    Shared by the engine sampler (:class:`DispensedPrompts`) and
    the verl training island (``adapters.verl.task_dispense``). ``incarnation``:
    the holder's incarnation source (None: a new random one per process)."""
    rows, digest = file_fingerprint(path)
    mix, labels = config.get("mix"), config.get("labels")
    by_label = bool(config.get("by_label")) or bool(labels)
    table = None
    accept = None
    if mix or by_label:
        table = StreamTable.from_prompts(path, mix=list(mix) if mix else None, by_label=by_label)
        accept = table.accept(list(labels)) if labels else None
        if table.single and accept is None:
            table = None
    connect = connect or tcp_connector(
        str(config["address"]), learner_id=int(config["learner_id"]), rows=rows, fingerprint=digest,
        key=key, streams=None if table is None else table.decl(), accept=accept,
        tls_config=tls_config)
    tasks = TaskSource(connect=connect, block=int(block),
                       prefetch_blocks=int(config.get("prefetch_blocks", 2) or 2),
                       incarnation=incarnation, emit=emit)
    seed = int(config.get("seed", 0) or 0)
    positions = PositionMap(rows, seed=seed) if table is None else PositionMap(seed=seed, table=table)
    tasks.start()
    return tasks, positions


def tcp_connector(address: str | tuple[str, int], *, learner_id: int, rows: int, fingerprint: bytes,
                  key: bytes | None, timeout_s: float = 30.0,
                  streams: Sequence[tuple[int, int, str]] | None = None,
                  accept: Sequence[int] | None = None,
                  tls_config: SyncerTlsConfig | None = None) -> Callable[[int], DispenseConnection]:
    """``connect(incarnation)`` for :class:`TaskSource` over TCP (``host:port``);
    ``streams``/``accept`` as in :class:`DispenseConnection`."""
    if isinstance(address, str):
        host, _, port = address.rpartition(":")
        address = (host, int(port))

    def connect(incarnation: int) -> DispenseConnection:
        return DispenseConnection(address, learner_id=learner_id, incarnation=incarnation, rows=rows,
                                  fingerprint=fingerprint, key=key, timeout_s=timeout_s,
                                  streams=streams, accept=accept, tls_config=tls_config)

    return connect
