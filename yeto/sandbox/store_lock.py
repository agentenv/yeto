"""One writer at a time on a run store: an exclusive lock with a lease (design D7).

``yeto sandbox prepare`` / ``validate`` read, merge and write the readiness manifest
once per task; two of them on the same store would lose each other's entries.
The lock uses the one primitive the store linearizes, a key created once
(``ObjectStore.create``, S3 ``If-None-Match``), the way the store dispenser
claims an attempt (``claims/<slot>/<attempt + 1>``): nothing is deleted to take
it over, so no two takers can both win. Under ``<key>/``::

    <generation:08d>.json   {"schema": ..., "generation": g, "holder": "...", "claim": "<nonce>",
                             "lease_s": s, "expires_at": t, "released": bool}

* :meth:`StoreLock.acquire` lists the generations and reads the highest: none, or
  one that is ``released`` or past ``expires_at``, is free, and the lock creates
  ``g + 1``. Of every contender that saw the same ``g`` exactly one create wins;
  a live holder's lock makes it return False. A create whose answer was lost is
  told from a lost race by reading the record back (its ``claim`` nonce).
* The holder rewrites only its own record: :meth:`renew` moves ``expires_at``,
  :meth:`release` sets ``released``. Both first look for ``g + 1``: once a taker
  created it (this holder stopped renewing past its lease), the lock is lost and
  nothing is written.
* Expiry is judged by the reader's ``clock`` against the holder's ``expires_at``:
  keep ``lease_s`` well above the clock skew of the hosts that share the store.

Records are never deleted (a reader that listed an old generation would create
it again); one object per acquisition is small.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Self

from yeto.rl.engine.object_store import atomic_create

logger = logging.getLogger(__name__)

SCHEMA = "yeto.sandbox-lock/v1"
_RECORD = re.compile(r"(\d{8,})\.json")


class StoreLockError(RuntimeError):
    """The lock cannot be used on this store (no atomic create, foreign records)."""


class StoreLockBusy(StoreLockError):
    """Another live holder has the lock."""


class StoreLock:
    """An exclusive, leased lock under ``key`` (module doc)."""

    def __init__(self, objects: Any, key: str, *, holder: str, lease_s: float,
                 clock: Callable[[], float] = time.time,
                 dead: Callable[[dict[str, Any]], bool] | None = None) -> None:
        if not lease_s > 0:
            raise ValueError(f"lease_s must be > 0 (got {lease_s!r})")
        self.objects = objects
        self.key = key.strip("/")
        self.holder = str(holder)
        self.lease_s = float(lease_s)
        self.clock = clock
        # ``dead(record)``: the holder is known to be gone (e.g. a dead pid on this host),
        # so its lease need not run out before the lock is taken over.
        self.dead = dead
        self.generation: int | None = None  # held generation
        self._nonce: str | None = None
        self._stop = threading.Event()
        self._renewer: threading.Thread | None = None

    # -- records -------------------------------------------------------------
    def _record_key(self, generation: int) -> str:
        return f"{self.key}/{generation:08d}.json"

    def _generations(self) -> list[int]:
        out = []
        prefix = self.key + "/"
        for key in self.objects.list(prefix):
            match = _RECORD.fullmatch(key[len(prefix):])
            if match is None:
                raise StoreLockError(f"unexpected object {key!r} under {prefix}")
            out.append(int(match.group(1)))
        return sorted(out)

    def _read(self, generation: int) -> dict[str, Any] | None:
        data = self.objects.read(self._record_key(generation))
        if data is None:
            return None
        try:
            record = json.loads(data)
        except ValueError:
            return None
        return record if isinstance(record, dict) else None

    def _body(self, generation: int, *, released: bool = False) -> bytes:
        return json.dumps({"schema": SCHEMA, "generation": generation, "holder": self.holder,
                           "claim": self._nonce, "lease_s": self.lease_s,
                           "expires_at": self.clock() + self.lease_s, "released": released},
                          sort_keys=True).encode()

    def _is_mine(self, generation: int, nonce: str) -> bool:
        record = self._read(generation)
        return record is not None and record.get("claim") == nonce

    def current(self) -> dict[str, Any] | None:
        """The highest record (the holder, or the last one), None when never taken."""
        taken = self._generations()
        return self._read(taken[-1]) if taken else None

    def _free(self, record: dict[str, Any] | None) -> bool:
        if record is None:  # listed but gone or not JSON (removed by hand): nothing holds it
            return True
        if record.get("schema") != SCHEMA:
            raise StoreLockError(f"lock record under {self.key}/ has schema {record.get('schema')!r}, "
                                 f"this yeto reads {SCHEMA!r}")
        if record.get("released"):
            return True
        if self.dead is not None and self.dead(record):
            return True
        try:
            return float(record["expires_at"]) <= self.clock()
        except (KeyError, TypeError, ValueError):
            return False

    # -- the lock ------------------------------------------------------------
    def acquire(self) -> bool:
        """Take the lock: True when this call holds it (module doc)."""
        if self.generation is not None:
            return True
        if not atomic_create(self.objects):
            raise StoreLockError(f"{type(self.objects).__name__} has no atomic exclusive create")
        taken = self._generations()
        last = taken[-1] if taken else 0
        if taken and not self._free(self._read(last)):
            return False
        generation = last + 1
        nonce = uuid.uuid4().hex
        self._nonce = nonce
        try:
            won = bool(self.objects.create(self._record_key(generation), self._body(generation)))
        except Exception:
            # the create may have been applied before its answer was lost
            if not self._is_mine(generation, nonce):
                self._nonce = None
                raise
            won = True
        if not atomic_create(self.objects):
            raise StoreLockError(f"{type(self.objects).__name__} refused the conditional create: "
                                 "the lock needs an atomic exclusive create")
        if not won and not self._is_mine(generation, nonce):
            self._nonce = None
            return False  # another contender took generation g + 1
        self.generation = generation
        return True

    def lost(self) -> bool:
        """Whether a taker created a later generation than the held one."""
        if self.generation is None:
            return True
        return self.objects.exists(self._record_key(self.generation + 1))

    def renew(self) -> bool:
        """Move the lease on; False (nothing written) when the lock is not held any more."""
        if self.generation is None or self.lost():
            return False
        self.objects.write(self._record_key(self.generation), self._body(self.generation))
        return True

    def release(self) -> None:
        """Give the lock up; a lock already taken over is left to its new holder."""
        self._stop_renewing()
        generation, self.generation = self.generation, None
        if generation is None:
            return
        if not self.objects.exists(self._record_key(generation + 1)):
            self.objects.write(self._record_key(generation), self._body(generation, released=True))
        self._nonce = None

    # -- background renewal ----------------------------------------------------
    def start_renewing(self, period_s: float | None = None) -> None:
        """Renew every ``period_s`` (default ``lease_s / 3``) from a daemon thread."""
        if self._renewer is not None:
            return
        period = self.lease_s / 3 if period_s is None else float(period_s)
        self._stop.clear()

        def loop() -> None:
            while not self._stop.wait(period):
                try:
                    if not self.renew():
                        logger.warning("store lock %s: lost to a later holder", self.key)
                        return
                except Exception as error:  # noqa: BLE001 - an outage: the next period tries again
                    logger.warning("store lock %s: renewal failed: %r", self.key, error)

        self._renewer = threading.Thread(target=loop, name=f"store-lock-{self.key}", daemon=True)
        self._renewer.start()

    def _stop_renewing(self) -> None:
        self._stop.set()
        renewer, self._renewer = self._renewer, None
        if renewer is not None and renewer is not threading.current_thread():
            renewer.join(timeout=5.0)

    def __enter__(self) -> Self:
        if not self.acquire():
            record = self.current() or {}
            raise StoreLockBusy(f"{self.key} is held by {record.get('holder')!r} until "
                                f"{record.get('expires_at')!r}")
        self.start_renewing()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
