"""Owner-node sync copies of a multi-node full-parameter island.

A full-parameter island's driver (on node 0) is the only process that talks to
the syncer. Without this module every authoritative fragment it receives is
``ray.put`` by the driver, so the Ray object store of node 0 holds the anchors of
the whole island (4 B x every trainable parameter), and each outer delta is
computed in the driver: the owner rank's local FP32 chunks and the anchor chunks
are fetched to node 0, subtracted, hashed and encoded there.

With :class:`OwnerNodes` (multi-node islands, on by default):

* every chunk of an inbound fragment is stored on the node of the fragment's
  owner rank (a Ray task pinned to that node returns it, so its primary copy
  lives there); at most ``YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT`` chunks per
  driver are in flight through node 0 at a time;
* the verify-ahead check of a stored fragment runs on its owner node;
* the outer delta of a push (Miles ``iter_full_parameter_authoritative_fragment_delta_parts``:
  subtraction, chunk and fragment hashes, finite checks) and its wire encoding
  (:class:`yeto.protocol.PushCodec`, the code ``SyncerClient`` encodes with) run
  in one task on the owner node; the driver receives only the encoded bytes.

The pushed bytes are those of the driver path: the same Miles function over the
same chunks, the same codec over the same parts. Paths that need the f32 delta on
the driver keep it there: int4 error feedback (its residuals live in the driver)
and stochastic int4 rounding (its generator lives in the client).

``YETO_FULL_PARAMETER_OWNER_NODE_SYNC=0`` keeps the driver path. A single-node
island (every owner rank on the driver's node) and a group whose ranks cannot be
located keep it too.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

OWNER_NODE_SYNC_ENV = "YETO_FULL_PARAMETER_OWNER_NODE_SYNC"
OWNER_PUT_INFLIGHT_ENV = "YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT"
DEFAULT_OWNER_PUT_INFLIGHT = 4
RANK_NODE = f"{__name__}.rank_node"
LOG_PREFIX = "[yeto-owner-sync]"


def owner_node_sync_enabled() -> bool:
    """False when ``YETO_FULL_PARAMETER_OWNER_NODE_SYNC`` turns the owner-node
    path off (``0``, ``off``, ``false``, ``no``)."""
    return os.environ.get(OWNER_NODE_SYNC_ENV, "auto").strip().lower() not in ("0", "off", "false", "no")


def owner_put_inflight() -> int:
    value = os.environ.get(OWNER_PUT_INFLIGHT_ENV, str(DEFAULT_OWNER_PUT_INFLIGHT))
    try:
        count = int(value)
    except ValueError:
        raise ValueError(f"{OWNER_PUT_INFLIGHT_ENV} must be a positive integer, got {value!r}") from None
    if count < 1:
        raise ValueError(f"{OWNER_PUT_INFLIGHT_ENV} must be a positive integer, got {value!r}")
    return count


def rank_node(actor: Any) -> dict[str, Any]:
    """Trainer-rank plugin: this rank's Ray node and full-parameter topology."""
    del actor
    import ray
    from miles.backends.megatron_utils.full_parameter_state import (
        full_parameter_topology,
    )

    return {"node_id": str(ray.get_runtime_context().get_node_id()),
            "topology": asdict(full_parameter_topology())}


def _log(text: str) -> None:
    print(f"{LOG_PREFIX} {text}", file=sys.stderr, flush=True)


def _is_real_ray(ray_module: Any) -> bool:
    return ray_module is None or getattr(ray_module, "__name__", None) == "ray"


# -- Ray tasks (run on the owner node) ------------------------------------------


def _object_store_form(value: Any) -> Any:
    """What ``put_full_parameter_chunk`` stores for a CPU chunk (Miles' zero-copy
    numpy form), so a reader gets the same tensor as from a driver put."""
    try:
        from miles.backends.megatron_utils.full_parameter_state import _ObjectStoreChunk
    except ImportError:  # a Miles from before zero-copy chunks
        return value
    import torch

    if isinstance(value, torch.Tensor) and os.environ.get("MILES_FULL_PARAMETER_ZERO_COPY_CHUNKS", "1") != "0":
        return _ObjectStoreChunk(value)
    return value


def _hold_chunk(value: Any) -> Any:
    """Return the chunk, so its primary copy is stored on this (the owner) node."""
    return _object_store_form(value)


def _verify_fragment(descriptor: Any, references: list[Any], parameter_layout_hash: str, plan_hash: str) -> bool:
    from miles.backends.megatron_utils.full_parameter_state import (
        verify_stored_fragment_chunks,
    )

    verify_stored_fragment_chunks(descriptor, tuple(references), parameter_layout_hash=parameter_layout_hash,
                                  plan_hash=plan_hash)
    return True


def _delta_encode(local_cut: Any, fragment_id: int, authoritative: Mapping[str, Any],
                  local_descriptor: Any, codec: Any) -> tuple[Any, dict[str, float]]:
    """``local - authoritative`` of one fragment, encoded for its push, on this node."""
    from miles.ray.full_parameter_transport import (
        iter_full_parameter_authoritative_fragment_delta_parts,
    )

    from yeto.protocol import timed_parts

    timings: dict[str, float] = {}
    override = {} if local_descriptor is None else {"local_descriptor": local_descriptor}
    parts = timed_parts(iter_full_parameter_authoritative_fragment_delta_parts(
        local_cut, fragment_id,
        authoritative_parameter_layout_hash=authoritative["parameter_layout_hash"],
        authoritative_topology=authoritative["topology"],
        authoritative_plan_hash=authoritative["plan_hash"],
        authoritative_descriptor=authoritative["descriptor"],
        authoritative_refs=list(authoritative["refs"]),
        **override,
    ), timings, "delta_s")
    return codec.encode(fragment_id, parts, timings=timings), timings


_REMOTES: dict[str, Any] = {}
_REMOTES_LOCK = threading.Lock()


def _remote(ray: Any, function: Any) -> Any:
    with _REMOTES_LOCK:
        task = _REMOTES.get(function.__name__)
        if task is None:
            task = _REMOTES[function.__name__] = ray.remote(num_cpus=0, num_gpus=0)(function)
        return task


def _on_node(ray: Any, function: Any, node_id: str) -> Any:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    return _remote(ray, function).options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False))


# -- driver side ----------------------------------------------------------------


@dataclass(frozen=True)
class OwnerNodes:
    """The Ray node of every owner topology of one island, and the driver's."""

    driver_node: str
    node_by_topology: Mapping[Any, str]

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.node_by_topology.values())))

    @property
    def multi_node(self) -> bool:
        return any(node != self.driver_node for node in self.node_by_topology.values())

    def node_of(self, topology: Any) -> str:
        try:
            return self.node_by_topology[topology]
        except KeyError:
            raise RuntimeError(f"owner-node sync: no Ray node is known for owner {topology}") from None

    def ray_for(self, topology: Any, ray_module: Any = None) -> OwnerNodeRay:
        return OwnerNodeRay(self.node_of(topology), ray_module)

    def verify(self, stored: Any) -> Any:
        """Run the stored-chunk check of ``stored`` on its owner node; returns
        the task's ref (``ray.get`` raises the check's error)."""
        import ray

        return _on_node(ray, _verify_fragment, self.node_of(stored.topology)).remote(
            stored.descriptor, list(stored.refs), stored.parameter_layout_hash, stored.plan_hash)

    def encode_delta(self, stored: Any, local_cut: Any, fragment_id: int, codec: Any, *,
                     local_descriptor: Any = None, timings: dict[str, float] | None = None) -> Any:
        """The wire bytes (``EncodedPush``) of ``local - stored`` for one
        fragment, computed and encoded on the fragment's owner node."""
        import ray

        started = time.monotonic()
        authoritative = {"parameter_layout_hash": stored.parameter_layout_hash, "topology": stored.topology,
                         "plan_hash": stored.plan_hash, "descriptor": stored.descriptor,
                         "refs": list(stored.refs)}
        reference = _on_node(ray, _delta_encode, self.node_of(stored.topology)).remote(
            local_cut, fragment_id, authoritative, local_descriptor, codec)
        encoded, remote_timings = ray.get(reference)
        if timings is not None:
            for key, value in remote_timings.items():
                timings[key] = timings.get(key, 0.0) + value
            timings["owner_s"] = timings.get("owner_s", 0.0) + time.monotonic() - started
        return encoded


class OwnerNodeRay:
    """A Ray module stand-in whose ``put`` stores a chunk on one owner node.

    ``__name__`` is ``"ray"`` so Miles' ``put_full_parameter_chunk`` hands it
    the zero-copy chunk form, as it does the real module. ``get`` is Ray's.
    At most ``YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT`` puts of all owners are
    in flight: a put waits for an earlier one to land before it sends."""

    __name__ = "ray"
    _inflight: ClassVar[list[Any]] = []
    _inflight_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, node_id: str, ray_module: Any = None) -> None:
        if ray_module is None:
            import ray as ray_module
        self.node_id = node_id
        self._ray = ray_module

    def get(self, reference: Any, *args: Any, **kwargs: Any) -> Any:
        return self._ray.get(reference, *args, **kwargs)

    def put(self, value: Any) -> Any:
        ray = self._ray
        limit = owner_put_inflight()
        with OwnerNodeRay._inflight_lock:
            pending = OwnerNodeRay._inflight
            while len(pending) >= limit:
                _ready, waiting = ray.wait(pending, num_returns=1, fetch_local=False)
                pending[:] = waiting
            reference = _on_node(ray, _hold_chunk, self.node_id).remote(_object_store_form(value))
            pending.append(reference)
        return reference


async def discover_owner_nodes(group: Any, owner_topologies: Sequence[Any], *, ray_module: Any = None,
                               label: str = "") -> OwnerNodes | None:
    """The owner nodes of a multi-node island, or None to keep the driver path
    (switched off, a test Ray stand-in, a group without ``run_plugin``, ranks
    that cannot be located, or every owner on the driver's node)."""
    if not owner_node_sync_enabled():
        _log(f"{label} off ({OWNER_NODE_SYNC_ENV}=0): sync copies and deltas stay on the driver node")
        return None
    if not _is_real_ray(ray_module) or getattr(group, "run_plugin", None) is None:
        return None
    try:
        import ray
        from miles.backends.megatron_utils.full_parameter_state import (
            FullParameterTopology,
        )

        rows = await group.run_plugin(RANK_NODE, {})
        driver_node = str(ray.get_runtime_context().get_node_id())
        nodes: dict[Any, str] = {}
        for row in rows or ():
            topology = FullParameterTopology(**row["topology"])
            node = str(row["node_id"])
            if nodes.setdefault(topology, node) != node:
                raise RuntimeError(f"owner {topology} is reported on two nodes")
    except Exception as error:  # noqa: BLE001 - the driver path stays correct
        _log(f"{label} cannot locate the trainer ranks ({type(error).__name__}: {error}); "
             "sync copies and deltas stay on the driver node")
        return None
    missing = [topology for topology in owner_topologies if topology not in nodes]
    if missing:
        _log(f"{label} {len(missing)} owner rank(s) were not located ({missing[0]}, ...); "
             "sync copies and deltas stay on the driver node")
        return None
    owners = OwnerNodes(driver_node, {topology: nodes[topology] for topology in owner_topologies})
    if not owners.multi_node:
        return None
    _log(f"{label} on: {len(owner_topologies)} owner rank(s) on {len(owners.nodes)} node(s); anchors, "
         f"verify-ahead and push deltas stay on each fragment's owner node")
    return owners
