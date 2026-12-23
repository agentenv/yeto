"""Miles binding of one trainable role's full-parameter streaming session.

The engine-neutral stream (anchors, PULL permits, retention, initial and final
cuts, peer recovery) is :class:`yeto.rl.engine.full_parameter_stream.FullParameterRoleStream`;
this module binds it to Miles: the reference-backed chunked cut of a Miles
trainer group (``models/chunked_full_parameter.py``), the Ray inbound chunk
sink, the Miles backend identity of the session contract, Megatron's
optimizer-state proofs, the MoE routed-token counter and the peer-recovery
rank shards.  The public names of the stream module stay importable from here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from yeto.protocol import MSG_BCAST_FRAGMENT, MSG_FINAL_FRAGMENT, StreamedInboundPayload
from yeto.rl.adapters.miles.full_parameter.inbound_sink import MilesRayInboundChunkSink
from yeto.rl.adapters.miles.full_parameter.owner_nodes import OwnerNodes, discover_owner_nodes
from yeto.rl.adapters.miles.full_parameter.peer_recovery import PeerRecoveryOptions  # noqa: F401 - re-export
from yeto.rl.adapters.miles.full_parameter.rank_stats import report_rank_stats
from yeto.rl.adapters.miles.models.chunked_full_parameter import (
    FullParameterLayoutMismatch,
    MilesChunkedFullParameterAdapter,
    ReferencedPolicyCut,
    StoredAuthoritativeFragment,
    StoredFragmentVerifier,
    _local_transport_features,
    defer_capture_supported,
    lazy_capture_supported,
    optimizer_proof_without_model_check_supported,
    timed_group,
    verified_apply_supported,
)
from yeto.rl.adapters.miles.routing_plugin import (
    DRAIN_ROUTED_TOKEN_COUNTS,
    INSTALL_ROUTED_TOKEN_COUNTER,
)
from yeto.rl.contracts import LocalStepReceipt
from yeto.rl.engine.full_parameter_stream import (  # noqa: F401 - the stream's public names
    DEFAULT_FULL_CHECK_EVERY,
    FINAL_CUT_MODES,
    FULL_CHECK_EVERY_ENV,
    INITIAL_CUT_MIN_BYTES_PER_SECOND,
    STAGGER_FIRST_PUSH_ENV,
    TERMINAL_RETIRE_ENV,
    FullParameterRoleStream,
    PoolFinishedBeforeJoin,
    PreparedPush,
    RoleFragmentSubmission,
    RoleRoundResult,
    RoleStreamConfig,
    RoleSubmissionCandidate,
    SentPush,
    first_push_phase,
    full_check_every,
    initial_cut_timeout,
    require_sha256,
    session_contract_hash,
)
from yeto.rl.engine.shape_free_layout import (
    LAYOUT_SHAPE_BOUND,
    LAYOUT_SHAPE_FREE,
    Granularity,
    ShapeFreePlan,
)
from yeto.rl.host_info import print_host_report, report_rank_hosts
from yeto.rl.hybrid_params import check_frozen_excluded
from yeto.rl.local_learner import ParameterLayout, layout_stream_role
from yeto.rl.moe_layout import RoutedTokens, check_expert_partition, is_expert_parameter

_PLUGIN_CUT_DOMAIN = b"yeto-miles-plugin-shape-free-cut-v1\0"
_PLUGIN_CONTENT_DOMAIN = b"yeto-miles-plugin-shape-free-content-v1\0"
_SHAPE_FREE_CONTRACT_DOMAIN = b"yeto-role-stream-shape-free-v1\0"


def load_shape_free_hook() -> Any:
    """Import ``yeto_miles_plugins.shape_free_hook`` (installed or from repo packages/)."""

    try:
        import yeto_miles_plugins.shape_free_hook as hook

        return hook
    except ImportError:
        pkg_root = Path(__file__).resolve().parents[5] / "packages" / "yeto-miles-plugins"
        hook_file = pkg_root / "yeto_miles_plugins" / "shape_free_hook.py"
        if hook_file.is_file():
            root_str = str(pkg_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            import yeto_miles_plugins.shape_free_hook as hook

            return hook
        raise


def role_stream_session_contract_hash(
    layout_hash: str,
    config: RoleStreamConfig,
) -> bytes:
    """Bind a reconnecting Miles role stream to one immutable experiment.

    Under default ``shape-bound`` (``config.shape_free is None``) this returns
    the exact historical v3 session contract digest unchanged. Under
    ``shape-free`` it additionally binds the global :class:`Granularity` (with
    zero island-local topology or owner state) so mismatched granularities are
    always rejected at syncer ``HELLO``/``JOIN``.
    """

    from yeto.rl.adapters.miles.identity import backend_identity

    base = session_contract_hash(
        layout_hash, config, backend_identity_sha256=backend_identity().contract_sha256()
    )
    if config.shape_free is None:
        return base
    granularity = config.shape_free
    payload = json.dumps(
        {
            "layout_mode": LAYOUT_SHAPE_FREE,
            "tp_units": granularity.tp_units,
            "expert_classes": granularity.expert_classes,
            "dense_groups": granularity.dense_groups,
            "split_layers": granularity.split_layers,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(_SHAPE_FREE_CONTRACT_DOMAIN + base + payload).digest()


# ------------------------------------------------------------------ plugin-backed shape-free adapter


def _plugin_cut_hashes(
    layout_hash: str,
    policy_version: int,
    local_step_generation: int,
    fragment_hashes: Sequence[str],
) -> tuple[str, str]:
    joined = b"".join(bytes.fromhex(value) for value in fragment_hashes)
    content = hashlib.sha256(_PLUGIN_CONTENT_DOMAIN + layout_hash.encode("ascii") + joined).hexdigest()
    policy = hashlib.sha256(
        _PLUGIN_CUT_DOMAIN
        + layout_hash.encode("ascii")
        + int(policy_version).to_bytes(8, "little")
        + int(local_step_generation).to_bytes(8, "little")
        + joined
    ).hexdigest()
    return policy, content


def _check_finite_f32_bytes(raw: bytes | bytearray | memoryview, expected_numel: int, label: str) -> bytes:
    view = memoryview(raw).cast("B")
    expected_bytes = expected_numel * 4
    if view.nbytes != expected_bytes:
        raise ValueError(f"{label} has {view.nbytes} bytes, expected {expected_bytes}")
    arr = np.frombuffer(view, dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or Inf")
    return bytes(view)


@dataclass(frozen=True)
class PluginShapeFreeCut:
    """One complete shape-free cut: canonical little-endian FP32 bytes per global fragment."""

    policy_version: int
    local_step_generation: int
    layout_hash: str
    policy_hash: str
    content_hash: str
    fragments: tuple[bytes, ...] = field(repr=False, compare=False)
    fragment_hashes: tuple[str, ...]

    @classmethod
    def create(
        cls,
        layout_hash: str,
        *,
        policy_version: int,
        local_step_generation: int,
        fragments: Sequence[bytes],
    ) -> PluginShapeFreeCut:
        payloads = tuple(bytes(item) for item in fragments)
        hashes = tuple(hashlib.sha256(item).hexdigest() for item in payloads)
        policy, content = _plugin_cut_hashes(
            layout_hash, policy_version, local_step_generation, hashes
        )
        return cls(
            policy_version=int(policy_version),
            local_step_generation=int(local_step_generation),
            layout_hash=layout_hash,
            policy_hash=policy,
            content_hash=content,
            fragments=payloads,
            fragment_hashes=hashes,
        )


@dataclass
class PluginShapeFreeStoredFragment:
    """One authoritative shape-free fragment received from the syncer (or local init)."""

    fragment_id: int
    version: int
    wire_payload_hash: str
    payload: bytes | None = field(repr=False, compare=False)

    def verified_payload_hash(self) -> str | None:
        return None

    def release(self) -> int:
        if self.payload is None:
            return 0
        self.payload = None
        return 1

    def raw_bytes(self) -> bytes:
        if self.payload is None:
            raise RuntimeError(f"authoritative fragment {self.fragment_id} v{self.version} was released")
        return self.payload


class PluginShapeFreeSink:
    """Idempotent in-process authoritative fragment store for plugin-backed shape-free streams."""

    def __init__(self, adapter: PluginShapeFreeAdapter) -> None:
        self.adapter = adapter
        self.lock = threading.Lock()
        self.stored: dict[tuple[int, int], PluginShapeFreeStoredFragment] = {}
        self.verifier: Any = None
        self.owner_nodes: Any = None

    def __call__(
        self,
        fragment_id: int,
        version: int,
        payload: bytes | bytearray | memoryview,
    ) -> PluginShapeFreeStoredFragment:
        numel = self.adapter.fragment_numel(fragment_id)
        data = _check_finite_f32_bytes(payload, numel, f"authoritative fragment {fragment_id} v{version}")
        digest = hashlib.sha256(data).hexdigest()
        return self.keep(PluginShapeFreeStoredFragment(fragment_id, version, digest, data))

    def keep(self, stored: PluginShapeFreeStoredFragment) -> PluginShapeFreeStoredFragment:
        key = (stored.fragment_id, stored.version)
        with self.lock:
            previous = self.stored.get(key)
            if previous is not None and previous.payload is not None:
                if previous.wire_payload_hash != stored.wire_payload_hash:
                    raise RuntimeError("authoritative fragment replay changed bytes")
                return previous
            self.stored[key] = stored
            return stored

    def adopt(
        self,
        cut: PluginShapeFreeCut,
        fragment_id: int,
        version: int,
        wire_payload_hash: str,
    ) -> PluginShapeFreeStoredFragment:
        if cut.layout_hash != self.adapter.layout.layout_hash:
            raise ValueError("adopted cut layout changed")
        if cut.fragment_hashes[fragment_id] != wire_payload_hash:
            raise ValueError("adopted fragment hash differs from the cut's")
        return self.keep(
            PluginShapeFreeStoredFragment(
                fragment_id, version, wire_payload_hash, cut.fragments[fragment_id]
            )
        )

    def forget(self, stored: PluginShapeFreeStoredFragment) -> None:
        with self.lock:
            if self.stored.get((stored.fragment_id, stored.version)) is stored:
                self.stored.pop((stored.fragment_id, stored.version))

    def release_all(self) -> int:
        with self.lock:
            items, self.stored = list(self.stored.values()), {}
        return sum(item.release() for item in items)


@dataclass
class _PluginInboundTx:
    message_id: int
    total_bytes: int
    msg_type: int | None = None
    fragment_id: int | None = None
    version: int | None = None
    expected: int = 0
    consumed: int = 0
    buffer: bytearray | None = None
    hasher: Any = None
    finished: bool = False


class PluginShapeFreeInboundChunkSink:
    """Transactional ``SyncerClient`` inbound sink for plugin-backed shape-free fragments."""

    def __init__(self, sink: PluginShapeFreeSink) -> None:
        if not isinstance(sink, PluginShapeFreeSink):
            raise TypeError("PluginShapeFreeInboundChunkSink requires a PluginShapeFreeSink")
        self.sink = sink

    def begin_message(self, message_id: int, total_bytes: int) -> _PluginInboundTx:
        return _PluginInboundTx(message_id, total_bytes)

    def bind_fragment(
        self,
        transaction: _PluginInboundTx,
        msg_type: int,
        fragment_id: int,
        version: int,
        payload_bytes: int,
    ) -> None:
        if transaction.msg_type is not None:
            raise RuntimeError("shape-free inbound transaction was bound twice")
        if msg_type not in (MSG_BCAST_FRAGMENT, MSG_FINAL_FRAGMENT):
            raise ValueError("shape-free inbound transaction has an invalid message type")
        expected = self.sink.adapter.fragment_numel(fragment_id) * 4
        if payload_bytes != expected:
            raise ValueError(
                f"shape-free inbound fragment {fragment_id} byte count {payload_bytes} != expected {expected}"
            )
        transaction.msg_type = msg_type
        transaction.fragment_id = fragment_id
        transaction.version = version
        transaction.expected = payload_bytes
        transaction.buffer = bytearray(payload_bytes)
        transaction.hasher = hashlib.sha256()

    def stage_chunk(self, transaction: _PluginInboundTx, payload: Any) -> bytes:
        del transaction
        return bytes(memoryview(payload).cast("B"))

    def consume_staged_chunk(
        self,
        transaction: _PluginInboundTx,
        offset: int,
        token: bytes,
        nbytes: int,
    ) -> None:
        if len(token) != nbytes:
            raise ValueError("staged shape-free inbound chunk changed size")
        self.consume_chunk(transaction, offset, token)

    def consume_chunk(self, transaction: _PluginInboundTx, offset: int, payload: Any) -> None:
        if transaction.buffer is None:
            raise RuntimeError("shape-free inbound transaction is not bound")
        if offset != transaction.consumed:
            raise ValueError("shape-free inbound chunks are not contiguous")
        raw = memoryview(payload).cast("B")
        end = offset + raw.nbytes
        if end > transaction.expected:
            raise ValueError("shape-free inbound fragment exceeds its payload bound")
        transaction.buffer[offset:end] = raw
        transaction.hasher.update(raw)
        transaction.consumed = end

    def finish_message(self, transaction: _PluginInboundTx) -> StreamedInboundPayload:
        if (
            transaction.finished
            or transaction.buffer is None
            or transaction.consumed != transaction.expected
            or transaction.fragment_id is None
            or transaction.version is None
        ):
            raise RuntimeError("shape-free inbound transaction is incomplete")
        digest = transaction.hasher.digest()
        numel = self.sink.adapter.fragment_numel(transaction.fragment_id)
        data = _check_finite_f32_bytes(
            transaction.buffer,
            numel,
            f"inbound fragment {transaction.fragment_id} v{transaction.version}",
        )
        stored = self.sink.keep(
            PluginShapeFreeStoredFragment(
                transaction.fragment_id, transaction.version, digest.hex(), data
            )
        )
        transaction.finished = True
        transaction.buffer = None
        if stored.payload is not data:
            return StreamedInboundPayload(stored, digest)

        def discard() -> None:
            self.sink.forget(stored)
            stored.release()

        return StreamedInboundPayload(stored, digest, discard)

    def abort_message(self, transaction: _PluginInboundTx, staged_tokens: Any) -> None:
        del staged_tokens
        transaction.buffer = None

    def release_all(self) -> None:
        self.sink.release_all()


class PluginShapeFreeAdapter:
    """Plugin-backed shape-free full-parameter adapter over ``yeto_miles_plugins.shape_free_hook``.

    Only the global :class:`ParameterLayout` and its ``layout_hash`` enter the
    syncer ``JOIN`` handshake; the island-local :class:`ShapeFreePlan` (owner
    ranks, segment members, and DP/TP writer sets) remains strictly local to
    each island.
    """

    def __init__(
        self,
        plan: ShapeFreePlan,
        *,
        max_fragment_bytes: int,
        max_chunk_bytes: int,
    ) -> None:
        self.plan = plan
        self.layout: ParameterLayout = plan.layout
        self.plans: tuple[Any, ...] = ()
        self.max_fragment_bytes = int(max_fragment_bytes)
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.expected_parameter_tensor_count = sum(
            1
            for rank, entries in plan.owner_maps.items()
            for _name, (owner, _writers) in entries.items()
            if owner == rank
        )
        self.expected_parameter_scalar_count = sum(spec.numel for spec in plan.layout.specs)
        self.resident: PluginShapeFreeCut | None = None

    @classmethod
    async def initialize(
        cls,
        group: Any,
        *,
        config: RoleStreamConfig,
    ) -> tuple[PluginShapeFreeAdapter, PluginShapeFreeCut]:
        if config.shape_free is None:
            raise ValueError("PluginShapeFreeAdapter requires config.shape_free Granularity")
        hook = load_shape_free_hook()
        if hasattr(group, "collect_shape_free_rank_parameters"):
            raw_reports = await group.collect_shape_free_rank_parameters(role=config.role)
        elif hasattr(group, "run_plugin"):
            raw_reports = await group.run_plugin(hook.COLLECT_RANK_PARAMETERS, {"role": config.role})
        else:
            raise RuntimeError(
                "shape-free plugin adapter requires group.collect_shape_free_rank_parameters or group.run_plugin"
            )
        plan = hook.build_shape_free_plan(
            raw_reports,
            config.shape_free,
            algorithm=config.algorithm,
            components=(config.component,),
            role=config.role,
            minimum_fragments=config.expected_fragments,
            max_fragment_bytes=config.max_fragment_bytes,
            stream_role=layout_stream_role(config.algorithm, config.role),
            matrix_merge=config.matrix_merge,
        )
        check_expert_partition(plan.layout.specs, subset=config.expert_subset)
        check_frozen_excluded(unit.parameter.name for unit in plan.units.values())

        actual_fragments = plan.layout.fragments.num_fragments
        if (
            config.expected_fragments is not None and actual_fragments != config.expected_fragments
        ) or (
            config.expected_layout_hash is not None
            and plan.layout.layout_hash != config.expected_layout_hash
        ):
            raise FullParameterLayoutMismatch(
                "Miles shape-free full-parameter layout differs from expected: "
                f"expected_fragments={config.expected_fragments}, "
                f"actual_fragments={actual_fragments}, "
                f"expected_layout_hash={config.expected_layout_hash}, "
                f"actual_layout_hash={plan.layout.layout_hash}"
            )

        if hasattr(group, "install_shape_free_plan"):
            await group.install_shape_free_plan(plan)
        elif hasattr(group, "run_plugin"):
            await group.run_plugin(hook.INSTALL_OWNER_MAP, {"plan": plan})

        adapter = cls(
            plan,
            max_fragment_bytes=config.max_fragment_bytes,
            max_chunk_bytes=config.max_chunk_bytes,
        )
        initial = await adapter.capture(group, policy_version=0, local_step_generation=0)
        return adapter, initial

    def fragment_numel(self, fragment_id: int) -> int:
        if not 0 <= fragment_id < self.layout.fragments.num_fragments:
            raise ValueError(f"fragment {fragment_id} is outside the layout")
        return self.layout.fragments.fragments[fragment_id].numel

    def _check_cut(self, cut: PluginShapeFreeCut) -> None:
        if cut.layout_hash != self.layout.layout_hash or len(cut.fragments) != self.layout.fragments.num_fragments:
            raise ValueError("shape-free cut layout changed")

    def deferred_fragment_ids(self, cut: PluginShapeFreeCut) -> frozenset[int]:
        del cut
        return frozenset()

    async def capture(
        self,
        group: Any,
        *,
        policy_version: int,
        local_step_generation: int,
        defer_payload: bool = False,
        lazy: bool = False,
    ) -> PluginShapeFreeCut:
        if lazy and not defer_payload:
            raise ValueError("a lazy capture must defer its payload")
        hook = load_shape_free_hook()
        if hasattr(group, "export_shape_free_fragments"):
            by_id = dict(await group.export_shape_free_fragments(self.plan))
        elif hasattr(group, "run_plugin"):
            per_rank = await group.run_plugin(hook.EXPORT_SHAPE_FREE_FRAGMENTS, {})
            by_id = {}
            for row in per_rank:
                for fid, raw in dict(row).items():
                    if fid in by_id:
                        raise RuntimeError(f"duplicate owner export for shape-free fragment {fid}")
                    by_id[int(fid)] = raw
        else:
            raise RuntimeError(
                "shape-free plugin adapter requires group.export_shape_free_fragments or group.run_plugin"
            )
        num_frags = self.layout.fragments.num_fragments
        if set(by_id) != set(range(num_frags)):
            raise RuntimeError(
                f"incomplete shape-free export: got fragments {sorted(by_id)}, expected 0..{num_frags - 1}"
            )
        payloads = [
            _check_finite_f32_bytes(by_id[fid], self.fragment_numel(fid), f"exported fragment {fid}")
            for fid in range(num_frags)
        ]
        cut = PluginShapeFreeCut.create(
            self.layout.layout_hash,
            policy_version=policy_version,
            local_step_generation=local_step_generation,
            fragments=payloads,
        )
        self.resident = cut
        return cut

    def _chunks(self, payload: bytes) -> Iterator[memoryview]:
        view = memoryview(payload)
        for start in range(0, len(view), self.max_chunk_bytes):
            yield view[start : start + self.max_chunk_bytes]

    def fragment_parts(
        self,
        cut: PluginShapeFreeCut,
        fragment_id: int,
        *,
        ray_module: Any = None,
    ) -> Callable[[], Iterator[memoryview]]:
        del ray_module
        self._check_cut(cut)
        payload = cut.fragments[fragment_id]
        return lambda: self._chunks(payload)

    def delta_parts_from_authoritative(
        self,
        stored: PluginShapeFreeStoredFragment,
        local: PluginShapeFreeCut,
        local_fragment_id: int,
        *,
        ray_module: Any = None,
        local_descriptor: Any = None,
    ) -> Callable[[], Iterator[memoryview]]:
        del ray_module, local_descriptor
        self._check_cut(local)
        if local.local_step_generation < 1:
            raise ValueError("shape-free local cut has no synchronized local horizon")
        if stored.fragment_id != local_fragment_id or stored.version < 0:
            raise ValueError("authoritative fragment provenance changed")
        anchor = np.frombuffer(stored.raw_bytes(), dtype="<f4")
        values = np.frombuffer(local.fragments[local_fragment_id], dtype="<f4")
        if anchor.size != values.size:
            raise ValueError("authoritative fragment geometry changed")
        step = max(1, self.max_chunk_bytes // 4)

        def parts() -> Iterator[memoryview]:
            for start in range(0, values.size, step):
                delta = np.ascontiguousarray(
                    values[start : start + step] - anchor[start : start + step], dtype="<f4"
                )
                yield memoryview(delta).cast("B")

        return parts

    def fragment_sink(self, reference: PluginShapeFreeCut, *, ray_module: Any = None) -> PluginShapeFreeSink:
        del ray_module
        self._check_cut(reference)
        return PluginShapeFreeSink(self)

    def verify_initial_fragments(
        self,
        reference: PluginShapeFreeCut,
        fragments: Sequence[PluginShapeFreeStoredFragment],
        *,
        allow_newer: bool = False,
        adopt_version_zero: bool = False,
    ) -> None:
        observed: dict[int, PluginShapeFreeStoredFragment] = {}
        num_frags = self.layout.fragments.num_fragments
        for stored in fragments:
            fid = stored.fragment_id
            if (
                not 0 <= fid < num_frags
                or fid in observed
                or (stored.version != 0 and not allow_newer)
                or len(stored.raw_bytes()) != self.fragment_numel(fid) * 4
                or (
                    stored.version == 0
                    and not adopt_version_zero
                    and stored.wire_payload_hash != reference.fragment_hashes[fid]
                )
            ):
                raise RuntimeError(f"shape-free version-zero fragment {fid} differs from the checkpoint")
            observed[fid] = stored
        if set(observed) != set(range(num_frags)):
            raise RuntimeError("shape-free version-zero cut is incomplete")

    async def record_local_round(
        self,
        group: Any,
        *,
        anchor: PluginShapeFreeCut,
        rollout_id: int,
        learner_id: int,
        learner_generation: int,
        trajectories: Any,
        role: str,
        expected_local_step_generation: int,
        expected_optimizer_steps: int,
        check_model: bool = True,
    ) -> LocalStepReceipt:
        del check_model
        if anchor.layout_hash != self.layout.layout_hash:
            raise ValueError("shape-free local-round anchor layout changed")
        if anchor.local_step_generation != expected_local_step_generation - 1:
            raise ValueError("shape-free local-round step generation mismatch")
        if trajectories.rollout_id != rollout_id:
            raise ValueError("shape-free trajectory rollout_id mismatch")
        if (
            getattr(trajectories, "behavior_policy_hash", None) is not None
            and trajectories.behavior_policy_hash != anchor.policy_hash
        ):
            raise ValueError("shape-free local-round evidence does not bind the anchor")
        if hasattr(group, "record_full_parameter_local_step"):
            await group.record_full_parameter_local_step(
                base_policy_version=anchor.policy_version,
                rollout_id=rollout_id,
            )
        return LocalStepReceipt(
            algorithm=self.layout.algorithm,
            learner_id=learner_id,
            learner_generation=learner_generation,
            base_policy_version=anchor.policy_version,
            base_policy_hash=anchor.policy_hash,
            input_batch_hash=trajectories.input_batch_hash,
            trajectory_ids=trajectories.trajectory_ids,
            trained_tokens=trajectories.trained_tokens,
            optimizer_steps=expected_optimizer_steps,
            optimizer_step_succeeded=True,
            parameter_layout_hash=self.layout.layout_hash,
        )

    def assemble_mixed_target(
        self,
        current: PluginShapeFreeCut,
        *,
        target_policy_version: int,
        authoritative_fragments: Sequence[PluginShapeFreeStoredFragment],
    ) -> PluginShapeFreeCut:
        self._check_cut(current)
        fragments = list(current.fragments)
        replaced: set[int] = set()
        for stored in authoritative_fragments:
            fid = stored.fragment_id
            if fid in replaced or not 0 <= fid < len(fragments):
                raise ValueError("authoritative fragment subset is malformed")
            raw = stored.raw_bytes()
            if len(raw) != self.fragment_numel(fid) * 4:
                raise ValueError("authoritative fragment geometry changed")
            fragments[fid] = raw
            replaced.add(fid)
        return PluginShapeFreeCut.create(
            self.layout.layout_hash,
            policy_version=target_policy_version,
            local_step_generation=0,
            fragments=fragments,
        )

    async def apply(
        self,
        group: Any,
        target: PluginShapeFreeCut,
        *,
        commit_token: str | None = None,
        skip_resident_fragments: bool = False,
        verified_fragments: Any = None,
        weight_version: int | None = None,
    ) -> int:
        del commit_token, verified_fragments, weight_version
        self._check_cut(target)
        resident = self.resident
        changed: dict[int, bytes] = {
            fid: target.fragments[fid]
            for fid in range(self.layout.fragments.num_fragments)
            if not skip_resident_fragments
            or resident is None
            or resident.fragment_hashes[fid] != target.fragment_hashes[fid]
        }
        hook = load_shape_free_hook()
        if not changed:
            self.resident = target
            return 0
        if hasattr(group, "apply_shape_free_fragments"):
            written = int(await group.apply_shape_free_fragments(self.plan, changed))
        elif hasattr(group, "run_plugin"):
            results = await group.run_plugin(hook.APPLY_SHAPE_FREE_FRAGMENTS, {"fragment_bytes": changed})
            written = sum(int(item) for item in (results or ()))
        else:
            raise RuntimeError(
                "shape-free plugin adapter requires group.apply_shape_free_fragments or group.run_plugin"
            )
        self.resident = target
        return written

    def relabel_local_progress(
        self,
        cut: PluginShapeFreeCut,
        *,
        policy_version: int,
        local_step_generation: int,
    ) -> PluginShapeFreeCut:
        self._check_cut(cut)
        return PluginShapeFreeCut.create(
            self.layout.layout_hash,
            policy_version=policy_version,
            local_step_generation=local_step_generation,
            fragments=cut.fragments,
        )

    def release(self, cut: PluginShapeFreeCut) -> int:
        del cut
        return 0


class MilesFullParameterRoleStream(FullParameterRoleStream):
    """Reference-backed full-parameter transport for one Miles trainable role."""

    stored_fragment_type = StoredAuthoritativeFragment

    # Owner-node sync (owner_nodes module): the owner node of every fragment
    # on a multi-node island, None on the driver path.
    owner_nodes: OwnerNodes | None = None

    @property
    def layout_mode(self) -> str:
        return LAYOUT_SHAPE_BOUND if self.config.shape_free is None else LAYOUT_SHAPE_FREE

    def _use_plugin_shape_free(self, group: Any) -> bool:
        if self.config.shape_free is None:
            return False
        if getattr(group, "prefer_shape_free_plugin", False):
            return True
        native_ready = (
            "shape_free_layout" in _local_transport_features()
            and hasattr(group, "full_parameter_partition_reports")
        )
        return not native_ready

    async def _initialize_adapter(self, group) -> tuple[Any, Any]:
        if self._use_plugin_shape_free(group):
            adapter, initial = await PluginShapeFreeAdapter.initialize(group, config=self.config)
            self.stored_fragment_type = PluginShapeFreeStoredFragment
            self.owner_nodes = None
            return adapter, initial
        adapter, initial = await self._initialize_miles_adapter(group)
        owners = tuple(plan.topology for plan in getattr(adapter, "plans", ()))
        self.owner_nodes = None if not owners else await discover_owner_nodes(
            group, owners, ray_module=self.ray_module,
            label=f"{self.config.role} learner {self.config.learner_id}")
        return adapter, initial

    async def _initialize_miles_adapter(self, group) -> tuple[MilesChunkedFullParameterAdapter, ReferencedPolicyCut]:
        return await MilesChunkedFullParameterAdapter.initialize(
            group,
            policy_version=0,
            algorithm=self.config.algorithm,
            stream_role=layout_stream_role(self.config.algorithm, self.config.role),
            components=(self.config.component,),
            minimum_fragments=self.config.expected_fragments,
            expected_fragments=self.config.expected_fragments,
            expected_layout_hash=self.config.expected_layout_hash,
            max_fragment_bytes=self.config.max_fragment_bytes,
            max_chunk_bytes=self.config.max_chunk_bytes,
            matrix_merge=self.config.matrix_merge,
            expert_subset=self.config.expert_subset,
            **(
                {}
                if self.config.shape_free is None
                else {"layout_mode": LAYOUT_SHAPE_FREE, "granularity": self.config.shape_free}
            ),
        )

    def _inbound_chunk_sink(self, sink) -> Any:
        if isinstance(sink, PluginShapeFreeSink):
            return PluginShapeFreeInboundChunkSink(sink)
        sink.owner_nodes = self.owner_nodes
        return MilesRayInboundChunkSink(sink)

    def _owner_encoded_push(self, candidate: RoleSubmissionCandidate, timings: dict[str, float]) -> Any:
        owners = self.owner_nodes
        client = self.client
        if (owners is None or self.error_feedback is not None
                or not callable(getattr(client, "push_codec", None))
                or not getattr(client, "push_codec_deterministic", False)):
            return None
        fragment_id = candidate.permit.fragment_id
        return self.adapter.encode_delta_on_owner(
            candidate.anchor, candidate.submission_cut, fragment_id,
            codec=client.push_codec(fragment_id), owner_nodes=owners, timings=timings,
            local_descriptor=candidate.local_descriptor)

    def _session_contract_hash(self, layout_hash: str) -> bytes:
        return role_stream_session_contract_hash(layout_hash, self.config)

    async def _prepare_group(self, group):
        # Diagnostics: host facts of the driver and of every trainer
        # rank, then one timed line per Miles group call.
        print_host_report(f"{self.config.role} driver learner {self.config.learner_id}")
        await report_rank_hosts(group, f"{self.config.role} learner {self.config.learner_id}")
        return timed_group(group, self.config.role)

    async def _report_rank_stats(self, phase: str) -> None:
        if isinstance(self.adapter, PluginShapeFreeAdapter):
            return
        await report_rank_stats(self.group, phase, self.config.role)
        if phase == "apply":  # read-only, off unless YETO_FULL_PARAMETER_MASTER_CHECK
            from .master_check import report_master_check

            await report_master_check(self.group, self.config.role)

    def _supports_deferred_capture(self) -> bool:
        if isinstance(self.adapter, PluginShapeFreeAdapter):
            return False
        return defer_capture_supported(self.group)

    def _supports_lazy_capture(self) -> bool:
        if isinstance(self.adapter, PluginShapeFreeAdapter):
            return False
        return lazy_capture_supported(self.group)

    def _supports_proof_without_model_check(self) -> bool:
        if isinstance(self.adapter, PluginShapeFreeAdapter):
            return False
        return optimizer_proof_without_model_check_supported(self.group)

    def _stored_fragment_verifier(self, group) -> StoredFragmentVerifier | None:
        if isinstance(self.adapter, PluginShapeFreeAdapter):
            return None
        # Verify-ahead: Miles' own prepare check
        # (verify_stored_fragment_chunks) on a background thread; the apply
        # names the checked fragments (Miles transport feature verified_apply).
        if not verified_apply_supported(group):
            return None
        verifier = StoredFragmentVerifier(ray_module=self.ray_module)
        verifier.owner_nodes = self.owner_nodes
        return verifier

    async def _optimizer_states(self) -> tuple[Any, ...] | None:
        method = getattr(self.group, "full_parameter_optimizer_states", None)
        if method is None:
            return None
        return tuple(await method(**self._proof_kwargs()))

    def _check_optimizer_transition(self, before, after, *, target_policy_version: int) -> None:
        validate_optimizer_apply_transition(
            before,
            after,
            role=self.config.role,
            base_policy_version=self.transport_version,
            base_local_generation=self.local_generation,
            target_policy_version=target_policy_version,
        )

    async def _install_routed_token_counter(self, group, adapter) -> None:
        # A Kimi-K3.1 split layer's trainable experts (``.experts.trainable.``, named by slot)
        # pass the partition check but carry no routed-token tag (``expert_of``): no token weights.
        if (check_expert_partition(adapter.layout.specs, subset=self.config.expert_subset) is None
                or not any(is_expert_parameter(spec.name) for spec in adapter.layout.specs)):
            raise ValueError(
                f"{self.config.role}: expert token weights need a mixture-of-experts layout"
            )
        hooked = await group.run_plugin(INSTALL_ROUTED_TOKEN_COUNTER)
        if not any(hooked):
            raise RuntimeError(f"{self.config.role}: no rank holds a top-k MoE router to count")

    async def _drain_routed_tokens(self) -> RoutedTokens:
        """Tokens every rank routed since the previous drain, summed."""

        total = RoutedTokens()
        for per_rank in await self.group.run_plugin(DRAIN_ROUTED_TOKEN_COUNTS):
            total = total + RoutedTokens.from_mapping(
                {int(layer): row for layer, row in per_rank.items()}
            )
        return total

    def _recovery_island(self, group, adapter, *, recovering: bool):
        from yeto.rl.adapters.miles.full_parameter.peer_recovery import MilesRankShards
        from yeto.rl.engine.stream_recovery import recovery_island

        # MilesRankShards captures, so this is the capturing island
        shards = MilesRankShards(group, adapter.layout.layout_hash)
        return recovery_island(self, shards, asyncio.get_running_loop(), recovering=recovering)


def validate_optimizer_apply_transition(
    before: tuple[Any, ...],
    after: tuple[Any, ...],
    *,
    role: str,
    base_policy_version: int | None,
    base_local_generation: int | None,
    target_policy_version: int,
) -> None:
    """A global apply may only move the policy version and reset the local
    step generation; every other Adam field must be bit-identical. A base of
    None is not checked (the first apply after a peer snapshot restore)."""
    if not before or len(before) != len(after):
        raise RuntimeError("global apply returned incomplete Adam evidence")
    volatile = {"installed_policy_version", "local_step_generation"}
    for old, new in zip(before, after, strict=True):
        old_values = vars(old)
        new_values = vars(new)
        if (
            set(old_values) != set(new_values)
            or old.role != role
            or new.role != role
            or base_policy_version is not None and old.installed_policy_version != base_policy_version
            or base_local_generation is not None and old.local_step_generation != base_local_generation
            or new.installed_policy_version != target_policy_version
            or new.local_step_generation != 0
            or any(
                old_values[name] != new_values[name]
                for name in old_values.keys() - volatile
            )
        ):
            raise RuntimeError("global apply changed local Adam state")
