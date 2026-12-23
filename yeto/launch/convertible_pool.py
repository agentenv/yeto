"""Cloud and bare-metal binding of a convertible pool.

A launch whose ``--gpu`` islands are all declared ``--rl-node-class
islandM=convertible`` runs as a convertible pool: every island boots as a
rollout node, and the head's trainer loop (:mod:`.trainer_loop`) converts the
best node to trainer when a wave of samples is waiting, then back
(:mod:`yeto.rl.engine.convertible_remote`). The declaration is the switch: the
trainer loop runs without ``--rl-trainer-scheduler``, no island is held back,
and ``T_s`` starts at :data:`DEFAULT_CONVERT_START_SECONDS` until a conversion is
measured.

Two backends implement :class:`ConvertibleBackend`:

* :class:`ModalConvertibleBackend` (``modal:`` islands): drives nodes through
  ``modal-volume://`` or ``s3://`` checkpoint stores (preserved unchanged).
* :class:`~.ssh_convertible_pool.SshConvertibleBackend` (``ssh:`` islands):
  drives own bare-metal SSH inventories with a mandatory shared ``lease_store``,
  ``EnginePool.drain_engine``, deterministic container lifecycle, GPU VRAM
  zeroing verification, and published policy checksum validation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from yeto.rl.engine.convertible import NodeProfile, NodeSpec, TrainerNeeds
from yeto.rl.engine.convertible_remote import ConvertibleGate, ConvertibleIslands, write_pool_backlog
from yeto.rl.engine.sample_buffer import (
    BUFFER_DIR,
    INDEX,
    CommittedBacklog,
    FileSampleBuffer,
    merge_shards,
    shard_lengths,
    trainable_backlog,
)
from yeto.rl.engine.sample_roles import convertible_islands, node_name
from yeto.rl.engine.trainer_remote import RemoteTrainerLifecycle, StoreCutLog, consumed_watermark

DEFAULT_CONVERT_START_SECONDS = 60.0
MIRROR_DIR = "buffer-mirror"
PARAMETER_SOURCE_DOMAIN = "modal"  # the modal-volume:// or s3:// store holds the cuts


@runtime_checkable
class ConvertibleBackend(Protocol):
    """Pluggable backend protocol for a convertible pool (Modal, SSH bare-metal)."""

    cloud: str

    def check(self, args: Any) -> None: ...

    def node_profiles(self, args: Any, nodes: Sequence[NodeSpec]) -> list[NodeProfile]: ...

    def trainer_needs(self, args: Any, precision: str) -> TrainerNeeds: ...

    def binding(
        self,
        args: Any,
        *,
        journal_dir: Path,
        nodes: Sequence[NodeSpec],
        precision: str,
        files: Any = None,
    ) -> Any: ...


def enabled(args: Any) -> bool:
    from yeto.rl.engine.sample_roles import is_convertible_pool

    return is_convertible_pool(args)


class ModalConvertibleBackend:
    """Modal convertible pool backend (``modal-volume://`` or ``s3://``)."""

    cloud = "modal"

    def check(self, args: Any) -> None:
        """Refuse a Modal convertible pool the head cannot drive (before any launch)."""
        from yeto.gpu_spec import parse_gpu_spec

        if getattr(args, "rl_trainer_island", None) is not None:
            raise SystemExit("--rl-trainer-island: a convertible pool holds no trainer island back; "
                             "a convertible node becomes the trainer")
        specs = parse_gpu_spec(args.gpu)
        islands = convertible_islands(args)
        if len(specs) < 2 or islands != list(range(len(specs))):
            raise SystemExit("--rl-node-class islandM=convertible: a convertible pool declares every "
                             f"--gpu island convertible, at least two (got {len(specs)} island(s), "
                             f"convertible {islands})")
        clouds = sorted({s.cloud for s in specs})
        if clouds != ["modal"]:
            raise SystemExit(f"a convertible pool needs Modal islands (got {clouds}): the head drives "
                             "the nodes through a modal-volume:// or s3:// checkpoint store; sky is not bound yet")
        from .storage import is_object_store_uri

        store = str(getattr(args, "rl_checkpoint_store", None) or "")
        if not (store.startswith("modal-volume://") or is_object_store_uri(store)):
            raise SystemExit("a convertible pool needs a modal-volume:// or s3:// --rl-checkpoint-store: "
                             "the buffer, the cuts and the node channels live there")

    def node_profiles(self, args: Any, nodes: Sequence[NodeSpec]) -> list[NodeProfile]:
        """The declared profile of every convertible node, from its ``--rl-node-class``
        entry (``nodes``: ``trainer_loop.node_specs``) and the island's ``--gpu`` entry
        (GPU type, count, memory, network domain)."""
        from yeto.gpu_spec import parse_gpu_spec
        from yeto.memory_estimate import gpu_capacity_gib

        declared = {s.name: s for s in nodes}
        specs = parse_gpu_spec(args.gpu)
        out = []
        for m in convertible_islands(args):
            spec, node = specs[m], declared[node_name(m)]
            gpu = str(spec.gpu).rstrip("!")
            domain = spec.cloud if not getattr(spec, "region", None) else f"{spec.cloud}/{spec.region}"
            out.append(NodeProfile(node.name, spot=node.spot, precision=node.precision, gpu=gpu,
                                   gpus=int(spec.gpus_per_node), gpu_memory_gb=gpu_capacity_gib(gpu),
                                   domain=domain))
        return out

    def trainer_needs(self, args: Any, precision: str) -> TrainerNeeds:
        """Precision, GPUs and memory a trainer node needs; the memory is the launch's
        per-GPU estimate (None when not estimated: level 1 then checks spot and
        precision only)."""
        from yeto.gpu_spec import parse_gpu_spec
        from yeto.memory_estimate import estimate_for_launch

        specs = parse_gpu_spec(args.gpu)
        peaks = []
        for spec in specs:
            try:
                est = estimate_for_launch(args, spec, margin=1.0)
            except Exception:  # noqa: BLE001 - an estimate is optional input of level 1
                est = {}
            if est.get("estimated") and est.get("peak_gib") is not None:
                peaks.append(float(est["peak_gib"]))
        gpus = int(getattr(args, "actor_num_gpus_per_node", 0) or specs[0].gpus_per_node)
        return TrainerNeeds(precision=precision, memory_gb=max(peaks) if peaks else None,
                            gpus=gpus, domains=(PARAMETER_SOURCE_DOMAIN,))

    def binding(self, args: Any, *, journal_dir: Path, nodes: Sequence[NodeSpec], precision: str,
                files: Any = None) -> Any:
        """The :class:`~.trainer_island.CloudTrainerBinding` of a Modal convertible pool."""
        from .storage import (
            MODAL_CHECKPOINT_STORE_MOUNT, is_object_store_uri, modal_checkpoint_store, store_client_environ,
        )
        from .trainer_island import CloudTrainerBinding, MirrorStore, ModalVolumeFiles, head_store_objects

        if files is None:
            store = str(getattr(args, "rl_checkpoint_store", None) or "")
            if is_object_store_uri(store):  # s3://: the head reads the store by object key
                files = head_store_objects(store, store_client_environ(args))
            else:
                volume, mount = modal_checkpoint_store(args)
                files = ModalVolumeFiles(volume, mount[len(MODAL_CHECKPOINT_STORE_MOUNT):])
        poll_s = float(getattr(args, "rl_trainer_command_poll_seconds", None) or 5.0)
        islands = ConvertibleIslands(files, self.node_profiles(args, nodes), self.trainer_needs(args, precision),
                                     poll_s=poll_s)
        cuts = StoreCutLog(files)
        mirror = MirrorStore(Path(journal_dir) / MIRROR_DIR, files, [f"{BUFFER_DIR}/{INDEX}"])
        lifecycles: list[RemoteTrainerLifecycle] = []

        def lifecycle(first: int) -> RemoteTrainerLifecycle:
            lifecycles.append(RemoteTrainerLifecycle(islands, files, first_incarnation=first,
                                                     poll_s=poll_s))
            return lifecycles[-1]

        def watermark() -> int:
            return consumed_watermark(cuts, lifecycles[-1] if lifecycles else None)

        def wrap(scheduler: Any, record: Callable[..., None]) -> ConvertibleGate:
            islands.record = record
            return ConvertibleGate(scheduler, islands)

        buffer = CommittedBacklog(FileSampleBuffer(mirror, batch_size=int(args.rollout_batch_size)),
                                  watermark)
        return CloudTrainerBinding(
            lifecycle=lifecycle,
            buffer=MergedBacklog(files, tuple(n.name for n in islands.nodes), buffer,
                                 max_policy_age=int(getattr(args, "rl_max_policy_age", 0) or 0)),
            cuts=cuts, release_orphan=islands.release_incarnation, data_ended=islands.data_ended,
            start_events=islands.start_events, wrap_scheduler=wrap, on_finished=islands.finish)


_MODAL_BACKEND = ModalConvertibleBackend()


def backend_for(args: Any) -> ConvertibleBackend:
    """Resolve the :class:`ConvertibleBackend` for ``args`` (``modal`` or ``ssh``)."""
    from yeto.gpu_spec import parse_gpu_spec

    specs = parse_gpu_spec(args.gpu)
    clouds = sorted({s.cloud for s in specs})
    if clouds == ["modal"]:
        return _MODAL_BACKEND
    if clouds == ["ssh"]:
        from .ssh_convertible_pool import SshConvertibleBackend

        return SshConvertibleBackend()
    raise SystemExit(
        f"a convertible pool needs Modal or SSH bare-metal islands (got {clouds}): "
        "Modal drives nodes through modal-volume:// or s3://, and SSH requires an "
        "inventory with a shared lease_store; sky is not bound yet"
    )


def check(args: Any) -> None:
    """Refuse a convertible pool the head cannot drive (before any launch)."""
    from yeto.gpu_spec import parse_gpu_spec

    if getattr(args, "rl_trainer_island", None) is not None:
        raise SystemExit("--rl-trainer-island: a convertible pool holds no trainer island back; "
                         "a convertible node becomes the trainer")
    specs = parse_gpu_spec(args.gpu)
    islands = convertible_islands(args)
    if len(specs) < 2 or islands != list(range(len(specs))):
        raise SystemExit("--rl-node-class islandM=convertible: a convertible pool declares every "
                         f"--gpu island convertible, at least two (got {len(specs)} island(s), "
                         f"convertible {islands})")
    backend_for(args).check(args)


def node_profiles(args: Any, nodes: Sequence[NodeSpec]) -> list[NodeProfile]:
    """The declared profile of every convertible node for the selected backend."""
    return backend_for(args).node_profiles(args, nodes)


def trainer_needs(args: Any, precision: str) -> TrainerNeeds:
    """Precision, GPUs and memory a trainer node needs for the selected backend."""
    return backend_for(args).trainer_needs(args, precision)


@dataclass
class MergedBacklog:
    """The head's buffer view of a pool: merge the node shards into the index (the
    head is its only writer), then count from the committed watermark.

    Only samples the trainer can train count (behavior version at most
    ``max_policy_age`` behind ``current_version``): a node that has not converted
    since keeps generating with the version it last served, and the trainer
    passes over its older samples (the sample-age gate), so they must not start a trainer."""

    files: Any
    nodes: tuple[str, ...]
    inner: CommittedBacklog
    max_policy_age: int
    clock: Callable[[], float] = time.time

    def backlog(self, current_version: int) -> Any:
        """The trainable backlog; also written for the nodes (``write_pool_backlog``:
        a node does not start a round while it is at the node's cap)."""
        # read before the merge: a group appended in between is merged and counted
        # again by the nodes (the cap errs on the side of waiting)
        counted = shard_lengths(self.files, self.nodes)
        merge_shards(self.files, self.nodes)
        stats = trainable_backlog(self.inner.backlog(current_version), current_version,
                                  int(self.max_policy_age), self.inner.buffer.batch_size)
        write_pool_backlog(self.files, groups=stats.samples, version=current_version,
                           at=self.clock(), shards=counted)
        return stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def binding(args: Any, *, journal_dir: Path, nodes: Sequence[NodeSpec], precision: str,
            files: Any = None) -> Any:
    """The :class:`~.trainer_island.CloudTrainerBinding` of a convertible pool.
    ``nodes``: the declared node classes; ``precision``: the trainer's; ``files``
    replaces the remote store in tests."""
    return backend_for(args).binding(args, journal_dir=journal_dir, nodes=nodes,
                                     precision=precision, files=files)
