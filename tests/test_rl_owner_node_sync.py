"""Owner-node sync of a multi-node full-parameter island (``full_parameter.owner_nodes``).

The switch, the discovery fallbacks and the codec run everywhere. The Ray tests
start a two-node local Ray cluster (``ray.cluster_utils.Cluster``: a head node
that runs the driver and a second node with its own object store) and need
Miles (``--run-ray-local``, Miles importable): owner rank 0 lives on the head,
owner rank 1 on the second node.
"""

from __future__ import annotations

# ruff: noqa: I001 -- install the optional bridge stub before Miles import.

import asyncio
import os
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yeto.fragments import Fragment, FragmentLayout
from yeto.protocol import (
    DTYPE_F32,
    DTYPE_F32_PUSH_BF16,
    DTYPE_F32_PUSH_I4,
    DTYPE_F32_PUSH_I8,
    DTYPE_F32_PUSH_Q4,
    DTYPE_FLAG_TENSOR_BLOCKS,
    SyncerClient,
)
from yeto.rl.adapters.miles.full_parameter import owner_nodes as owner_sync
from yeto.rl.adapters.miles.full_parameter.owner_nodes import (
    OWNER_NODE_SYNC_ENV,
    OWNER_PUT_INFLIGHT_ENV,
    OwnerNodes,
    discover_owner_nodes,
    owner_node_sync_enabled,
    owner_put_inflight,
)

ALL_DTYPES = (
    DTYPE_F32,
    DTYPE_F32_PUSH_BF16,
    DTYPE_F32_PUSH_I8,
    DTYPE_F32_PUSH_Q4,
    DTYPE_F32_PUSH_I4,
    DTYPE_F32_PUSH_I8 | DTYPE_FLAG_TENSOR_BLOCKS,
    DTYPE_F32_PUSH_Q4 | DTYPE_FLAG_TENSOR_BLOCKS,
    DTYPE_F32_PUSH_I4 | DTYPE_FLAG_TENSOR_BLOCKS,
)


# -- everywhere ------------------------------------------------------------------


def _client(layout, dtype, **kwargs) -> SyncerClient:
    return SyncerClient(("unused", 0), 0, layout, dtype=dtype, num_streams=1, **kwargs)


def _f32_parts(numel: int, seed: int) -> list[bytes]:
    values = np.random.default_rng(seed).standard_normal(numel).astype(np.float32)
    cut = numel // 3
    return [values[:cut].tobytes(), values[cut:].tobytes()]


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_a_pickled_push_codec_encodes_the_bytes_the_client_streams(dtype):
    layout = FragmentLayout([Fragment(1, [("a", 300), ("b", 212), ("c", 77)])])
    client = _client(layout, dtype)
    codec = pickle.loads(pickle.dumps(client.push_codec(0)))
    parts = _f32_parts(layout.fragments[0].numel, 3)
    expected, streamed = client._push_wire_parts(0, list(parts))
    streamed = b"".join(bytes(part) for part in streamed)
    encoded = codec.encode(0, list(parts))
    assert encoded.nbytes == expected == len(streamed)
    assert b"".join(encoded.parts) == streamed
    assert encoded.push_base == client._push_base
    if client.can_encode_ahead:
        assert client.encode_push_parts(0, list(parts)) == encoded
    assert client.push_codec_deterministic


def test_stochastic_int4_is_not_a_deterministic_codec():
    layout = FragmentLayout([Fragment(1, [("a", 256)])])
    assert not _client(layout, DTYPE_F32_PUSH_I4, push_i4_stochastic_seed=1).push_codec_deterministic
    assert _client(layout, DTYPE_F32_PUSH_I8, push_i4_stochastic_seed=1).push_codec_deterministic


def test_switch_and_inflight_bound_parse(monkeypatch):
    monkeypatch.delenv(OWNER_NODE_SYNC_ENV, raising=False)
    assert owner_node_sync_enabled()
    for value in ("0", "off", "False", "no"):
        monkeypatch.setenv(OWNER_NODE_SYNC_ENV, value)
        assert not owner_node_sync_enabled()
    monkeypatch.setenv(OWNER_NODE_SYNC_ENV, "1")
    assert owner_node_sync_enabled()
    monkeypatch.delenv(OWNER_PUT_INFLIGHT_ENV, raising=False)
    assert owner_put_inflight() == 4
    monkeypatch.setenv(OWNER_PUT_INFLIGHT_ENV, "0")
    with pytest.raises(ValueError, match=OWNER_PUT_INFLIGHT_ENV):
        owner_put_inflight()


class _Group:
    def __init__(self, rows=None, error=None):
        self.rows, self.error, self.calls = rows, error, 0

    async def run_plugin(self, name, kwargs):
        self.calls += 1
        assert name == owner_sync.RANK_NODE and kwargs == {}
        if self.error is not None:
            raise self.error
        return self.rows


def test_discovery_keeps_the_driver_path_when_off_or_without_real_ray(monkeypatch, capsys):
    group = _Group(rows=[])
    monkeypatch.setenv(OWNER_NODE_SYNC_ENV, "0")
    assert asyncio.run(discover_owner_nodes(group, ("t0",), label="actor")) is None
    assert group.calls == 0
    assert f"{OWNER_NODE_SYNC_ENV}=0" in capsys.readouterr().err
    monkeypatch.delenv(OWNER_NODE_SYNC_ENV)
    # a test stand-in for Ray, or a group without run_plugin
    assert asyncio.run(discover_owner_nodes(group, ("t0",), ray_module=SimpleNamespace(put=None))) is None
    assert asyncio.run(discover_owner_nodes(object(), ("t0",))) is None
    assert group.calls == 0


def test_an_island_on_one_node_is_not_owner_synced():
    owners = OwnerNodes("n0", {"t0": "n0", "t1": "n0"})
    assert not owners.multi_node
    assert OwnerNodes("n0", {"t0": "n0", "t1": "n1"}).multi_node
    with pytest.raises(RuntimeError, match="no Ray node"):
        owners.node_of("t2")


def test_miles_role_stream_pushes_on_the_owner_only_with_a_deterministic_codec():
    pytest.importorskip("miles")
    sys.modules.setdefault("yeto.rl.adapters.miles.models.deepseek_v4.bridge",
                           types.SimpleNamespace(ensure_deepseek_v4_bridge=lambda: None))
    from yeto.rl.adapters.miles.full_parameter.role_stream import MilesFullParameterRoleStream

    calls = []

    class Adapter:
        def encode_delta_on_owner(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "encoded"

    layout = FragmentLayout([Fragment(1, [("a", 256)])])
    candidate = SimpleNamespace(permit=SimpleNamespace(fragment_id=0), anchor="anchor",
                                submission_cut="cut", local_descriptor=None)
    stream = SimpleNamespace(owner_nodes="owners", error_feedback=None, adapter=Adapter(),
                             client=_client(layout, DTYPE_F32_PUSH_I4))
    push = MilesFullParameterRoleStream._owner_encoded_push
    assert push(stream, candidate, {}) == "encoded"
    ((args, kwargs),) = calls
    assert args == ("anchor", "cut", 0) and kwargs["owner_nodes"] == "owners"
    assert kwargs["codec"] == stream.client.push_codec(0)
    for change in ({"owner_nodes": None}, {"error_feedback": object()},
                   {"client": _client(layout, DTYPE_F32_PUSH_I4, push_i4_stochastic_seed=2)},
                   {"client": object()}):
        assert push(SimpleNamespace(**{**vars(stream), **change}), candidate, {}) is None
    assert len(calls) == 1


# -- two-node Ray cluster ----------------------------------------------------------


@pytest.fixture(scope="module")
def two_nodes():
    pytest.importorskip("miles")
    ray = pytest.importorskip("ray")
    from ray.cluster_utils import Cluster

    sys.modules.setdefault("yeto.rl.adapters.miles.models.deepseek_v4.bridge",
                           types.SimpleNamespace(ensure_deepseek_v4_bridge=lambda: None))
    root = str(Path(__file__).resolve().parents[1])
    paths = [root, *(p for p in sys.path if p and "site-packages" not in p and Path(p).is_dir())]
    saved = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join([*paths, *([saved] if saved else [])])
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 2})
    worker = cluster.add_node(num_cpus=2)
    ray.init(address=cluster.address, include_dashboard=False, log_to_driver=False)
    try:
        cluster.wait_for_nodes()
        head = ray.get_runtime_context().get_node_id()
        other = worker.node_id
        assert head != other
        yield ray, head, other
    finally:
        ray.shutdown()
        cluster.shutdown()
        if saved is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = saved


def _locations(ray, references) -> set[str]:
    from ray.experimental import get_object_locations

    found = get_object_locations(list(references))
    return {node for row in found.values() for node in row["node_ids"]}


# 256 KiB chunks: above Ray's 100 KiB inline limit, so each chunk is a
# plasma object with a node location (a smaller one lives in its owner's memory).
CHUNK = 64 << 10


def _adapter():
    from miles.backends.megatron_utils.full_parameter_state import (
        FullParameterShardManifest,
        FullParameterShardSpec,
        FullParameterTopology,
        _layout_hash,
    )

    from yeto.rl.adapters.miles.models.chunked_full_parameter import MilesChunkedFullParameterAdapter
    from yeto.rl.local_learner import ComponentIdentity

    def manifest(rank: int, sizes):
        owner = FullParameterTopology(tp_rank=0, tp_size=1, pp_rank=rank, pp_size=2, ep_rank=0, ep_size=1,
                                      cp_rank=0, cp_size=1, dp_rank=0, dp_size=1)
        specs = tuple(sorted(
            FullParameterShardSpec(role="actor", shard_id=owner.shard_id, name=f"layers.{rank}.p{index}",
                                   shape=(size,), dtype="float32", numel=size)
            for index, size in enumerate(sizes)))
        return FullParameterShardManifest(owner, "actor", _layout_hash(owner, specs), specs)

    return MilesChunkedFullParameterAdapter.create(
        (manifest(0, (2 * CHUNK, CHUNK)), manifest(1, (3 * CHUNK, CHUNK))),
        algorithm="grpo", components=(ComponentIdentity("actor", "a" * 40, "b" * 64),),
        minimum_fragments=2, max_fragment_bytes=12 * CHUNK, max_chunk_bytes=4 * CHUNK)


def _cut(adapter, owners, *, seed, policy_version, generation):
    """A cut whose chunks each owner rank stored on its own node (as Miles does)."""
    import torch
    from miles.backends.megatron_utils.full_parameter_state import (
        FullParameterChunkDescriptor,
        FullParameterChunkedShardState,
        FullParameterFragmentDescriptor,
        _chunk_hash,
        _fragment_hasher,
        _tensor_bytes,
    )
    from miles.ray.full_parameter_transport import FullParameterChunkedCut

    generator = torch.Generator().manual_seed(seed)
    shards = []
    for plan in adapter.plans:
        put = owners.ray_for(plan.topology).put
        descriptors, refs = [], []
        for fragment in plan.fragments:
            value = torch.randn(fragment.numel, generator=generator, dtype=torch.float32)
            digest = _fragment_hasher(fragment.fragment_id, adapter.layout.layout_hash, plan.plan_hash)
            chunks, chunk_refs = [], []
            step = adapter.max_chunk_bytes // 4
            for index, start in enumerate(range(0, value.numel(), step)):
                chunk = value[start:start + step].clone().contiguous()
                digest.update(_tensor_bytes(chunk))
                chunks.append(FullParameterChunkDescriptor(index, start, chunk.numel(), _chunk_hash(
                    fragment.fragment_id, index, start, chunk,
                    parameter_layout_hash=adapter.layout.layout_hash, plan_hash=plan.plan_hash)))
                chunk_refs.append(put(chunk))
            descriptors.append(FullParameterFragmentDescriptor(fragment.fragment_id, value.numel(),
                                                               digest.hexdigest(), tuple(chunks)))
            refs.append(chunk_refs)
        shards.append(FullParameterChunkedShardState(policy_version, generation, plan.topology,
                                                     adapter.layout.layout_hash, plan.plan_hash,
                                                     tuple(descriptors), refs))
    cut = FullParameterChunkedCut(policy_version, generation, adapter.layout.layout_hash,
                                  tuple(sorted(shards, key=lambda state: state.topology)))
    return adapter.validate_cut(cut, policy_version, generation)


def _owners(ray, adapter, head, other) -> OwnerNodes:
    from dataclasses import asdict

    rows = [{"node_id": node, "topology": asdict(plan.topology)}
            for plan, node in zip(adapter.plans, (head, other), strict=True)]
    owners = asyncio.run(discover_owner_nodes(_Group(rows=rows), tuple(p.topology for p in adapter.plans)))
    assert owners is not None and owners.driver_node == head
    return owners


def _payload(seed: int, numel: int) -> bytes:
    return np.random.default_rng(seed).standard_normal(numel).astype(np.float32).tobytes()


def _stream_in(sink, fragment_id: int, version: int, payload: bytes):
    """One BCAST through the streaming Ray sink, as the syncer client drives it."""
    from yeto.protocol import MSG_BCAST_FRAGMENT
    from yeto.rl.adapters.miles.full_parameter.inbound_sink import MilesRayInboundChunkSink

    inbound = MilesRayInboundChunkSink(sink)
    transaction = inbound.begin_message(1, len(payload) + 64)
    inbound.bind_fragment(transaction, MSG_BCAST_FRAGMENT, fragment_id, version, len(payload))
    for start in range(0, len(payload), 300_001):
        inbound.consume_chunk(transaction, start, payload[start:start + 300_001])
    return inbound.finish_message(transaction).data


@pytest.mark.ray_local
def test_discovery_locates_the_owner_ranks_and_refuses_unlocated_ones(two_nodes):
    ray, head, other = two_nodes
    adapter = _adapter()
    owners = _owners(ray, adapter, head, other)
    assert owners.multi_node and set(owners.nodes) == {head, other}
    # every owner on the driver's node: the driver path
    from dataclasses import asdict

    rows = [{"node_id": head, "topology": asdict(plan.topology)} for plan in adapter.plans]
    topologies = tuple(p.topology for p in adapter.plans)
    assert asyncio.run(discover_owner_nodes(_Group(rows=rows), topologies)) is None
    assert asyncio.run(discover_owner_nodes(_Group(rows=rows[:1]), topologies)) is None
    assert asyncio.run(discover_owner_nodes(_Group(error=RuntimeError("no plugin")), topologies)) is None


@pytest.mark.ray_local
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_owner_node_anchors_and_pushes_equal_the_driver_path_byte_for_byte(two_nodes, dtype):
    import hashlib

    from yeto.rl.adapters.miles.models.chunked_full_parameter import StoredFragmentVerifier

    ray, head, other = two_nodes
    adapter = _adapter()
    owners = _owners(ray, adapter, head, other)
    initial = _cut(adapter, owners, seed=1, policy_version=0, generation=0)
    local = _cut(adapter, owners, seed=2, policy_version=0, generation=1)
    client = _client(adapter.layout.fragments, dtype)
    count = adapter.layout.fragments.num_fragments
    owner_of = {fragment.fragment_id: plan.topology for plan in adapter.plans for fragment in plan.fragments}
    remote_fragments = [f for f in range(count) if owners.node_of(owner_of[f]) == other]
    assert remote_fragments and len(remote_fragments) < count

    driver_sink = adapter.fragment_sink(initial)
    owner_sink = adapter.fragment_sink(initial)
    owner_sink.owner_nodes = owners
    verifier = StoredFragmentVerifier()
    verifier.owner_nodes = owners
    for fragment_id in range(count):
        payload = _payload(100 + fragment_id, adapter.layout.fragments.fragments[fragment_id].numel)
        driver = driver_sink(fragment_id, 1, payload)
        # both inbound paths: the bounded payload store and the streaming sink
        stored = owner_sink(fragment_id, 1, payload)
        streamed = _stream_in(owner_sink, fragment_id, 2, payload)
        assert stored.descriptor == driver.descriptor == streamed.descriptor
        assert stored.wire_payload_hash == driver.wire_payload_hash == hashlib.sha256(payload).hexdigest()
        node = owners.node_of(owner_of[fragment_id])
        ray.wait(list(stored.refs) + list(streamed.refs), num_returns=len(stored.refs) * 2, fetch_local=False)
        # node 0 holds no anchor of the other node's owner
        assert _locations(ray, stored.refs) == {node}
        assert _locations(ray, streamed.refs) == {node}
        assert verifier.submit(stored).result() is True
        assert [ray.get(r).tolist() for r in stored.refs] == [ray.get(r).tolist() for r in driver.refs]

        # the push: subtraction, hashes and encoding on the owner node
        timings: dict[str, float] = {}
        anchor = owner_sink(fragment_id, 3, payload)  # not read on the driver above
        remote = adapter.encode_delta_on_owner(anchor, local, fragment_id, codec=client.push_codec(fragment_id),
                                               owner_nodes=owners, timings=timings)
        if fragment_id in remote_fragments:
            # the anchor was not fetched to node 0 for the delta
            assert _locations(ray, anchor.refs) == {other}
        assert {"delta_s", "produce_s", "owner_s"} <= set(timings)
        # the driver path: Miles' delta parts on the driver, encoded by the client
        expected, parts = client._push_wire_parts(
            fragment_id, list(adapter.delta_parts_from_authoritative(driver, local, fragment_id)()))
        old = b"".join(bytes(part) for part in parts)
        assert remote.nbytes == expected
        assert b"".join(remote.parts) == old
        assert remote.push_base == client._push_base and remote.fragment_id == fragment_id
    del verifier


@pytest.mark.ray_local
def test_a_remote_fragment_local_chunks_stay_off_node_zero_while_its_delta_is_encoded(two_nodes):
    ray, head, other = two_nodes
    adapter = _adapter()
    owners = _owners(ray, adapter, head, other)
    initial = _cut(adapter, owners, seed=5, policy_version=0, generation=0)
    local = _cut(adapter, owners, seed=6, policy_version=0, generation=1)
    sink = adapter.fragment_sink(initial)
    sink.owner_nodes = owners
    client = _client(adapter.layout.fragments, DTYPE_F32_PUSH_I4)
    for shard in local.transport_cut.shards:
        if owners.node_of(shard.topology) != other:
            continue
        for descriptor, refs in zip(shard.fragments, shard.chunk_refs, strict=True):
            fragment_id = descriptor.fragment_id
            anchor = sink(fragment_id, 1, _payload(fragment_id, descriptor.numel))
            adapter.encode_delta_on_owner(anchor, local, fragment_id, codec=client.push_codec(fragment_id),
                                          owner_nodes=owners)
            assert _locations(ray, refs) == {other}
            assert _locations(ray, anchor.refs) == {other}


@pytest.mark.ray_local
def test_a_bad_owner_chunk_fails_the_owner_check_and_the_push(two_nodes):
    import torch

    from yeto.rl.adapters.miles.models.chunked_full_parameter import StoredFragmentVerifier

    ray, head, other = two_nodes
    adapter = _adapter()
    owners = _owners(ray, adapter, head, other)
    initial = _cut(adapter, owners, seed=7, policy_version=0, generation=0)
    local = _cut(adapter, owners, seed=8, policy_version=0, generation=1)
    sink = adapter.fragment_sink(initial)
    sink.owner_nodes = owners
    shard = next(s for s in local.transport_cut.shards if owners.node_of(s.topology) == other)
    fragment_id = shard.fragments[0].fragment_id
    stored = sink(fragment_id, 1, _payload(9, shard.fragments[0].numel))
    corrupt = owners.ray_for(shard.topology).put(torch.full((shard.fragments[0].chunks[0].numel,), 7.0))
    bad = type(stored)(**{**{k: getattr(stored, k) for k in stored.__dataclass_fields__},
                          "refs": [corrupt, *stored.refs[1:]], "verification": None})
    verifier = StoredFragmentVerifier()
    verifier.owner_nodes = owners
    with pytest.raises(Exception, match="hash changed"):
        verifier.submit(bad).result()
    client = _client(adapter.layout.fragments, DTYPE_F32_PUSH_I4)
    with pytest.raises(Exception, match="hash changed"):
        adapter.encode_delta_on_owner(bad, local, fragment_id, codec=client.push_codec(fragment_id),
                                      owner_nodes=owners)


# -- the role stream's push paths --------------------------------------------------


def _owner_stream(dtype_name: str, owner: bool):
    """test_push_prefetch's Miles role stream; with ``owner`` its pushes come from
    a stand-in owner node that runs the codec over the same delta parts."""
    from test_push_prefetch import _stream

    stream = _stream(dtype_name)
    if owner:
        calls = stream.owner_calls = []

        def encode_delta_on_owner(anchor, cut, fragment_id, *, codec, owner_nodes, timings=None,
                                  local_descriptor=None):
            calls.append(fragment_id)
            parts = stream.adapter.delta_parts_from_authoritative(anchor, cut, fragment_id)()
            return pickle.loads(pickle.dumps(codec)).encode(fragment_id, parts, timings=timings)

        stream.adapter.encode_delta_on_owner = encode_delta_on_owner
        stream.owner_nodes = object()
    return stream


@pytest.mark.parametrize("dtype_name", ["f32", "bf16", "int8", "int4", "int4-log"])
def test_role_stream_pushes_from_the_owner_send_the_driver_path_bytes(dtype_name):
    from test_push_prefetch import _candidate

    driver, owner = _owner_stream(dtype_name, False), _owner_stream(dtype_name, True)
    cut, anchor = SimpleNamespace(shift=0.25), object()
    driver.push_candidate(_candidate(driver, 1, cut, anchor))
    owner.push_candidate(_candidate(owner, 1, cut, anchor))
    assert owner.owner_calls == [0]
    assert driver.client.sent == owner.client.sent and owner.client.sent
    if owner.encodes_ahead:
        candidate = _candidate(owner, 2, cut, anchor)
        owner.push_candidate(candidate, owner.prepare_push(candidate))
        driver.push_candidate(_candidate(driver, 2, cut, anchor))
        assert owner.owner_calls == [0, 1]
        assert driver.client.sent == owner.client.sent


def test_error_feedback_keeps_the_push_delta_on_the_driver():
    from test_push_prefetch import _candidate, _stream

    stream = _stream(push_int4_error_feedback="bf16")
    stream.owner_nodes = object()
    stream.adapter.encode_delta_on_owner = lambda *a, **k: pytest.fail("pushed from the owner")
    stream.push_candidate(_candidate(stream, 1, SimpleNamespace(shift=0.0), object()))
    assert stream.client.sent
