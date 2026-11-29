"""Cloud VM rehearsal findings in the cluster preflight and the probe plan: ib_write_bw only
between nodes that declare an RDMA fabric (and the probe plan says so), the nvlink check
of a one-GPU node. The scratch disk check is main's disk_scratch (#939)."""

from __future__ import annotations

import yaml

from tests.test_cluster_preflight import (
    Behavior,
    FakeCluster,
    b300,
    find,
    run_pf,
    status,
    topo_text,
)
from tests.test_fabric_groups import _args, _entry, _ops_for
from yeto import cluster_cli
from yeto.launch.preflight import cluster as cp


def _tcp(i: int, **kw):
    return b300(i, fabric="tcp", env={}, **kw)


# ------------------------------------------------------------ ib_write_bw by fabric
def test_the_preflight_measures_ib_write_bw_between_ib_or_roce_nodes_only():
    """Rehearsal: a node declaring tcp was paired for ib_write_bw like an ib one (here it even
    has active HCAs, so it would have been measured)."""
    nodes = [b300(0), b300(1), _tcp(2)]
    report = run_pf(nodes, FakeCluster(nodes))
    assert {c.scope for c in find(report, "ib_write_bw")} == {"b300-0<->b300-1"}


def test_fewer_than_two_rdma_nodes_skip_ib_write_bw_and_say_why():
    nodes = [b300(0), _tcp(1)]
    report = run_pf(nodes, FakeCluster(nodes))
    (check,) = find(report, "ib_write_bw")
    assert check.status == cp.SKIP and "declare no RDMA fabric" in check.detail
    nodes = [b300(0), b300(1)]  # all ib: the detail of main
    assert all(c.status == cp.PASS for c in find(run_pf(nodes, FakeCluster(nodes)), "ib_write_bw"))


def _inventory(tmp_path, fabrics):
    path = tmp_path / "nodes.yaml"
    path.write_text(yaml.safe_dump({"nodes": [_entry(i, fabric=f) for i, f in enumerate(fabrics)]}))
    return path


def test_the_probe_plan_counts_ib_write_bw_pairs_of_the_rdma_nodes_only(tmp_path, capsys):
    for fabrics, want in ((["ib", "ib", "ib"], "ib_write_bw on 3 pair(s) in 3 round(s);"),
                          (["ib", "ib", "tcp"], "ib_write_bw on 1 pair(s) of the 2 ib / roce node(s) in 1 round(s);"),
                          (["ib", "tcp"], "no ib_write_bw (fewer than two nodes declare ib / roce);"),
                          (["tcp", "tcp"], "no ib_write_bw (fewer than two nodes declare ib / roce);")):
        path = _inventory(tmp_path, fabrics)
        assert cluster_cli.main(_args(path, "--dry-run"), ops=_ops_for(path)) == 0
        assert want in capsys.readouterr().err, fabrics


def test_the_probe_runs_the_ib_write_bw_pairs_its_plan_says(tmp_path, capsys):
    path = _inventory(tmp_path, ["ib", "ib", "tcp"])
    logged = []
    cluster_cli.main(_args(path), ops=_ops_for(path), log=logged.append)
    assert "ib_write_bw on 1 pair(s) of the 2 ib / roce node(s) in 1 round(s)" in capsys.readouterr().err
    assert "[preflight] ib_write_bw: 1 pair(s) in 1 round(s)" in logged


# ------------------------------------------------------------------- nvlink, 1 GPU
def test_a_one_gpu_node_skips_nvlink_with_a_detail():
    """Rehearsal: a one-GPU node printed "nvlink PASS 1 GPUs, all pairs " (an empty detail)."""
    node = b300(0, cards_per_node=1)
    ops = FakeCluster([node], **{node.name: Behavior(host={
        "topo": (0, topo_text(gpus=1, nics=1)), "gpus": (0, "0, NVIDIA B300 SXM6 AC, 275040"),
        "driver": (0, "580.95.05")})})
    (check,) = find(run_pf([node], ops), "nvlink")
    assert (check.status, check.detail) == (cp.SKIP, "1 GPU: no GPU pair to connect")
    nodes = [b300(0)]
    (check,) = find(run_pf(nodes, FakeCluster(nodes)), "nvlink")
    assert (check.status, check.detail) == (cp.PASS, "8 GPUs, all pairs NV18")  # eight GPUs: as on main
