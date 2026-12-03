"""6.7 F4: a fleet island launch removes the node scratch of its own earlier launches
(``<prefix>``, ``<prefix>-m1`` .. ``<prefix>-m<n-1>``) when it starts, and nothing else."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

from yeto.gpu_spec import ClusterSpec
from yeto.launch import ssh_node_storage as sns
from yeto.launch.node_inventory import Node
from yeto.launch.ssh_trainer_island import island_spec_from_inventory


def _node(name="n0", **kw) -> Node:
    base = dict(host=name, device_family="cuda", cpu_arch="x86_64", card="A10G", cards_per_node=1, hbm_gib=24.0,
                host_memory_gib=16.0, fabric="ethernet", interface="eth0", runtime="docker", image="img:1",
                mounts={}, docker_args=("--gpus", "all"), roles=("trainer",))
    return Node(name=name, **(base | kw))


def test_the_earlier_run_ids_of_a_moved_island():
    assert sns.earlier_island_run_ids("run-i0") == ()
    assert sns.earlier_island_run_ids("run-i0-m1") == ("run-i0",)
    assert sns.earlier_island_run_ids("run-i0-m3") == ("run-i0", "run-i0-m1", "run-i0-m2")


def test_the_start_removes_only_the_island_s_earlier_scratch_dirs(tmp_path):
    scratch = tmp_path / "nvme"
    keep = ["run-i0-m2", "run-i1", "run-i1-m1", "run-i01", "run-i0-mx", "other", "run"]
    gone = ["run-i0", "run-i0-m1"]
    for name in keep + gone:
        (scratch / name / "miles-ray" / "spill").mkdir(parents=True)
        (scratch / name / "miles-ray" / "spill" / "obj").write_bytes(b"x" * 1024)
    node = _node(scratch=str(scratch))
    script = sns.host_prepare(node, "run-i0-m2", stale=sns.earlier_island_run_ids("run-i0-m2"))
    done = subprocess.run(["bash", "-c", "set -eu\n" + script], capture_output=True, text=True, check=True)
    assert sorted(p.name for p in scratch.iterdir()) == sorted(keep)
    assert done.stdout.count("removing the scratch of earlier island launch") == 2


def test_a_dir_that_cannot_be_removed_is_a_warning_not_a_failed_start(tmp_path):
    node = _node(scratch=str(tmp_path / "nvme"))
    (tmp_path / "nvme" / "run-i0").mkdir(parents=True)
    script = sns.stale_cleanup(node, "run-i0-m1", ("run-i0",)).replace("rm -rf", "false")
    done = subprocess.run(["bash", "-c", "set -eu\n" + script + "echo started"], capture_output=True, text=True)
    assert done.returncode == 0 and "started" in done.stdout and "not removed" in done.stderr


def test_never_the_launch_s_own_dir_and_nothing_without_scratch():
    assert sns.stale_cleanup(_node(scratch="/s"), "run-i0-m1", ("run-i0-m1",)) == ""
    assert sns.host_prepare(_node(scratch=None), "run-i0-m1", stale=("run-i0",)) == ""


def _spec(prefix, role):
    args = SimpleNamespace(rl_node_inventory_nodes=[_node(scratch="/s")], rl_ssh_trainer_workdir="/w",
                           cluster_prefix=prefix, rl_fleet_role=role)
    island = ClusterSpec(cloud="ssh", region=None, num_nodes=1, gpus_per_node=1, gpu="A10G")
    task = SimpleNamespace(setup="", run="echo run", envs={}, secrets={})
    return island_spec_from_inventory(args, island, task)


def test_only_a_fleet_island_launch_removes_earlier_dirs():
    assert _spec("run-i0-m2", "island").stale_run_ids == ("run-i0", "run-i0-m1")
    # a plain launch named like a move is somebody's own run name: its neighbours are never touched
    assert _spec("exp-m2", None).stale_run_ids == ()
