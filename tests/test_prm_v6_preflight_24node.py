"""PRM-V6 24-node online SSH preflight and measured-metrics Stage 1 / Stage 2 gates.

The SSH layer is replaced by a fake runner that answers the real probe script with
recorded tool output (``nvidia-smi``, ``nvidia-smi topo -m``, ``ibstat``, ``df -B1 -P``,
cgroup ``memory.max``, ``/proc/meminfo``, ``ulimit -l``); everything after the transport
(section parsing, HCA filtering, PIX pairing, breaker, env output) is the production path.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path

import pytest
import yaml

from yeto.hw.host_probe import RC, SECTION
from yeto.prm_v6 import cluster_preflight as cp
from yeto.prm_v6 import stage1_moe_gate, stage2_k31_calibration
from yeto.prm_v6.stage1_moe_gate import compute_attestation_signature

GIB = 1024**3
B200_MIB = 183359


# ----------------------------------------------------------------------------- fake node


def gpu_text(n: int = 8, mib: int = B200_MIB, lost: tuple[int, ...] = ()) -> str:
    return "\n".join(f"{i}, NVIDIA B200, {mib}" for i in range(n) if i not in lost)


def topo_text(pairs: dict[int, str], nics: list[str], non_pix: dict[int, str] | None = None) -> str:
    """``nvidia-smi topo -m`` with a NIC legend: GPU g is PIX to ``pairs[g]`` (unless overridden)."""
    gpus = sorted(pairs)
    cols = [f"GPU{g}" for g in gpus] + [f"NIC{j}" for j in range(len(nics))]
    rows = ["\t" + "\t".join(cols) + "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"]
    for g in gpus:
        cells = [" X " if h == g else "NV18" for h in gpus]
        for nic in nics:
            if pairs[g] == nic:
                cells.append((non_pix or {}).get(g, "PIX"))
            else:
                cells.append("NODE" if (g < 4) == (int(re.sub(r"\D", "", nic) or 0) % 8 < 4) else "SYS")
        rows.append(f"GPU{g}\t" + "\t".join(cells) + "\t0-55,112-167\t0\t\tN/A")
    for j, nic in enumerate(nics):
        cells = ["PIX" if pairs[g] == nic else "SYS" for g in gpus] + [" X " if k == j else "SYS" for k in range(len(nics))]
        rows.append(f"NIC{j}\t" + "\t".join(cells))
    rows += ["", "Legend:", "", "  X    = Self", "  PIX  = Connection traversing at most a single PCIe bridge", "",
             "NIC Legend:", ""]
    rows += [f"  NIC{j}: {nic}" for j, nic in enumerate(nics)]
    return "\n".join(rows)


def ibstat_text(ports: list[dict]) -> str:
    out = []
    for p in ports:
        out += [f"CA '{p['ca']}'", "\tCA type: MT4129", "\tNumber of ports: 1", "\tFirmware version: 28.43.1014",
                "\tPort 1:", f"\t\tState: {p.get('state', 'Active')}",
                f"\t\tPhysical state: {p.get('phys', 'LinkUp')}", f"\t\tRate: {p.get('rate', 400)}",
                "\t\tBase lid: 12", f"\t\tLink layer: {p.get('layer', 'InfiniBand')}"]
    return "\n".join(out)


def df_text(path: str, avail_gib: float, size_gib: float | None = None) -> str:
    size = int((size_gib or avail_gib * 2) * GIB)
    avail = int(avail_gib * GIB)
    return ("Filesystem     1-blocks          Used     Available Capacity Mounted on\n"
            f"/dev/md0 {size} {size - avail} {avail} 50% {path}")


DRIVER = "580.82.07"


def fm_text(unit: str = "active", fm_pid: str = "4242", nvlsm_pid: str = "4243", fm_version: str = DRIVER + "-1",
            nvlsm_version: str = "2025.06.11-1", nvlink_pkgs: str = "nvlink5-580") -> str:
    return "\n".join([f"unit={unit}", f"fm_pid={fm_pid}", f"nvlsm_pid={nvlsm_pid}", f"fm_version={fm_version}",
                      f"nvlsm_version={nvlsm_version}", f"nvlink_pkgs={nvlink_pkgs} "])


def nvrm_text(version: str = DRIVER, open_module: bool = True) -> str:
    kind = "Open Kernel Module" if open_module else "Kernel Module"
    return (f"NVRM version: NVIDIA UNIX {kind} for x86_64  {version}  Release Build  (dvs-builder@U22-I3-AE18-23-3)  "
            "Thu Aug 14 03:01:11 UTC 2025\nGCC version:  gcc version 12.3.0 (Ubuntu 12.3.0-1ubuntu1~22.04)")


def fabric_text(n: int = 8, state: str = "Completed", status: str = "Success") -> str:
    block = ["    Fabric", f"        State                             : {state}",
             f"        Status                            : {status}", "        CliqueId                          : 0"]
    return "\n--\n".join("\n".join(block) for _ in range(n))


def gdr_text(peermem: bool = True, dmabuf_config: str | None = "y") -> str:
    lines = [f"peermem={int(peermem)}"]
    if dmabuf_config is not None:
        lines.append(f"dmabuf_config={dmabuf_config}")
    return "\n".join(lines)


DOCKER_RUNTIMES = ('{"io.containerd.runc.v2":{"path":"runc"},"nvidia":{"path":"nvidia-container-runtime"},'
                   '"runc":{"path":"runc"}}')


def container_text(in_container: str = "none", ctk: str = "NVIDIA Container Toolkit CLI version 1.17.8",
                   hook: str = "/usr/bin/nvidia-container-runtime-hook", runtimes: str = DOCKER_RUNTIMES,
                   cdi: str = "", podman: str = "", marker: bool = False) -> str:
    lines = [f"in_container={in_container}"] + (["container_marker=1"] if marker else []) + [
        f"ctk={ctk}", "nvcli=", f"hook={hook}", f"docker_runtimes={runtimes}", f"cdi={cdi}", f"podman={podman}"]
    return "\n".join(lines)


def devib_text(uverbs: int = 10, rdma_cm: bool = True) -> str:
    return "\n".join((["rdma_cm"] if rdma_cm else []) + [f"uverbs{i}" for i in range(uverbs)]
                     + [f"umad{i}" for i in range(uverbs)])


def host_stack_sections(driver: str = DRIVER, n_gpus: int = 8) -> dict[str, tuple[int, str]]:
    """A healthy HGX B200 host GPU runtime stack (driver, FM + NVLSM, peermem, toolkit, IB devices)."""
    return {
        "driver": (0, "\n".join([driver] * n_gpus)),
        "kernel": (0, "6.8.0-60-generic"),
        "nvrm": (0, nvrm_text(driver)),
        "fabric": (0, fabric_text(n_gpus)),
        "fabricmanager": (0, fm_text(fm_version=driver + "-1", nvlink_pkgs=f"nvlink5-{driver.split('.')[0]}")),
        "gdr": (0, gdr_text()),
        "container": (0, container_text()),
        "devib": (0, devib_text()),
    }


class FakeNode:
    """One B200 node's tool output; knobs break exactly one thing (``host``: host-stack section overrides)."""

    def __init__(self, name: str, *, hca_names: list[str] | None = None, degraded: dict[str, int] | None = None,
                 down: tuple[str, ...] = (), lost_gpus: tuple[int, ...] = (), gpu_mib: int = B200_MIB,
                 non_pix: dict[int, str] | None = None, nvme_gib: float = 3000.0, shared_gib: float = 8000.0,
                 shm_gib: float = 64.0, cgroup: str = "max", memtotal_kb: int = 2 * 1024**3 + 512 * 1024**2,
                 memlock: str = "unlimited", nvme_missing: bool = False, extra_ports: list[dict] | None = None,
                 ssh_rc: int = 0, host: dict[str, tuple[int, str]] | None = None):
        self.name = name
        self.hcas = hca_names or [f"mlx5_{i}" for i in range(8)]
        self.degraded, self.down = degraded or {}, down
        self.lost_gpus, self.gpu_mib, self.non_pix = lost_gpus, gpu_mib, non_pix
        self.nvme_gib, self.shared_gib, self.shm_gib = nvme_gib, shared_gib, shm_gib
        self.cgroup, self.memtotal_kb, self.memlock = cgroup, memtotal_kb, memlock
        self.nvme_missing = nvme_missing
        # a BlueField storage NIC (Ethernet) and an unused IB port with no GPU nearby
        self.extra = extra_ports if extra_ports is not None else [
            {"ca": "mlx5_bond_0", "rate": 200, "layer": "Ethernet"},
            {"ca": "mlx5_spare", "state": "Down", "phys": "Disabled", "rate": 10},
        ]
        self.ssh_rc = ssh_rc
        self.host = host or {}

    def sections(self) -> dict[str, tuple[int, str]]:
        ports = []
        for h in self.hcas:
            p = {"ca": h, "rate": self.degraded.get(h, 400)}
            if h in self.down:
                p.update(state="Down", phys="Polling")
            ports.append(p)
        ports += self.extra
        nics = [p["ca"] for p in ports]
        pairs = {g: h for g, h in enumerate(self.hcas) if g not in self.lost_gpus}
        nvme = (1, "df: /tmp/data: No such file or directory") if self.nvme_missing else (
            0, df_text("/tmp/data", self.nvme_gib))
        return {
            "gpu": (0, gpu_text(mib=self.gpu_mib, lost=self.lost_gpus)),
            "topo": (0, topo_text(pairs, nics, self.non_pix)),
            "ibstat": (0, ibstat_text(ports)),
            "ibv_devinfo": (0, ""),
            "df_nvme": nvme,
            "df_shared": (0, df_text("/workspace", self.shared_gib)),
            "df_shm": (0, df_text("/dev/shm", 1.0, size_gib=self.shm_gib)),
            "cgroup_mem": (0, self.cgroup),
            "meminfo": (0, f"MemTotal:       {self.memtotal_kb} kB"),
            "memlock": (0, self.memlock),
            "cpus": (0, "Cpus_allowed_list:\t0-223"),
            # hostname -I: loopback is skipped, the first routable IPv4 wins
            "node_ip": (0, f"127.0.1.1 10.20.0.{int(self.name.rsplit('-', 1)[-1])} 172.17.0.1 fe80::1"),
            **host_stack_sections(n_gpus=8 - len(self.lost_gpus)),
            **self.host,
        }

    def answer(self, script: str) -> str:
        secs = self.sections()
        out = []
        for name in re.findall(rf"^echo '{SECTION} ([A-Za-z_]+)'", script, flags=re.MULTILINE):
            rc, text = secs.get(name, (127, f"bash: {name}: command not found"))
            out.append(f"{SECTION} {name}\n{text}\n{RC} {rc}")
        return "\n".join(out) + "\n"


class FakeSsh:
    """The probe runner over a dict of fake nodes; records concurrency and calls."""

    def __init__(self, nodes: dict[str, FakeNode], delay_s: float = 0.0):
        self.nodes, self.delay_s = nodes, delay_s
        self.calls: list[str] = []
        self.scripts: list[str] = []
        self._lock = threading.Lock()
        self.active = self.peak = 0

    def __call__(self, host: str, script: str, timeout: float) -> tuple[int, str, str]:
        with self._lock:
            self.calls.append(host)
            self.scripts.append(script)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            node = self.nodes.get(host)
            if node is None or node.ssh_rc:
                return 255, "", f"ssh: connect to host {host} port 22: Connection refused"
            return 0, node.answer(script), ""
        finally:
            with self._lock:
                self.active -= 1


def cluster(n: int, **overrides_by_index) -> dict[str, FakeNode]:
    nodes = {}
    for i in range(n):
        name = f"b200-{i + 1:02d}"
        nodes[name] = FakeNode(name, **overrides_by_index.get(f"n{i}", {}))
    return nodes


def probe(nodes: dict[str, FakeNode], **kw):
    ssh = FakeSsh(nodes, delay_s=kw.pop("delay_s", 0.0))
    records = cp.probe_cluster_over_ssh(list(nodes), runner=ssh, **kw)
    return ssh, records


# ----------------------------------------------------------------------------- 4.1: online probe


def test_24_node_ssh_probe_parses_and_emits_24_per_node_hca_allowlists(tmp_path):
    # node 6 cabled its fabric on differently named HCAs: its allowlist must follow it
    odd = [f"mlx5_{i}" for i in (0, 1, 2, 3, 6, 7, 8, 9)]
    nodes = cluster(24, n5={"hca_names": odd})
    ssh, records = probe(nodes, delay_s=0.02, max_parallel=32)

    assert sorted(ssh.calls) == sorted(nodes) and len(ssh.calls) == 24  # one session per node
    assert ssh.peak > 1  # concurrent, not serial
    script = ssh.scripts[0]
    for tool in ("nvidia-smi --query-gpu", "nvidia-smi topo -m", "ibstat", "ibv_devinfo -v", "df -B1 -P /tmp/data",
                 "df -B1 -P /workspace", "/sys/fs/cgroup/memory.max", "/proc/meminfo", "ulimit -l"):
        assert tool in script
    for forbidden in ("rm ", "kill", "reboot", "> /", "tee "):
        assert forbidden not in script  # read-only probe

    rec = records[0]
    assert rec["name"] == "b200-01" and len(rec["gpus"]) == 8
    assert rec["gpus"][0]["memory_gib"] == pytest.approx(B200_MIB / 1024)
    assert rec["memlock"] == "unlimited" and rec["host_memory_source"] == "/proc/meminfo MemTotal"
    assert rec["tmp_data_free_gib"] == pytest.approx(3000.0) and rec["shm_gib"] == pytest.approx(64.0)

    reports = cp.run_cluster_preflight(records)
    assert list(reports) == list(nodes)  # host order == node rank
    env = cp.build_preflight_env(reports)
    assert env["cluster"]["num_nodes"] == 24 and env["cluster"]["world_size"] == 192
    assert env["cluster"]["cluster_label"] == "24x8_B200_192GPU"
    assert env["cluster"]["master_addr"] == "10.20.0.1"  # node 0's own IPv4, not its SSH alias
    assert len(env["nodes"]) == 24
    std = "=" + ",".join(f"mlx5_{i}" for i in range(8))
    for i, (name, node) in enumerate(env["nodes"].items()):
        assert node["node_rank"] == i
        assert node["env"]["NCCL_IB_GID_INDEX"] == "0" and node["env"]["NCCL_NET_GDR_LEVEL"] == "PIX"
        assert node["env"]["NCCL_CROSS_NIC"] == "0"
        # the Ethernet storage NIC and the unused DOWN port never reach the allowlist
        assert "mlx5_bond_0" not in node["nccl_ib_hca"] and "mlx5_spare" not in node["nccl_ib_hca"]
        assert len(node["gpu_hca_pairs"]) == 8
    assert env["nodes"]["b200-06"]["nccl_ib_hca"] == "=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9"
    assert env["nodes"]["b200-06"]["gpu_hca_pairs"]["4"] == "mlx5_6"
    assert all(env["nodes"][n]["nccl_ib_hca"] == std for n in nodes if n != "b200-06")


def test_cli_ssh_hosts_writes_preflight_env_json_and_node_env_files(tmp_path, monkeypatch, capsys):
    nodes = cluster(24)
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    hostfile = tmp_path / "hosts"
    hostfile.write_text("# 24 x 8 B200\n" + "\n".join(f"{n} slots=8" for n in nodes) + "\n")
    out, env_dir = tmp_path / "out" / "report.json", tmp_path / "envs"

    rc = cp.main(["--hostfile", str(hostfile), "--expected-nodes", "24", "--output", str(out),
                  "--env-dir", str(env_dir), "--raw-dir", str(tmp_path / "raw")])
    assert rc == 0, capsys.readouterr().err
    env = json.loads((out.parent / "preflight_env.json").read_text())
    assert env["schema"] == cp.ENV_SCHEMA and env["cluster"]["cluster_label"] == "24x8_B200_192GPU"
    assert len(env["nodes"]) == 24 and len(list(env_dir.glob("*.env"))) == 24
    exported = (env_dir / "b200-17.env").read_text()
    assert "export NCCL_IB_HCA==mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7" in exported
    assert "node_rank 16" in exported
    doc = json.loads(out.read_text())
    assert doc["passed"] is True and doc["cluster_failures"] == [] and len(doc["nodes"]) == 24
    assert doc["nodes"]["b200-17"]["node_ip"] == "10.20.0.17"
    assert env["cluster"]["master_addr"] == "10.20.0.1" and env["nodes"]["b200-05"]["node_ip"] == "10.20.0.5"

    # the recorded probes replay offline to the same verdict
    assert cp.main(["--replay-dir", str(tmp_path / "raw"), "--expected-nodes", "24",
                    "--env-out", str(tmp_path / "replay_env.json")]) == 0
    replay = json.loads((tmp_path / "replay_env.json").read_text())
    assert {k: v["nccl_ib_hca"] for k, v in replay["nodes"].items()} == {
        k: v["nccl_ib_hca"] for k, v in env["nodes"].items()}


@pytest.mark.parametrize("fault, needle", [
    ({"degraded": {"mlx5_3": 100}},
     "Node b200-17: HCA mlx5_3 is degraded at 100 Gb/s (requires >= 400 Gb/s NDR) [GPU 3]"),
    ({"down": ("mlx5_5",)},
     "Node b200-17: HCA mlx5_5 is in non-ACTIVE state: DOWN (physical: Polling) [GPU 5]"),
])
def test_one_of_24_nodes_with_a_100g_or_down_hca_trips_the_breaker_precisely(tmp_path, monkeypatch, capsys, fault,
                                                                             needle):
    nodes = cluster(24, n16=fault)
    _, records = probe(nodes)
    with pytest.raises(cp.PreflightBreakerError) as exc:
        cp.run_cluster_preflight(records, expected_nodes=24)
    err = str(exc.value)
    assert needle in err
    assert "Node b200-17: found only 7 active 400G NDR HCAs (requires 8)" in err
    assert err.count("Node b200-") == 2  # only the faulty node is named

    # CLI: non-zero, the report shows which node failed, no env is emitted
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    out = tmp_path / "report.json"
    rc = cp.main(["--ssh-hosts", ",".join(list(nodes)[:12]), "--ssh-hosts", ",".join(list(nodes)[12:]),
                  "--output", str(out), "--env-dir", str(tmp_path / "envs")])
    assert rc == 1
    assert needle in capsys.readouterr().err
    report = json.loads(out.read_text())
    assert report["passed"] is False and needle in report["cluster_failures"]
    assert [n for n, r in report["nodes"].items() if not r["passed"]] == ["b200-17"]
    assert not (tmp_path / "preflight_env.json").exists() and not (tmp_path / "envs").exists()


@pytest.mark.parametrize("fault, needle", [
    ({"lost_gpus": (6,)}, "Node b200-03: found 7 GPUs (requires 8); missing GPU indices [6]"),
    ({"non_pix": {2: "NODE"}}, "Node b200-03: GPU 2 has non-PIX affinity to HCA mlx5_2 (found NODE, expected PIX)"),
    ({"gpu_mib": 81559}, "Node b200-03: GPU 0 (NVIDIA B200) memory 79.6 GiB < 175.0 GiB"),
    ({"nvme_gib": 900.0}, "Node b200-03: /tmp/data free space 900.0 GiB < 1800.0 GiB"),
    ({"nvme_missing": True}, "Node b200-03: df -B1 /tmp/data unreadable (rc 1"),
    ({"shared_gib": 10.0}, "Node b200-03: /workspace free space 10.0 GiB < 1000.0 GiB"),
    ({"cgroup": str(512 * GIB)}, "Node b200-03: host memory 512.0 GiB (cgroup memory.max) < 1536.0 GiB"),
    ({"memlock": "65536"},
     "Node b200-03: memlock (ulimit -l) is '67108864' bytes; requires 'unlimited' or >= 64 GiB (68719476736 bytes)"),
    ({"shm_gib": 8.0}, "Node b200-03: /dev/shm capacity 8.0 GiB < 32.0 GiB"),
    ({"ssh_rc": 255}, "Node b200-03: SSH probe failed (rc 255): ssh: connect to host b200-03"),
])
def test_each_node_fault_names_the_node(fault, needle):
    _, records = probe(cluster(4, n2=fault))
    with pytest.raises(cp.PreflightBreakerError) as exc:
        cp.run_cluster_preflight(records)
    assert needle in str(exc.value)
    assert "b200-01" not in str(exc.value)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 24])
def test_single_and_multi_node_scales_pass(n):
    _, records = probe(cluster(n))
    reports = cp.run_cluster_preflight(records, expected_nodes=n)
    assert len(reports) == n and all(r.passed for r in reports.values())
    env = cp.build_preflight_env(reports)
    assert env["cluster"]["cluster_label"] == f"{n}x8_B200_{8 * n}GPU" and len(env["nodes"]) == n


def test_expected_nodes_pins_the_count_and_defaults_to_the_host_list():
    _, records = probe(cluster(23))
    assert len(cp.run_cluster_preflight(records)) == 23  # no --expected-nodes: the list's own count
    with pytest.raises(cp.PreflightBreakerError, match="Cluster has 23 nodes; PRM-V6 requires exactly 24 nodes"):
        cp.run_cluster_preflight(records, expected_nodes=cp.DEFAULT_PRODUCTION_NODES)


def test_thresholds_and_dirs_are_configurable(tmp_path, monkeypatch):
    nodes = cluster(2, n0={"nvme_gib": 900.0})
    t = cp.PreflightThresholds(nvme_dir="/local/nvme", min_nvme_free_gib=500.0, shared_dir="/mnt/juicefs")
    ssh, records = probe(nodes, thresholds=t)
    assert "df -B1 -P /local/nvme" in ssh.scripts[0] and "df -B1 -P /mnt/juicefs" in ssh.scripts[0]
    assert all(r.passed for r in cp.run_cluster_preflight(records, thresholds=t).values())

    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    assert cp.main(["--ssh-hosts", "b200-01,b200-02", "--min-nvme-free-gib", "500"]) == 0
    assert cp.main(["--ssh-hosts", "b200-01,b200-02"]) == 1  # the 1800 GiB default trips on b200-01


def test_host_list_validation_and_source_exclusivity(tmp_path, capsys):
    with pytest.raises(ValueError, match="duplicate"):
        cp.validate_hosts(["a", "b", "a"])
    with pytest.raises(ValueError, match="invalid SSH host"):
        cp.validate_hosts(["-oProxyCommand=evil"])
    inv = tmp_path / "inv.yaml"
    inv.write_text("nodes: []\n")
    assert cp.main(["--inventory", str(inv), "--ssh-hosts", "a"]) == 2
    assert cp.main(["--ssh-hosts", "a,a"]) == 2


def test_offline_inventory_path_still_checks_24_nodes(tmp_path):
    def node(i: int, **over) -> dict:
        d = {
            "name": f"b200-{i:02d}",
            "hcas": [{"name": f"mlx5_{k}", "state": "ACTIVE", "rate_gbps": 400.0} for k in range(8)],
            "topo_affinity": [{"gpu_index": k, "hca_name": f"mlx5_{k}", "topo_relation": "PIX"} for k in range(8)],
            "memlock": "unlimited", "shm_gib": 64.0, "cgroup_memory_max_gib": 2048.0,
            "tmp_data_free_gib": 3000.0, "workspace_free_gib": 8000.0, "cpu_affinity_mask": "0-223",
        }
        d.update(over)
        return d

    inv = tmp_path / "inv.yaml"
    inv.write_text(yaml.safe_dump({"nodes": [node(i) for i in range(1, 25)]}))
    assert cp.main(["--inventory", str(inv), "--expected-nodes", "24", "--env-out", str(tmp_path / "e.json")]) == 0
    assert json.loads((tmp_path / "e.json").read_text())["cluster"]["cluster_label"] == "24x8_B200_192GPU"
    assert cp.main(["--inventory", str(inv), "--expected-nodes", "8"]) == 1


# ----------------------------------------------------------------------------- 4.2: Stage 1


def stage1_doc(drift_student: float = 1020.0) -> dict:
    return {
        "model": "Qwen3-30B-A3B",
        "hardware": "8xB200",
        "candidates": [
            {"candidate_id": "rkl", "kl_mode": "reverse_kl", "student_think_len": drift_student,
             "teacher_think_len": 1000.0, "general_reasoning_score": 0.741, "baseline_general_score": 0.73,
             "target_domain_score": 0.815, "baseline_target_score": 0.79},
            {"candidate_id": "jsd", "kl_mode": "jsd", "student_think_len": drift_student,
             "teacher_think_len": 1000.0, "general_reasoning_score": 0.736, "baseline_general_score": 0.73,
             "target_domain_score": 0.80, "baseline_target_score": 0.79},
        ],
    }


def test_stage1_cli_refuses_to_sign_without_metrics_json(tmp_path, capsys):
    att = tmp_path / "stage1.json"
    rc = stage1_moe_gate.main(["--model", "Qwen3-30B-A3B", "--hardware", "8xB200", "--output", str(att)])
    assert rc != 0 and not att.exists()
    assert "--metrics-json" in capsys.readouterr().err
    rc = stage1_moe_gate.main(["--metrics-json", str(tmp_path / "missing.json"), "--output", str(att)])
    assert rc != 0 and not att.exists()
    assert not hasattr(stage1_moe_gate, "get_standard_stage1_candidates")
    with pytest.raises(stage1_moe_gate.StageGateError, match="no measured candidates"):
        stage1_moe_gate.run_stage1_gate()


def test_stage1_cli_signs_a_verifiable_attestation_from_measured_metrics(tmp_path):
    metrics = tmp_path / "stage1_eval.json"
    metrics.write_text(json.dumps(stage1_doc()))
    att_path = tmp_path / "stage1.json"
    assert stage1_moe_gate.main(["--metrics-json", str(metrics), "--output", str(att_path)]) == 0

    att = json.loads(att_path.read_text())
    payload = {k: v for k, v in att.items() if k != "attestation_sha256"}
    assert att["attestation_sha256"] == compute_attestation_signature(payload)
    assert att["attestation_sha256"] == hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert att["metrics_provenance"]["sha256"] == hashlib.sha256(metrics.read_bytes()).hexdigest()
    assert att["selected_candidate"]["candidate_id"] == "rkl"
    assert att["selected_candidate"]["general_reasoning_score"] == 0.741  # the file's value, not a constant
    assert stage1_moe_gate.main(["--verify-only", str(att_path)]) == 0

    tampered = dict(att, selected_candidate={**att["selected_candidate"], "target_domain_score": 0.99})
    att_path.write_text(json.dumps(tampered))
    assert stage1_moe_gate.main(["--verify-only", str(att_path)]) == 1


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d["candidates"][0].update(student_think_len=1080.0) or d["candidates"][1].update(
        student_think_len=1080.0), "none of the 2 candidates passed"),
    (lambda d: d["candidates"][0].pop("general_reasoning_score"), "missing required measured field"),
    (lambda d: d["candidates"][0].update(teacher_think_len="1000"), "must be a number"),
    (lambda d: d.update(model="Qwen3-8B"), None),
])
def test_stage1_cli_fails_on_out_of_spec_or_incomplete_metrics(tmp_path, capsys, mutate, needle):
    doc = stage1_doc()
    mutate(doc)
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps(doc))
    att = tmp_path / "a.json"
    argv = ["--metrics-json", str(metrics), "--output", str(att)]
    if needle is None:
        argv += ["--model", "Qwen3-30B-A3B"]
        needle = "disagrees with the metrics file"
    assert stage1_moe_gate.main(argv) == 1 and not att.exists()
    assert needle in capsys.readouterr().err


# ----------------------------------------------------------------------------- 4.2: Stage 2


def stage2_doc(**over) -> dict:
    d = {
        "l27_dx_cosine_sim": 0.99931,
        "router_active_banks": 256,
        "router_load_max_mean_ratio": 1.62,
        "teacher_pointer_swap_max_delta_logit": 0.0,
        "sustained_steps": 500,
        "oom_detected": False,
        "measured_tokens_per_sec": 612345.0,
        "peak_hbm_gib": 171.2,
        "peak_cgroup_ram_tib": 1.91,
        "tmp_data_watermark_gib": 1402.5,
        "w4a8_fwd_active": True,
        "mxfp8_dx_active": True,
        "cluster": {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"},
        "code_fingerprint": "miles@abc123",
    }
    d.update(over)
    return d


@pytest.fixture
def plan24(tmp_path) -> Path:
    p = tmp_path / "wave_plan_24nodes.yaml"
    p.write_text(yaml.safe_dump({
        "cluster": {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"},
        "schedule": {"total_reserved_cpt_tokens": 400_000_000_000, "total_reserved_opd_tokens": 4_000_000_000},
    }))
    return p


def run_stage2(tmp_path, plan, doc, *extra) -> tuple[int, Path]:
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps(doc))
    att = tmp_path / "stage2.json"
    rc = stage2_k31_calibration.main(["--config", str(plan), "--metrics-json", str(metrics), "--output", str(att),
                                      *extra])
    return rc, att


def test_stage2_cli_refuses_to_sign_without_metrics_json(tmp_path, plan24, capsys):
    att = tmp_path / "stage2.json"
    rc = stage2_k31_calibration.main(["--config", str(plan24), "--output", str(att)])
    assert rc != 0 and not att.exists()
    assert "500-step calibration metrics" in capsys.readouterr().err
    src = Path(stage2_k31_calibration.__file__).read_text()
    assert "8x8_B200_64GPU" not in src


def test_stage2_cli_signs_24_node_attestation_from_measured_metrics(tmp_path, plan24):
    rc, att_path = run_stage2(tmp_path, plan24, stage2_doc())
    assert rc == 0
    att = json.loads(att_path.read_text())
    assert att["cluster"] == "24x8_B200_192GPU"
    assert att["cluster_topology"]["world_size"] == 192
    hw = att["invariants"]["invariant_0_hardware_accel"]
    assert hw["w4a8_fwd_active"] is True and hw["mxfp8_dx_active"] is True and hw["measured"] is True
    assert att["invariants"]["invariant_4_sustained_benchmark"]["measured_tokens_per_sec"] == 612345.0
    assert att["invariants"]["invariant_4_sustained_benchmark"]["peak_hbm_gib"] == 171.2
    assert att["code_fingerprint"] == "miles@abc123"
    assert att["config_fingerprint"] == hashlib.sha256(plan24.read_bytes()).hexdigest()
    assert att["metrics_provenance"]["sha256"] == hashlib.sha256(
        (tmp_path / "stage2_500step.json").read_bytes()).hexdigest()
    payload = {k: v for k, v in att.items() if k != "attestation_sha256"}
    assert att["attestation_sha256"] == compute_attestation_signature(payload)
    assert stage2_k31_calibration.main(["--verify-only", str(att_path)]) == 0
    assert stage2_k31_calibration.verify_stage2_attestation(
        att_path, expected_config_fingerprint=att["config_fingerprint"], require_metrics_provenance=True)

    att_path.write_text(json.dumps(dict(att, cluster="8x8_B200_64GPU")))
    assert stage2_k31_calibration.main(["--verify-only", str(att_path)]) == 1


def test_stage2_cluster_label_follows_the_real_configuration(tmp_path):
    doc = stage2_doc()
    doc.pop("cluster")
    rc, att = run_stage2(tmp_path, tmp_path / "nonexistent.yaml", doc)
    assert rc == 1 and not att.exists()  # a named but missing config is refused
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps(doc))
    out = tmp_path / "a4.json"
    assert stage2_k31_calibration.main(["--metrics-json", str(metrics), "--num-nodes", "4", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["cluster"] == "4x8_B200_32GPU"
    # nothing names the cluster: refused, never guessed
    assert stage2_k31_calibration.main(["--metrics-json", str(metrics), "--output", str(tmp_path / "x.json")]) == 1
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize("over, needle", [
    ({"peak_hbm_gib": 178.5}, "peak HBM 178.50 GiB > limit 175.0 GiB"),
    ({"oom_detected": True}, "OOM detected"),
    ({"l27_dx_cosine_sim": 0.9971}, "Invariant 1 failed"),
    ({"router_load_max_mean_ratio": 3.1}, "router load max/mean"),
    ({"sustained_steps": 420}, "sustained steps 420 < 500"),
    ({"teacher_pointer_swap_max_delta_logit": 1e-3}, "Invariant 3 failed"),
    ({"w4a8_fwd_active": False}, "w4a8_fwd_active=False"),
    ({"mxfp8_dx_active": False}, "mxfp8_dx_active=False"),
    ({"w4a8_fwd_active": "true"}, "must be a JSON boolean"),
    ({"peak_cgroup_ram_tib": float("nan")}, "must be finite"),
    ({"cluster": {"num_nodes": 8, "gpus_per_node": 8}}, "measured on num_nodes=8"),
])
def test_stage2_cli_trips_on_out_of_spec_metrics(tmp_path, plan24, capsys, over, needle):
    rc, att = run_stage2(tmp_path, plan24, stage2_doc(**over))
    assert rc == 1 and not att.exists()
    assert needle in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["peak_hbm_gib", "w4a8_fwd_active", "mxfp8_dx_active", "sustained_steps",
                                     "router_active_banks"])
def test_stage2_cli_refuses_incomplete_metrics(tmp_path, plan24, capsys, missing):
    doc = stage2_doc()
    doc.pop(missing)
    rc, att = run_stage2(tmp_path, plan24, doc)
    assert rc == 1 and not att.exists()
    assert "missing required measured field" in capsys.readouterr().err


def test_stage2_bf16_dx_needs_the_operator_override(tmp_path, plan24):
    rc, att = run_stage2(tmp_path, plan24, stage2_doc(mxfp8_dx_active=False), "--allow-bf16-dx-fallback")
    assert rc == 0
    inv1 = json.loads(att.read_text())["invariants"]["invariant_1_l27_dx"]
    assert inv1["used_bf16_dx_fallback"] is True and inv1["allow_bf16_dx_fallback"] is True
    # W4A8 forward has no override
    att.unlink()
    rc, att = run_stage2(tmp_path, plan24, stage2_doc(w4a8_fwd_active=False), "--allow-bf16-dx-fallback")
    assert rc == 1 and not att.exists()


def test_stage2_partition_table_comes_from_the_measured_router_fit(tmp_path, plan24):
    scores = {str(b): float(b % 7) for b in range(256)}
    rc, att = run_stage2(tmp_path, plan24, stage2_doc(bank_load_scores=scores))
    assert rc == 0
    table = json.loads(att.read_text())["partition_table"]
    expected = stage2_k31_calibration.generate_hyb13_wave_partition_table({int(k): v for k, v in scores.items()})
    assert table == expected and table["wave_1"] != list(range(64))


# ----------------------------------------------------------------------------- 7.6: host GPU runtime stack


def _host(**sections) -> dict:
    return {"host": {k: (0, v) if isinstance(v, str) else v for k, v in sections.items()}}


def _node_failures(fault: dict, *, thresholds: cp.PreflightThresholds = cp.DEFAULT_THRESHOLDS) -> list[str]:
    """The node failures of b200-03 (of 4) carrying ``fault``; the other nodes must stay clean (a
    version skew also adds the cluster's mixed-version failure, which names every node)."""
    _, records = probe(cluster(4, n2=fault), thresholds=thresholds)
    reports, _cluster = cp.evaluate_cluster(records, thresholds=thresholds)
    failures = reports["b200-03"].failures
    assert all(r.passed for n, r in reports.items() if n != "b200-03")
    assert reports["b200-03"].passed is (not failures)
    return failures


def test_healthy_host_stack_is_probed_read_only_and_summarised_per_node():
    ssh, records = probe(cluster(24))
    script = ssh.scripts[0]
    for tool in ("nvidia-smi --query-gpu=driver_version", "/proc/driver/nvidia/version", "nvidia-smi -q",
                 "systemctl is-active nvidia-fabricmanager", "pidof nvlsm", "nvlsm", "/sys/module/nvidia_peermem",
                 "CONFIG_DMA_SHARED_BUFFER", "nvidia-ctk --version", "docker info --format '{{json .Runtimes}}'",
                 "/etc/cdi", "ls -1 /dev/infiniband"):
        assert tool in script, tool
    for forbidden in ("rm ", "kill", "reboot", "> /", "tee ", "systemctl start", "systemctl restart", "modprobe "):
        assert forbidden not in script  # read-only probe
    assert all("host_stack" in r for r in records)

    reports = cp.run_cluster_preflight(records, expected_nodes=24, require_host_stack=True)
    hs = reports["b200-24"].host_stack
    assert hs["checked"] is True and hs["driver_version"] == DRIVER and hs["fabricmanager_version"] == DRIVER
    assert hs["fabricmanager_running"] and hs["nvlsm_running"] and hs["nvlsm_version"] == "2025.06.11"
    assert hs["nvidia_peermem"] and hs["dmabuf"] is True and hs["open_kernel_module"]
    assert hs["docker_runtimes"] == ["io.containerd.runc.v2", "nvidia", "runc"] and hs["ib_uverbs_devices"] == 10
    assert hs["memlock_unlimited"] is True
    # the 24 probes diff clean: one host stack across the cluster
    keys = ("driver_version", "fabricmanager_version", "nvlsm_version", "kernel", "container_toolkit")
    assert len({tuple(r.host_stack[k] for k in keys) for r in reports.values()}) == 1


@pytest.mark.parametrize("driver, ok", [
    ("580.82.07", True),  # the floor itself
    ("580.82.06", False),
    ("580.65.06", False),
    ("575.57.08", False),
    ("580.95.05", True),
    ("580.105.08", True),  # numeric, not lexicographic
    ("590.44.01", True),
])
def test_driver_version_boundary(driver, ok):
    failures = _node_failures({"host": host_stack_sections(driver=driver)})
    needle = f"Node b200-03: NVIDIA driver {driver} < 580.82.07 (required for the Blackwell Xid 119 fix)"
    assert any(f.startswith(needle) for f in failures) is (not ok)
    assert (failures == []) is ok, failures


def test_driver_floor_is_configurable_and_validated(monkeypatch, capsys):
    t = cp.PreflightThresholds(min_driver_version="580.65.06")
    assert _node_failures({"host": host_stack_sections(driver="580.65.06")}, thresholds=t) == []
    with pytest.raises(ValueError, match="min_driver_version"):
        cp.PreflightThresholds(min_driver_version="latest")
    nodes = cluster(2, n1={"host": host_stack_sections(driver="580.65.06")})
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    assert cp.main(["--ssh-hosts", "b200-01,b200-02"]) == 1
    assert "NVIDIA driver 580.65.06 < 580.82.07" in capsys.readouterr().err
    assert cp.main(["--ssh-hosts", "b200-01,b200-02", "--min-driver-version", "580.65.06"]) == 1  # mixed drivers
    assert "Cluster mixes NVIDIA driver versions: {'580.65.06': ['b200-02'], '580.82.07': ['b200-01']}" in (
        capsys.readouterr().err)
    assert cp.main(["--ssh-hosts", "b200-01", "--min-driver-version", "r580"]) == 2


@pytest.mark.parametrize("fault, needle", [
    # fabric manager: not running / version != driver / not installed
    (_host(fabricmanager=fm_text(unit="inactive", fm_pid="", nvlsm_pid="")),
     "Node b200-03: nvidia-fabricmanager is not running (systemctl: inactive, no nv-fabricmanager process)"),
    (_host(fabricmanager=fm_text(unit="failed", fm_pid="")),
     "Node b200-03: nvidia-fabricmanager is not running (systemctl: failed, no nv-fabricmanager process)"),
    (_host(fabricmanager=fm_text(fm_version="580.65.06-1")),
     "Node b200-03: nvidia-fabricmanager 580.65.06 does not match NVIDIA driver 580.82.07"),
    (_host(fabricmanager=fm_text(fm_version="")),
     "Node b200-03: nvidia-fabricmanager version unreadable (package not installed?)"),
    # NVLSM: not running / not installed / NVLink stack of another branch
    (_host(fabricmanager=fm_text(nvlsm_pid="")), "Node b200-03: NVLSM (nvlsm) is not running"),
    (_host(fabricmanager=fm_text(nvlsm_version="")), "Node b200-03: NVLSM version unreadable"),
    (_host(fabricmanager=fm_text(nvlink_pkgs="nvlink5-570")),
     "Node b200-03: NVLink stack package nvlink5-570 is of driver branch 570, driver is 580.82.07"),
    # the fabric FM + NVLSM configure
    (_host(fabric=fabric_text(state="In Progress", status="N/A")),
     "Node b200-03: 8/8 GPUs NVLink fabric In Progress/N/A, expected Completed/Success"),
    (_host(fabric=fabric_text(state="N/A", status="N/A")), "Node b200-03: NVLink fabric state not reported"),
    (_host(fabric=(1, "")), "Node b200-03: NVLink fabric state unreadable (rc 1"),
    # driver: per-GPU mix, a stale kernel module, nvidia-smi missing
    (_host(driver="\n".join([DRIVER] * 7 + ["580.95.05"])),
     "Node b200-03: GPUs report mixed NVIDIA driver versions ['580.82.07', '580.95.05']"),
    (_host(nvrm=nvrm_text("580.65.06")), "Node b200-03: loaded NVIDIA kernel module 580.65.06 != driver 580.82.07"),
    (_host(driver=(127, "bash: nvidia-smi: command not found")),
     "Node b200-03: NVIDIA driver version unreadable (rc 127: bash: nvidia-smi: command not found)"),
])
def test_fabric_manager_nvlsm_and_driver_faults_name_the_node(fault, needle):
    failures = _node_failures(fault)
    assert any(needle in f for f in failures), failures
    assert all(f.startswith("Node b200-03: ") for f in failures)


def test_fabric_manager_run_by_a_driver_container_counts_as_running():
    # the host unit is inactive, but an nv-fabricmanager process runs (GPU Operator): fine
    assert _node_failures(_host(fabricmanager=fm_text(unit="inactive"))) == []


def test_fabric_manager_seen_from_inside_a_container_says_so():
    fault = _host(fabricmanager=fm_text(unit="", fm_pid="", nvlsm_pid=""),
                  container=container_text(in_container="docker", marker=True))
    failures = _node_failures(fault)
    assert any("nvidia-fabricmanager is not running" in f and "the probe ran inside a container (docker)" in f
               for f in failures)


def test_nvlsm_version_pin():
    t = cp.PreflightThresholds(nvlsm_version="2025.06.11")
    assert _node_failures({}, thresholds=t) == []
    failures = _node_failures(_host(fabricmanager=fm_text(nvlsm_version="2025.03.16-1")), thresholds=t)
    assert "Node b200-03: NVLSM 2025.03.16 != pinned 2025.06.11 (the NVLink stack of driver 580.82.07)" in failures


@pytest.mark.parametrize("fault, ok, needle", [
    # nvidia_peermem loaded: GPUDirect RDMA whatever DMA-BUF says
    (_host(gdr=gdr_text(peermem=True, dmabuf_config=None), nvrm=nvrm_text(open_module=False), kernel="5.4.0-216"),
     True, ""),
    # DMA-BUF: the open kernel module on a kernel >= 5.12
    (_host(gdr=gdr_text(peermem=False)), True, ""),
    (_host(gdr=gdr_text(peermem=False, dmabuf_config=None)), True, ""),  # /boot config unreadable: not judged
    (_host(gdr=gdr_text(peermem=False), nvrm=nvrm_text(open_module=False)), False,
     "GPUDirect RDMA unavailable: nvidia_peermem not loaded and DMA-BUF unavailable (the NVIDIA kernel module is "
     "not the open one)"),
    (_host(gdr=gdr_text(peermem=False), kernel="5.4.0-216-generic"), False,
     "DMA-BUF unavailable (kernel 5.4.0-216-generic < 5.12)"),
    (_host(gdr=gdr_text(peermem=False, dmabuf_config="")), False,
     "DMA-BUF unavailable (CONFIG_DMA_SHARED_BUFFER=unset)"),
])
def test_gpudirect_rdma_peermem_or_dmabuf(fault, ok, needle):
    failures = _node_failures(fault)
    assert (failures == []) is ok, failures
    if needle:
        assert any(f.startswith("Node b200-03: ") and needle in f for f in failures), failures


@pytest.mark.parametrize("fault, ok, needle", [
    (_host(container=container_text(ctk="")), False,
     "Node b200-03: nvidia-container-toolkit not installed (no nvidia-ctk / nvidia-container-cli)"),
    (_host(container=container_text(runtimes='{"runc":{"path":"runc"}}', hook="")), False,
     "Node b200-03: container runtime cannot inject GPUs"),
    (_host(container=container_text(runtimes='{"runc":{"path":"runc"}}', hook="", cdi="nvidia.yaml")), True, ""),
    (_host(container=container_text(runtimes='{"runc":{"path":"runc"}}')), True, ""),  # docker --gpus via the hook
    (_host(container=container_text(runtimes="", podman="/usr/bin/podman", cdi="nvidia.yaml")), True, ""),
    (_host(container=container_text(runtimes="", podman="/usr/bin/podman")), False,
     "Node b200-03: container runtime cannot inject GPUs"),
    (_host(container=container_text(runtimes="")), False,
     "Node b200-03: no container engine answered (docker info / podman)"),
    (_host(devib=(2, "ls: cannot access '/dev/infiniband': No such file or directory")), False,
     "Node b200-03: /dev/infiniband has 0 uverbs device(s), no rdma_cm (requires >= 8 uverbs and rdma_cm"),
    (_host(devib=devib_text(uverbs=7)), False, "Node b200-03: /dev/infiniband has 7 uverbs device(s) (requires >= 8"),
    (_host(devib=devib_text(rdma_cm=False)), False,
     "Node b200-03: /dev/infiniband has 10 uverbs device(s), no rdma_cm"),
])
def test_container_runtime_gpu_and_ib_device_mapping(fault, ok, needle):
    failures = _node_failures(fault)
    assert (failures == []) is ok, failures
    if needle:
        assert any(needle in f for f in failures), failures


def test_memlock_must_be_unlimited_without_double_reporting():
    big = str(128 * 1024 * 1024)  # ulimit -l in KiB: 128 GiB, above the 64 GiB floor but finite
    failures = _node_failures({"memlock": big})
    assert failures == [f"Node b200-03: memlock (ulimit -l) is '{128 * GIB}' bytes, not 'unlimited' (the host GPU "
                        "runtime stack requires unlimited locked memory for GPUDirect RDMA registrations)"]
    small = _node_failures({"memlock": "65536"})  # under the floor: the environment check's one failure
    assert len([f for f in small if "memlock" in f]) == 1


def test_fabric_manager_down_on_one_of_24_nodes_fails_the_report(tmp_path, monkeypatch, capsys):
    """Spec scenario: a node whose nvidia-fabricmanager is not running (or of another version) is
    marked failed with its reason and the report's top-level passed is false."""
    nodes = cluster(24, n6=_host(fabricmanager=fm_text(unit="inactive", fm_pid="", nvlsm_pid="")),
                    n19=_host(fabricmanager=fm_text(fm_version="580.65.06-1")))
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    out = tmp_path / "report.json"
    rc = cp.main(["--ssh-hosts", ",".join(nodes), "--expected-nodes", "24", "--output", str(out),
                  "--env-dir", str(tmp_path / "envs")])
    assert rc == 1
    err = capsys.readouterr().err
    down = "Node b200-07: nvidia-fabricmanager is not running (systemctl: inactive, no nv-fabricmanager process)"
    skew = "Node b200-20: nvidia-fabricmanager 580.65.06 does not match NVIDIA driver 580.82.07"
    assert down in err and skew in err
    report = json.loads(out.read_text())
    assert report["passed"] is False
    assert down in report["cluster_failures"] and any(skew in f for f in report["cluster_failures"])
    assert [n for n, r in report["nodes"].items() if not r["passed"]] == ["b200-07", "b200-20"]
    assert report["nodes"]["b200-07"]["host_stack"]["fabricmanager_running"] is False
    assert any("Cluster mixes nvidia-fabricmanager versions" in f for f in report["cluster_failures"])
    assert not (tmp_path / "preflight_env.json").exists() and not (tmp_path / "envs").exists()


def test_offline_inventory_host_stack_compat(tmp_path, capsys):
    """Inventory records without host_stack keep their verdict unless --require-host-stack; a record
    that carries host_stack is always checked."""
    base = {
        "hcas": [{"name": f"mlx5_{i}", "state": "ACTIVE", "rate_gbps": 400.0} for i in range(8)],
        "topo_affinity": [{"gpu_index": i, "hca_name": f"mlx5_{i}", "topo_relation": "PIX"} for i in range(8)],
        "memlock": "unlimited", "shm_gib": 64.0, "cgroup_memory_max_gib": 2048.0, "tmp_data_free_gib": 2200.0,
        "workspace_free_gib": 3500.0, "cpu_affinity_mask": "0-223",
    }
    healthy_hs = {
        "driver_version": DRIVER, "kernel": "6.8.0-60-generic", "kernel_module": nvrm_text().splitlines()[0],
        "fabricmanager": {"state": "active", "version": DRIVER}, "nvlsm": {"state": "active", "version": "2025.06.11"},
        "peermem": True, "container": {"toolkit": "1.17.8", "docker_runtimes": ["nvidia", "runc"]},
        "dev_infiniband": ["rdma_cm"] + [f"uverbs{i}" for i in range(8)],
    }
    inv = tmp_path / "inv.yaml"

    def run(nodes, *extra):
        inv.write_text(yaml.safe_dump({"nodes": nodes}))
        out = tmp_path / "r.json"
        rc = cp.main(["--inventory", str(inv), "--output", str(out), *extra])
        return rc, json.loads(out.read_text()), capsys.readouterr().err

    legacy = [{"name": f"b200-{i:02d}", **base} for i in (1, 2)]
    rc, doc, _ = run(legacy)
    assert rc == 0 and doc["passed"] is True and doc["nodes"]["b200-01"]["host_stack"] == {}
    rc, doc, err = run(legacy, "--require-host-stack")
    assert rc == 1 and doc["passed"] is False
    assert "Node b200-01: host GPU runtime stack not collected" in err

    nodes = [{"name": "b200-01", **base, "host_stack": healthy_hs},
             {"name": "b200-02", **base, "host_stack": {**healthy_hs, "fabricmanager": {"state": "inactive",
                                                                                        "version": DRIVER}}}]
    rc, doc, err = run(nodes)
    assert rc == 1 and doc["passed"] is False
    assert [n for n, r in doc["nodes"].items() if not r["passed"]] == ["b200-02"]
    assert "Node b200-02: nvidia-fabricmanager is not running (systemctl: inactive" in err
    assert doc["nodes"]["b200-01"]["host_stack"]["checked"] is True
    rc, doc, _ = run([nodes[0]], "--require-host-stack")
    assert rc == 0 and doc["passed"] is True


def test_replay_of_a_probe_without_host_stack_sections_fails(tmp_path):
    """A recorded probe always carries host_stack: one taken before the host-stack sections fails
    on every item as unreadable instead of passing silently."""
    node = FakeNode("b200-01")
    old_sections = [n for n in node.sections() if n not in host_stack_sections()]
    old = "\n".join(f"{SECTION} {n}\n{node.sections()[n][1]}\n{RC} {node.sections()[n][0]}" for n in old_sections)
    (tmp_path / f"b200-01{cp.RAW_SUFFIX}").write_text(old + "\n")
    records = cp.replay_probe_dir(tmp_path)
    reports, failures = cp.evaluate_cluster(records)
    assert not reports["b200-01"].passed
    for needle in ("NVIDIA driver version unreadable (missing)", "nvidia-fabricmanager state unreadable (missing)",
                   "NVLink fabric state unreadable (missing)", "GPUDirect RDMA state unreadable (missing)",
                   "container runtime unreadable (missing)", "/dev/infiniband has 0 uverbs device(s), no rdma_cm"):
        assert any(needle in f for f in failures), needle


# ----------------------------------------------------------------------------- 3.1: host memory bill


def test_host_optimizer_state_bill_distinguishes_unsharded_from_edp_zero1():
    """24-node layout (16 banks/node, 194x194 slots, hidden 7168, 16 mount layers): the HostSparseAdamW
    host state is 1.66 TB per node without EDP ZeRO-1 ownership, 0.83 TB with 2 replicas, 0.28 TB with 6."""
    def tb(edp: int) -> float:
        return cp.estimate_host_optimizer_bytes(edp_world_size=edp) / 1e12

    # 3 FP32 tensors + one int32 step counter per slot row, 2 tables x 16 banks x 16 layers
    assert cp.estimate_host_optimizer_bytes(edp_world_size=1) == 2 * 16 * 16 * 194 * 194 * (3 * 7168 * 4 + 4)
    assert tb(1) == pytest.approx(1.66, abs=0.005)
    assert tb(2) == pytest.approx(0.83, abs=0.005) and tb(2) <= 0.83
    assert tb(6) == pytest.approx(0.28, abs=0.005)
    assert cp.edp_host_slot_range(10, 0, 6) == (0, 1) and cp.edp_host_slot_range(10, 5, 6) == (8, 10)
    with pytest.raises(ValueError):
        cp.estimate_host_optimizer_bytes(edp_world_size=0)

    # floor = max(static floor, (optimizer state + reserve) x safety factor)
    unsharded, zero1 = cp.host_memory_bill(1), cp.host_memory_bill(6)
    assert unsharded["required_gib"] == pytest.approx((1543.74 + 256.0) * 1.10, abs=0.05)
    assert unsharded["effective_floor_gib"] == unsharded["required_gib"] > cp.MIN_HOST_MEMORY_GIB
    assert zero1["required_gib"] == pytest.approx((257.43 + 256.0) * 1.10, abs=0.05)
    assert zero1["effective_floor_gib"] == cp.MIN_HOST_MEMORY_GIB  # the static floor still holds
    assert cp.host_memory_bill(None)["required_gib"] is None
    assert cp.PreflightThresholds().effective_min_host_memory_gib == cp.MIN_HOST_MEMORY_GIB
    assert cp.PreflightThresholds(edp_world_size=2, min_host_memory_gib=512.0).effective_min_host_memory_gib == (
        pytest.approx((771.95 + 256.0) * 1.10, abs=0.05))
    assert cp.PreflightThresholds(edp_world_size=6, min_host_memory_gib=256.0).effective_min_host_memory_gib == (
        pytest.approx(564.77, abs=0.05))
    with pytest.raises(ValueError, match="edp_world_size"):
        cp.PreflightThresholds(edp_world_size=0)
    assert [cp.production_edp_world_size(n) for n in (24, 8, 4, 2, 1)] == [6, 2, 1, None, None]


def test_host_memory_floor_follows_the_edp_host_state_ownership():
    # 1600 GiB clears the static 1536 GiB floor, not the 1.66 TB of an unsharded host state.
    nodes = cluster(4, n2={"cgroup": str(1600 * GIB)})
    _, records = probe(nodes)
    assert all(r.passed for r in cp.run_cluster_preflight(records).values())  # static floor only

    unsharded = cp.PreflightThresholds(edp_world_size=1)
    with pytest.raises(cp.PreflightBreakerError) as exc:
        cp.run_cluster_preflight(records, thresholds=unsharded)
    message = str(exc.value)
    assert "Node b200-03: host memory 1600.0 GiB (cgroup memory.max) < 1979.7 GiB" in message
    assert "edp_world_size=1: 1.66 TB = 1543.7 GiB, + 256 GiB reserve, x 1.10" in message and "unsharded" in message
    assert "b200-01" not in message

    # 6-EDP ZeRO-1 ownership: ~0.28 TB per node, the same node passes.
    assert all(r.passed for r in cp.run_cluster_preflight(
        records, thresholds=cp.PreflightThresholds(edp_world_size=6)).values())

    # 2 replicas (0.83 TB per node) on a site with a lowered static floor: the billed floor decides.
    two = cp.PreflightThresholds(edp_world_size=2, min_host_memory_gib=512.0)
    _, small = probe(cluster(4, n1={"cgroup": str(1000 * GIB)}))
    with pytest.raises(cp.PreflightBreakerError, match=r"Node b200-02: host memory 1000.0 GiB .* < 1130.7 GiB"):
        cp.run_cluster_preflight(small, thresholds=two)
    _, enough = probe(cluster(4, n1={"cgroup": str(1200 * GIB)}))
    assert all(r.passed for r in cp.run_cluster_preflight(enough, thresholds=two).values())


def test_cli_bills_the_production_layout_unsharded_unless_edp_zero1_is_declared(tmp_path, monkeypatch, capsys):
    nodes = cluster(24, n16={"cgroup": str(1600 * GIB)})
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    hosts = ",".join(nodes)

    # Default on the EP=32 layout: the conservative bill (a trainer without EDP ZeRO-1 ownership).
    assert cp.main(["--ssh-hosts", hosts]) == 1
    captured = capsys.readouterr()
    assert "host memory floor 1979.7 GiB/node: HostSparseAdamW host state 1.66 TB at edp_world_size=1" in captured.out
    assert "Node b200-17: host memory 1600.0 GiB (cgroup memory.max) < 1979.7 GiB" in captured.err

    # Declared 6-EDP ZeRO-1 ownership: 0.28 TB per node, the static floor decides and the node passes.
    env_out = tmp_path / "env.json"
    assert cp.main(["--ssh-hosts", hosts, "--edp-world-size", "6", "--env-out", str(env_out)]) == 0
    assert "host memory floor 1536.0 GiB/node: HostSparseAdamW host state 0.28 TB at edp_world_size=6" in (
        capsys.readouterr().out)
    env = json.loads(env_out.read_text())
    assert env["thresholds"]["edp_world_size"] == 6 and env["host_memory_bill"]["edp_world_size"] == 6
    assert env["host_memory_bill"]["optimizer_state_tb"] == pytest.approx(0.276, abs=0.001)

    # More replicas than the layout has is a usage error, not a smaller bill.
    assert cp.main(["--ssh-hosts", hosts, "--edp-world-size", "12"]) == 2
    assert "exceeds the layout's EDP=6" in capsys.readouterr().err

    # Not an EP=32 layout (2 nodes): no optimizer-state bill, the static floor only.
    pair = cluster(2)
    monkeypatch.setattr(cp, "ssh_runner", lambda opts=(): FakeSsh(pair))
    assert cp.main(["--ssh-hosts", ",".join(pair)]) == 0
    assert "host memory floor" not in capsys.readouterr().out
