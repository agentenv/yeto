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


class FakeNode:
    """One B200 node's tool output; knobs break exactly one thing."""

    def __init__(self, name: str, *, hca_names: list[str] | None = None, degraded: dict[str, int] | None = None,
                 down: tuple[str, ...] = (), lost_gpus: tuple[int, ...] = (), gpu_mib: int = B200_MIB,
                 non_pix: dict[int, str] | None = None, nvme_gib: float = 3000.0, shared_gib: float = 8000.0,
                 shm_gib: float = 64.0, cgroup: str = "max", memtotal_kb: int = 2 * 1024**3 + 512 * 1024**2,
                 memlock: str = "unlimited", nvme_missing: bool = False, extra_ports: list[dict] | None = None,
                 ssh_rc: int = 0):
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
