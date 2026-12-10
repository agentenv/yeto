"""Unit tests for Tasks 1.1, 1.2, 1.3, and 2.1 of PRM-V6 B200 onboarding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yeto.launch import engine_images, host_info, k31_checks, node_inventory, own_node_checks, ssh_node_storage
from yeto.prm_v6 import cluster_preflight, hf_model_stage


# --- Helpers ------------------------------------------------------------------

def _make_node(name: str, host: str, cards: int = 8, hbm: float = 179.06, memory: float = 3072.0, **kwargs):
    raw = {
        "name": name,
        "host": host,
        "device_family": "cuda",
        "cpu_arch": "x86_64",
        "card": "B200",
        "cards_per_node": cards,
        "hbm_gib": hbm,
        "host_memory_gib": memory,
        **kwargs,
    }
    return node_inventory.parse_node(raw, index=0)


# --- Task 1.1: SSHPiper deduplication & physical host verification -------------

def test_sshpiper_shared_gateway_8_nodes_treated_as_distinct(tmp_path):
    ssh_cfg = tmp_path / "ssh_config"
    cfg_lines = []
    nodes = []
    for i in range(1, 9):
        alias = f"b200-{i}"
        cfg_lines.append(
            f"Host {alias}\n"
            f"    HostName ssh-us-west-3.pyromind.ai\n"
            f"    Port 2222\n"
            f"    User jp-pod-{i}\n"
            f"    HostKeyAlias {alias}\n"
        )
        nodes.append(_make_node(alias, alias))
    ssh_cfg.write_text("\n".join(cfg_lines))

    # Static identity keys should all be distinct
    identities = [own_node_checks.static_identity_key(n, ssh_config=ssh_cfg) for n in nodes]
    assert len(set(identities)) == 8

    # No two nodes should be considered the same machine
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            assert not own_node_checks.same_machine(nodes[i], None, nodes[j], None, ssh_config=ssh_cfg)


def test_sshpiper_duplicate_static_identity_caught(tmp_path):
    ssh_cfg = tmp_path / "ssh_config"
    ssh_cfg.write_text(
        "Host b200-1\n"
        "    HostName ssh-us-west-3.pyromind.ai\n"
        "    Port 2222\n"
        "    User jp-pod-1\n"
        "    HostKeyAlias b200-1\n"
        "Host b200-1-dup\n"
        "    HostName ssh-us-west-3.pyromind.ai\n"
        "    Port 2222\n"
        "    User jp-pod-1\n"
        "    HostKeyAlias b200-1\n"
    )
    node1 = _make_node("b200-1", "b200-1")
    node2 = _make_node("b200-1-dup", "b200-1-dup")

    assert own_node_checks.same_machine(node1, None, node2, None, ssh_config=ssh_cfg)


def test_missing_host_key_alias_emits_actionable_hint():
    # 2 nodes sharing port 2222 with different users but without HostKeyAlias
    node1 = _make_node("b200-1", "jp-pod-1@ssh-us-west-3.pyromind.ai:2222")
    node2 = _make_node("b200-2", "jp-pod-2@ssh-us-west-3.pyromind.ai:2222")

    hints = own_node_checks.check_gateway_host_key_alias([node1, node2])
    assert len(hints) == 1
    hint = hints[0]
    assert hint.level == own_node_checks.WARN
    assert "share gateway ssh-us-west-3.pyromind.ai:2222" in hint.text
    assert "HostKeyAlias" in hint.text
    assert "Host b200-1" in hint.text


def test_verify_distinct_physical_hosts_passes_clean_probes():
    probes = [
        {
            "node": f"b200-{i}",
            "boot_id": f"boot-id-uuid-{i}",
            "gpu_uuids": [f"GPU-uuid-{i}-{card}" for card in range(8)],
        }
        for i in range(1, 9)
    ]
    # Should complete without error
    assert own_node_checks.verify_distinct_physical_hosts(probes) == []


def test_verify_distinct_physical_hosts_rejects_gpu_uuid_collision():
    probes = [
        {"node": "b200-1", "boot_id": "boot-1", "gpu_uuids": ["GPU-AAA", "GPU-BBB"]},
        {"node": "b200-2", "boot_id": "boot-2", "gpu_uuids": ["GPU-BBB", "GPU-CCC"]},
    ]
    with pytest.raises(own_node_checks.DuplicatePhysicalHostError) as exc_info:
        own_node_checks.verify_distinct_physical_hosts(probes)
    assert "nodes b200-1 and b200-2 point to the same physical host" in str(exc_info.value)
    assert "GPU-BBB" in str(exc_info.value)


def test_verify_distinct_physical_hosts_rejects_boot_id_collision():
    probes = [
        {"node": "b200-1", "boot_id": "boot-same", "gpu_uuids": ["GPU-1"]},
        {"node": "b200-2", "boot_id": "boot-same", "gpu_uuids": ["GPU-2"]},
    ]
    with pytest.raises(own_node_checks.DuplicatePhysicalHostError) as exc_info:
        own_node_checks.verify_distinct_physical_hosts(probes)
    assert "identical boot_id boot-same" in str(exc_info.value)


# --- Task 1.2: cgroup v2 RAM, storage validation, B200 admission ---------------

def test_cgroup_v2_memory_max_calculation():
    # 'max' indicates no limit
    assert host_info.parse_cgroup_memory_max("max") is None
    assert host_info.parse_cgroup_memory_max(None) is None

    # Numeric limit: 2.64 TiB = 2.64 * 1024**4 bytes
    limit_bytes = int(2.64 * (1024 ** 4))
    assert host_info.parse_cgroup_memory_max(str(limit_bytes)) == limit_bytes

    # MemTotal: 3.0 TiB in kB
    meminfo = f"MemTotal:        {int(3.0 * (1024 ** 3))} kB\nMemFree: 1000 kB\n"
    mem_total_bytes = host_info.parse_meminfo_bytes(meminfo)
    assert mem_total_bytes == int(3.0 * (1024 ** 4))

    # Effective host RAM is min(3.0 TiB, 2.64 TiB) = 2.64 TiB
    effective_bytes = host_info.effective_host_memory_bytes(mem_total_bytes, limit_bytes)
    assert effective_bytes == limit_bytes
    effective_gib = host_info.effective_host_memory_gib(mem_total_bytes, limit_bytes)
    assert effective_gib == pytest.approx(2.64 * 1024, rel=1e-2)


def test_node_inventory_cgroup_memory_max_gib():
    node = _make_node(
        "b200-1",
        "b200-1",
        host_memory_gib=3072.0,
        cgroup_memory_max_gib=2703.36,  # 2.64 TiB
        shm_size_gib=32.0,
    )
    assert node.cgroup_memory_max_gib == 2703.36
    assert node.shm_size_gib == 32.0
    assert node.effective_host_memory_gib == 2703.36


def test_validate_prm_v6_storage_rejects_workspace_for_optimizer():
    # Reject sparse optimizer checkpoint pointing under /workspace
    with pytest.raises(ValueError, match="cannot point under /workspace or shared network FS"):
        ssh_node_storage.validate_prm_v6_storage(
            optimizer_checkpoint_path="/workspace/prm_optimizer/ckpt_0",
            tmp_data_free_bytes=2500 * (1024 ** 3),
        )


def test_validate_prm_v6_storage_dual_rolling_slots_and_workspace_headroom():
    # 830 GiB * 2 + 100 GiB margin = 1760 GiB needed
    insufficient_free = 1500 * (1024 ** 3)
    with pytest.raises(ValueError, match="insufficient for dual rolling optimizer slots"):
        ssh_node_storage.validate_prm_v6_storage(
            optimizer_checkpoint_path="/tmp/data/optimizer/ckpt_0",
            tmp_data_free_bytes=insufficient_free,
        )

    # Sufficient local free space, but workspace headroom < 1.0 TB
    sufficient_local = 2200 * (1024 ** 3)
    insufficient_ws = 800 * (1024 ** 3)
    with pytest.raises(ValueError, match="below the 1000.0 GiB .* safety reserve"):
        ssh_node_storage.validate_prm_v6_storage(
            optimizer_checkpoint_path="/tmp/data/optimizer/ckpt_0",
            tmp_data_free_bytes=sufficient_local,
            workspace_free_bytes=insufficient_ws,
        )

    # All sufficient
    sufficient_ws = 2500 * (1024 ** 3)
    ssh_node_storage.validate_prm_v6_storage(
        optimizer_checkpoint_path="/tmp/data/optimizer/ckpt_0",
        tmp_data_free_bytes=sufficient_local,
        workspace_free_bytes=sufficient_ws,
    )


def test_b200_visible_gib_registration():
    assert "B200" in k31_checks.TORCH_VISIBLE_GIB
    assert k31_checks.TORCH_VISIBLE_GIB["B200"] == pytest.approx(179.06, abs=0.5)


def test_prm_v6_training_admission():
    # 64-GPU PRM-V6 on B200 with 2.64 TiB effective RAM passes
    report = k31_checks.check_prm_v6_training_admission(
        recipe="kimi_k31_prm_v6",
        total_gpus=64,
        gpu="B200",
        effective_host_ram_gib=2703.36,
        active_banks=64,
    )
    assert report["status"] == "admitted"

    # Effective host RAM < 1086 GiB is rejected
    with pytest.raises(ValueError, match="requires at least 1086 GiB effective host RAM"):
        k31_checks.check_prm_v6_training_admission(
            recipe="kimi_k31_prm_v6",
            total_gpus=64,
            gpu="B200",
            effective_host_ram_gib=1000.0,
            active_banks=64,
        )

    # Attempting 256 banks all at once requiring 3.31 TB > 2.64 TiB is rejected
    with pytest.raises(ValueError, match="attempted 256 active banks requiring 3310 GiB host RAM"):
        k31_checks.check_prm_v6_training_admission(
            recipe="kimi_k31_prm_v6",
            total_gpus=64,
            gpu="B200",
            effective_host_ram_gib=2703.36,
            active_banks=256,
        )


def test_prm_v6_serving_admission():
    # Single-node 1x8 B200 strictly rejected
    with pytest.raises(ValueError, match="strictly requires multi-node cluster"):
        k31_checks.check_prm_v6_serving_admission(
            recipe="kimi_k31_prm_v6",
            gpu="B200",
            nnodes=1,
            gpus_per_node=8,
        )

    # 2x8 B200 with 64 banks HBM admitted
    res1 = k31_checks.check_prm_v6_serving_admission(
        recipe="kimi_k31_prm_v6",
        gpu="B200",
        nnodes=2,
        gpus_per_node=8,
        serving_mode="hbm",
        active_banks=64,
    )
    assert res1["status"] == "admitted"

    # 2x8 B200 with 256 banks ddr5_offload admitted
    res2 = k31_checks.check_prm_v6_serving_admission(
        recipe="kimi_k31_prm_v6",
        gpu="B200",
        nnodes=2,
        gpus_per_node=8,
        serving_mode="ddr5_offload",
        active_banks=256,
        effective_host_ram_gib=2703.36,
    )
    assert res2["status"] == "admitted"

    # 2x8 B200 with 256 banks in pure HBM rejected (requires 3 nodes or ddr5_offload)
    with pytest.raises(ValueError, match="requires at least 3 nodes"):
        k31_checks.check_prm_v6_serving_admission(
            recipe="kimi_k31_prm_v6",
            gpu="B200",
            nnodes=2,
            gpus_per_node=8,
            serving_mode="hbm",
            active_banks=256,
        )

    # 3x8 B200 with 256 banks in pure HBM admitted
    res3 = k31_checks.check_prm_v6_serving_admission(
        recipe="kimi_k31_prm_v6",
        gpu="B200",
        nnodes=3,
        gpus_per_node=8,
        serving_mode="hbm",
        active_banks=256,
    )
    assert res3["status"] == "admitted"


def test_single_node_kimi_k31_rejected_on_b200():
    # Resolving single-node kimi_k31 on 1x8 B200 must fail with _K31_MIN_NODE_GIB check
    node = _make_node("b200-1", "b200-1", cards=8, hbm=179.06)
    with pytest.raises(engine_images.ImageIncompatible) as exc_info:
        engine_images.resolve(node, "kimi_k31")
    assert "needs a node of at least 2304 GiB HBM, the node has 1432.48" in str(exc_info.value)


# --- Task 1.3: Hugging Face model staging & shard verification -----------------

def test_hf_model_stage_workspace_headroom(tmp_path):
    # Free space check with mock usage
    ok, free_bytes, msg = hf_model_stage.check_workspace_headroom(
        target_dir=tmp_path,
        base_bytes=100,
        reserved_bytes=100,
    )
    assert ok
    assert "available" in msg


def test_hf_model_stage_shard_verification_complete(tmp_path):
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_content = {
        "metadata": {"total_size": 3000},
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
            "model.layers.0.weight": "model-00002-of-00003.safetensors",
            "model.norm.weight": "model-00003-of-00003.safetensors",
        },
    }
    idx_file.write_text(json.dumps(idx_content))

    for i in range(1, 4):
        shard = tmp_path / f"model-0000{i}-of-00003.safetensors"
        shard.write_bytes(b"x" * 1000)

    result = hf_model_stage.verify_shard_integrity(
        tmp_path,
        expected_shards={
            "model-00001-of-00003.safetensors": 1000,
            "model-00002-of-00003.safetensors": 1000,
            "model-00003-of-00003.safetensors": 1000,
        },
    )
    assert result.is_valid
    assert len(result.valid_shards) == 3
    assert result.covered_tensors == 3


def test_hf_model_stage_detects_missing_and_truncated_shards(tmp_path):
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_content = {
        "weight_map": {
            "t1": "shard-1.safetensors",
            "t2": "shard-2.safetensors",
            "t3": "shard-3.safetensors",
        }
    }
    idx_file.write_text(json.dumps(idx_content))

    # shard-1: valid
    (tmp_path / "shard-1.safetensors").write_bytes(b"x" * 1000)
    # shard-2: truncated (only 200 bytes)
    (tmp_path / "shard-2.safetensors").write_bytes(b"x" * 200)
    # shard-3: missing

    result = hf_model_stage.verify_shard_integrity(
        tmp_path,
        expected_shards={"shard-1.safetensors": 1000, "shard-2.safetensors": 1000, "shard-3.safetensors": 1000},
    )
    assert not result.is_valid
    assert "shard-1.safetensors" in result.valid_shards
    assert "shard-2.safetensors" in result.truncated_shards
    assert "shard-3.safetensors" in result.missing_shards


def test_hf_model_stage_resumable_download_skips_complete_shards(tmp_path):
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_content = {
        "weight_map": {
            "t1": "shard-1.safetensors",
            "t2": "shard-2.safetensors",
        }
    }
    idx_file.write_text(json.dumps(idx_content))
    # shard-1 is already complete
    (tmp_path / "shard-1.safetensors").write_bytes(b"x" * 1000)

    downloaded_shards = []

    def mock_downloader(repo_id, local_dir, requested_shards):
        downloaded_shards.extend(requested_shards)
        # Complete shard-2
        (local_dir / "shard-2.safetensors").write_bytes(b"x" * 1000)

    result = hf_model_stage.stage_model(
        target_dir=tmp_path,
        check_headroom=False,
        expected_shards={"shard-1.safetensors": 1000, "shard-2.safetensors": 1000},
        download_fn=mock_downloader,
    )
    assert result.is_valid
    # Shard 1 should not have been re-downloaded
    assert "shard-1.safetensors" not in downloaded_shards
    assert "shard-2.safetensors" in downloaded_shards


# --- Task 2.1: Cluster preflight hard-lock --------------------------------------

def _make_node_preflight_data(name: str, **overrides) -> dict:
    data = {
        "name": name,
        "hcas": [
            {"name": f"mlx5_{i}", "state": "ACTIVE", "rate_gbps": 400.0, "port": 1, "is_ethernet": False}
            for i in range(8)
        ],
        "topo_affinity": [
            {"gpu_index": i, "hca_name": f"mlx5_{i}", "topo_relation": "PIX"}
            for i in range(8)
        ],
        "memlock": "unlimited",
        "shm_gib": 32.0,
        "cgroup_memory_max_gib": 2703.36,
        "tmp_data_free_gib": 2200.0,
        "workspace_free_gib": 3500.0,
        "cpu_affinity_mask": "0-63,64-127",
    }
    data.update(overrides)
    return data


def test_cluster_preflight_all_green_passes():
    cluster = [_make_node_preflight_data(f"b200-{i}") for i in range(1, 9)]
    reports = cluster_preflight.run_cluster_preflight(cluster)
    assert len(reports) == 8
    for name, r in reports.items():
        assert r.passed
        assert r.nccl_env["NCCL_IB_HCA"] == "=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7"
        assert r.nccl_env["NCCL_IB_GID_INDEX"] == "0"
        assert r.nccl_env["NCCL_NET_GDR_LEVEL"] == "PIX"
        assert r.nccl_env["NCCL_CROSS_NIC"] == "0"


def test_cluster_preflight_trips_breaker_on_degraded_hca():
    cluster = [_make_node_preflight_data(f"b200-{i}") for i in range(1, 9)]
    # Degrade mlx5_3 on node b200-4 to 100 Gb/s
    cluster[3]["hcas"][3] = {
        "name": "mlx5_3",
        "state": "ACTIVE",
        "rate_gbps": 100.0,
        "port": 1,
        "is_ethernet": False,
    }

    with pytest.raises(cluster_preflight.PreflightBreakerError) as exc_info:
        cluster_preflight.run_cluster_preflight(cluster)

    err = str(exc_info.value)
    assert "Node b200-4" in err
    assert "HCA mlx5_3 is degraded at 100 Gb/s" in err


def test_cluster_preflight_trips_breaker_on_down_hca():
    cluster = [_make_node_preflight_data(f"b200-{i}") for i in range(1, 9)]
    # Set mlx5_0 on node b200-2 to DOWN
    cluster[1]["hcas"][0] = {
        "name": "mlx5_0",
        "state": "DOWN",
        "rate_gbps": 400.0,
        "port": 1,
        "is_ethernet": False,
    }

    with pytest.raises(cluster_preflight.PreflightBreakerError) as exc_info:
        cluster_preflight.run_cluster_preflight(cluster)

    err = str(exc_info.value)
    assert "Node b200-2" in err
    assert "HCA mlx5_0 is in non-ACTIVE state: DOWN" in err


def test_cluster_preflight_trips_breaker_on_non_pix_gpu_affinity():
    cluster = [_make_node_preflight_data(f"b200-{i}") for i in range(1, 9)]
    # Set GPU 5 on node b200-6 to non-PIX (SYS)
    cluster[5]["topo_affinity"][5] = {
        "gpu_index": 5,
        "hca_name": "mlx5_5",
        "topo_relation": "SYS",
    }

    with pytest.raises(cluster_preflight.PreflightBreakerError) as exc_info:
        cluster_preflight.run_cluster_preflight(cluster)

    err = str(exc_info.value)
    assert "Node b200-6" in err
    assert "GPU 5 has non-PIX affinity to HCA mlx5_5 (found SYS, expected PIX)" in err


def test_cluster_preflight_trips_breaker_on_insufficient_local_storage():
    cluster = [_make_node_preflight_data(f"b200-{i}") for i in range(1, 9)]
    # Node b200-1 has only 1500 GiB /tmp/data (< 1800 GiB)
    cluster[0]["tmp_data_free_gib"] = 1500.0

    with pytest.raises(cluster_preflight.PreflightBreakerError) as exc_info:
        cluster_preflight.run_cluster_preflight(cluster)

    err = str(exc_info.value)
    assert "Node b200-1" in err
    assert "/tmp/data free space 1500.0 GiB < 1800.0 GiB" in err
