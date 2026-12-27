"""Exercise Together's two control planes without credentials, a network, or kubectl."""

import io
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from yeto.cloud import capabilities
from yeto.cost import cleanup
from yeto.cost.ledger import ResourceLedger
from yeto.launch import trainer_island, trainer_loop
from yeto.launch.pool import provider as registry
from yeto.launch.pool import together_provider as tp
from yeto.rl.engine import trainer_remote
from yeto.rl.engine.session_host import pool_preemption


@pytest.mark.parametrize("pool,field", list(tp.FIELDS.items()))
def test_http_sends_only_one_field(monkeypatch, pool, field):
    monkeypatch.setenv("CUSTOM_KEY", "never-echo")
    calls = []

    def request(req, *, timeout):
        assert req.full_url == tp.API_BASE + "/clusters/test"
        assert req.get_header("Authorization") == "Bearer never-echo"
        assert req.get_header("Accept") == "application/json"
        assert req.get_header("User-agent") == "yeto/0.1"
        calls.append((req.method, req.data and json.loads(req.data)))
        return io.BytesIO(b'{"num_gpus": 42}')

    client = tp.TogetherClusterClient("test", api_key_env="CUSTOM_KEY", runner=request)
    assert client.get_cluster()["num_gpus"] == 42
    client.resize(pool, 16)
    assert calls == [("GET", None), ("PUT", {field: 16})]


def test_key_never_in_exception(monkeypatch):
    def fail(req, timeout):
        raise RuntimeError(req.headers)

    client = tp.TogetherClusterClient("test", runner=fail)
    monkeypatch.setenv("TOGETHER_API_KEY", "never-echo")
    with pytest.raises(tp.TogetherError) as exc:
        client.get_cluster()
    assert "never-echo" not in str(exc.value) and exc.value.__context__ is None
    monkeypatch.delenv("TOGETHER_API_KEY")
    with pytest.raises(tp.TogetherError, match="missing"):
        client.get_cluster()


def test_kubectl_scope_and_arguments(monkeypatch):
    monkeypatch.setenv("TOGETHER_API_KEY", "never-echo")
    calls = []

    def run(argv, **kwargs):
        assert "TOGETHER_API_KEY" not in kwargs["env"]
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"items": []}')

    k = tp.KubectlClient(kubeconfig="/k", context="ctx", namespace="ns", runner=run)
    k.pods()
    k.delete("yeto.ticket=t", 30)
    k.annotate("n", True)
    k.cordon("n", True)
    k.annotate("n", False)
    k.cordon("n", False)
    k.exec("p", "true")
    prefix = ["kubectl", "--kubeconfig", "/k", "--context", "ctx"]
    assert all(c[:5] == prefix for c in calls)
    assert "--all-namespaces" in calls[0] and "--namespace" not in calls[0]
    assert calls[1][5:7] == ["--namespace", "ns"] and "--wait=true" in calls[1]
    assert calls[2][5:] == ["annotate", "node", "n", tp.DELETE_ANNOTATION + "=true", "--overwrite"]
    assert calls[3][5:] == ["cordon", "n"] and calls[5][5:] == ["uncordon", "n"]
    assert tp.DELETE_ANNOTATION + "-" in calls[4]
    assert "exec" in calls[6]


class Cluster:
    def __init__(self, record):
        self.record = record
        self.workers = {f"gpu-base-{i}": {"node_id": f"gpu-base-{i}", "num_gpus": 8, "status": "Running",
                                         "marked_for_deletion": False} for i in range(4)}
        self.inventory = {}
        self.desired = {"num_gpus": 32, "num_preemptible_gpus": 0}
        self.live, self.calls, self.writes, self.scripts = [], [], [], []
        self.confirm, self.delete_ok, self.now = True, True, 100.0
        self.log = ""

    def add(self, name, plane="gpu-preemptible"):
        self.inventory[name] = {"metadata": {"name": name, "labels": {tp.DATA_PLANE: plane,
                                                          "feature.node.kubernetes.io/rdma.capable": "true"}},
                                "spec": {}, "status": {"allocatable": {tp.GPU: "8"},
                                                      "conditions": [{"type": "Ready", "status": "True"}]}}
        pool = "preemptible" if plane == "gpu-preemptible" else "on_demand"
        self.workers[name] = {"node_id": name, "num_gpus": 8, "gpu_pool": pool, "marked_for_deletion": False}

    def schedule(self, plane="gpu-preemptible"):
        for i, pod in enumerate(self.live):
            name = f"n{i}"
            self.add(name, plane)
            pod["spec"]["nodeName"] = name
            pod["status"] = {"phase": "Running", "podIP": f"10.0.0.{i + 1}"}

    def get_cluster(self):
        assert self.record.exists()
        self.calls.append("get")
        return {"desired_preemptible_gpus": self.desired["num_preemptible_gpus"],
                "num_gpus": self.desired["num_gpus"], "gpu_worker_nodes": list(self.workers.values()),
                "status": "Ready"}

    def resize(self, pool, target):
        self.calls.append("put")
        self.writes.append((pool, target))
        self.desired[tp.FIELDS[pool]] = target

    def pods(self, selector=None):
        self.calls.append("list" if selector else "all")
        return [p for p in self.live if not selector or all(
            p["metadata"].get("labels", {}).get(k) == v for k, v in (s.split("=") for s in selector.split(",")))]

    def nodes(self):
        return list(self.inventory.values())

    def create(self, pod):
        self.calls.append("create")
        self.live.append(pod)

    def delete(self, selector, timeout):
        self.calls.append("delete")
        if self.delete_ok:
            self.live = [p for p in self.live if p not in self.pods(selector)]

    def annotate(self, name, enabled):
        self.calls.append(("annotate", name, enabled))
        if self.confirm:
            self.workers[name]["marked_for_deletion"] = enabled

    def cordon(self, name, enabled):
        self.inventory[name]["spec"]["unschedulable"] = enabled
        self.calls.append(("cordon", name, enabled))

    def exec(self, name, script, data=None):
        self.scripts.append((name, script, data))
        return "running -"

    def logs(self, name):
        return self.log

    def sleep(self, delay):
        self.now += delay


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TOGETHER_API_KEY", "never-echo")
    source = tmp_path / "checkout"
    (source / "yeto").mkdir(parents=True)
    (source / "yeto" / "__init__.py").write_text("origin = 'checkout'")
    monkeypatch.setattr("yeto.launch.code_pack.REPO_ROOT", source)

    def provider(**kwargs):
        cluster = Cluster(tmp_path / "tickets.json")
        ledger = ResourceLedger(tmp_path / "cost.jsonl", clock=lambda: cluster.now)
        machine = tp.TogetherProvider("run", slots=[0, 1], image="image", cluster_id="test", client=cluster,
                                      kubectl=cluster, clock=lambda: cluster.now, sleep=cluster.sleep,
                                      record=cluster.record, ledger=ledger, **kwargs)
        return machine, cluster

    return provider


def test_slot_proxy_templates_are_stable_across_ranks_and_replacements(make):
    p, _ = make(nodes_per_member=2, env={"YETO_RECORDS_PROXY_PUBLIC_BASE": "http://192.0.2.1:{slot_port:30000}",
                                         "MEMBER": "member-{slot}", "PORT": "{slot_port:10000}"})
    for slot in (0, 1, 2, 3, 1):
        for rank in range(2):
            pod = p._pod("ticket", slot, rank, {"PORT": "{slot_port:20000}", "YETO_SLOT": "-1",
                                                "PATH_ID": "{slot}/{slot}/{unrelated}"})
            env = {e["name"]: e["value"] for e in pod["spec"]["containers"][0]["env"]}
            assert env["YETO_SLOT"] == str(slot)
            assert env["MEMBER"] == f"member-{slot}"
            assert env["YETO_RECORDS_PROXY_PUBLIC_BASE"] == f"http://192.0.2.1:{30000 + slot}"
            assert env["PORT"] == str(20000 + slot)
            assert env["PATH_ID"] == f"{slot}/{slot}/{{unrelated}}"


@pytest.mark.parametrize(("slot", "base"), [(0, 0), (1, 65535)])
def test_invalid_slot_port_fails_before_provisioning(make, slot, base):
    p, cluster = make()
    with pytest.raises(ValueError, match="slot_port"):
        p.order(slot, env={"PORT": f"{{slot_port:{base}}}"})
    assert not cluster.writes


def test_multi_node_order_and_targeted_release(make):
    p, c = make(nodes_per_member=2, weka_host_path="/mnt/host", weka_mount_path="/mnt/weka",
                price_usd_h=3, rdma_resource="rdma/hca", env={"TOGETHER_API_KEY": "never-echo"})
    ticket = p.order(0)
    assert c.writes == [("preemptible", 16)] and c.desired["num_gpus"] == 32
    assert p.status(0, ticket).state == "waiting"
    assert p.run_tickets() == [(0, ticket)] and not p.account_free(0)
    assert p.hourly_cost(ticket) == 3 and p.balance() is None
    assert "never-echo" not in json.dumps(c.live) + p.ledger.path.read_text() + p.record.read_text()
    for pod in c.live:
        assert pod["metadata"]["labels"] == {"yeto.run": "run", "yeto.ticket": ticket, "yeto.pool": "rollout",
                                             "yeto.slot": "0", "yeto.role": "rollout", "yeto.evictable": "true"}
        spec = pod["spec"]
        assert spec["terminationGracePeriodSeconds"] == 270 and spec["tolerations"]
        assert spec["volumes"][0]["hostPath"] == {"type": "Directory", "path": "/mnt/host"}
        container = spec["containers"][0]
        assert container["volumeMounts"][0]["mountPath"] == "/mnt/weka"
        assert container["resources"]["limits"] == {tp.GPU: 8, "rdma/hca": 1}
    c.schedule()
    assert p.status(0, ticket).state == "active"
    c.live.append({"metadata": {"ownerReferences": [{"kind": "DaemonSet"}]}, "spec": {"nodeName": "n0"}})
    c.calls.clear()
    assert p.release(0, ticket)["state"] == "ended"
    assert c.calls.index("delete") < c.calls.index("all") < c.calls.index(("annotate", "n0", True))
    assert c.calls.index(("cordon", "n1", True)) < len(c.calls) - 1 - c.calls[::-1].index("get")
    assert c.calls[-1] == "put" and c.writes[-1] == ("preemptible", 0)
    assert p.status(0, ticket).end_reason == "released" and p.released_by_us(ticket)
    assert p.account_free(0)
    p.release(0, ticket)
    assert len(c.writes) == 2


@pytest.mark.parametrize("case", ["busy", "timeout", "unexpected", "unconfirmed", "late"])
def test_no_shrink_on_unsafe_release(make, case):
    p, c = make(nodes_per_member=2, scale_down_confirm_timeout_s=3)
    t = p.order(0)
    c.schedule()
    workload = {"metadata": {"namespace": "other"}, "spec": {"nodeName": "n1"}, "status": {"phase": "Running"}}
    if case == "busy":
        c.live.append(workload)
    elif case == "late":
        original = c.cordon

        def cordon(name, enabled):
            original(name, enabled)
            if enabled and name == "n1":
                c.live.append(workload)

        c.cordon = cordon
    elif case == "unconfirmed":
        c.delete_ok = False
    elif case == "unexpected":
        c.workers["gpu-base-0"]["marked_for_deletion"] = True
    else:
        c.confirm = False
    with pytest.raises(tp.TogetherError):
        p.release(0, t)
    assert c.writes == [("preemptible", 16)]
    if case in {"busy", "unconfirmed"}:
        assert not any(isinstance(call, tuple) for call in c.calls)
    else:
        for node in ("n0", "n1"):
            assert ("cordon", node, False) in c.calls
            assert (("annotate", node, False) in c.calls) == (("annotate", node, True) in c.calls)
        if case == "late":
            assert ("annotate", "n1", True) not in c.calls
    assert not any(isinstance(call, tuple) and call[1] == "gpu-base-0" for call in c.calls)


@pytest.mark.parametrize("options", [{"gpu_pool": "on_demand"}, {"evictable": False}])
def test_explicit_on_demand_and_bounds(make, options):
    p, c = make(nodes_per_member=2, max_gpus=40, min_gpus=32, **options)
    c.add("gpu-base-0", "gpu")  # one existing node is idle and schedulable
    t = p.order(0)
    assert p.gpu_pool == "on_demand" and not p.evictable
    assert c.writes == [("on_demand", 40)]
    c.workers.pop("gpu-base-0")  # one rank took an existing on-demand worker
    c.schedule("gpu")
    p.release(0, t)
    assert c.writes[-1] == ("on_demand", 32)
    assert pool_preemption({"provider": {"kind": "together", **options}}) == ("together", False)


def test_idle_node_and_discovery(make):
    p, c = make()
    c.add("idle")
    c.desired["num_preemptible_gpus"] = 8
    t = p.order(0)
    assert not c.writes
    assert p.sweep() == [t] and not c.live


@pytest.mark.parametrize("reason", ["condition", "ready", "unschedulable", "marked", "missing"])
def test_preemption_notice_does_not_slide(make, reason):
    p, c = make()
    t = p.order(0)
    c.schedule()
    node = c.inventory["n0"]
    if reason == "condition":
        node["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
    elif reason == "ready":
        node["status"]["conditions"][0]["status"] = "False"
    elif reason == "unschedulable":
        node["spec"]["unschedulable"] = True
    elif reason == "missing":
        c.workers.clear()
    else:
        c.workers["n0"]["marked_for_deletion"] = True
    for phase in ("Running", "Pending"):
        c.live[0]["status"]["phase"] = phase
        s = p.status(0, t)
        assert s.state == ("active" if phase == "Running" else "waiting")
        assert s.preempt_at == 400
        if phase == "Running":
            assert s.gpus == 8
        c.sleep(10)
    c.live[0]["status"]["phase"] = "Failed"
    assert p.status(0, t).end_reason == "preempted"
    c.live.clear()
    assert p.status(0, t).end_reason == "preempted"


def test_registry_offline_config_and_cost(make, tmp_path):
    cfg = {"shard_base": "pool", "slots": [0], "target": 1,
           "provider": {"kind": "together", "image": "img", "command": ["run"], "cluster_id": "id"}}
    assert registry.registered("together").caps.notice_s == capabilities.notice_seconds("together") == 300
    assert capabilities.capability("together", "durable_store").value == "wekafs"
    assert not tp.offline_problems(cfg)
    assert isinstance(registry.load(cfg, "run"), tp.TogetherProvider)
    assert isinstance(tp.pool_ops(cfg).routes, tp.TogetherPodRoute)
    for spot, pool in [(True, "on_demand"), (False, "preemptible")]:
        with pytest.raises(ValueError, match="evictable"):
            make(evictable=spot, gpu_pool=pool)
    p, c = make(price_usd_h=2.5)
    ticket = p.order(0)
    resource, = p.ledger.open_resources()
    assert tp.ledger_cost(resource, c.now + 3600, None).usd == 2.5
    assert tp.cleanup_release(resource, None, True)[0]
    assert tp.cleanup_release(resource, SimpleNamespace(together_delete=lambda r: r.id), False)[2] == ticket


def test_route_exec_and_restart(make):
    p, c = make(command=["sampler"], args=["--name", "a b"])
    t = p.order(0)
    c.schedule()
    m = SimpleNamespace(shard="s", ticket=t, account=0)
    route = tp.TogetherPodRoute(p)
    route.start(m, p.node(0, t), ["s"])
    assert "sampler --name 'a b'" in c.scripts[-1][2]
    assert route.probe(m).joined
    route.restart(m, p.node(0, t), ["s"])
    assert "kill -TERM" in c.scripts[-2][1]
    route.stop(m)


def test_trainer_lifecycle_drains_on_notice(make, tmp_path):
    p, c = make(role="trainer", nodes_per_member=2)
    args = SimpleNamespace(rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2)
    task = SimpleNamespace(envs={"TRAIN": "yes"}, setup="echo setup", run="train")
    island = trainer_island.TrainerIsland("training", "together", sky_task=task)
    binding = trainer_island.together_binding(args, island, provider=p, journal_dir=tmp_path)
    lifecycle = binding.lifecycle(3)
    handle = lifecycle.start(lifecycle.plan_start({}), resume_from=None)
    assert c.writes == [("preemptible", 16)]
    assert trainer_island.read_jobs(tmp_path / trainer_island.JOBS_FILE)["3"] == handle.job.ticket
    c.schedule()
    lifecycle._pump(handle)
    assert "10.0.0.1\n10.0.0.2" in c.scripts[0][2] and "train" in c.scripts[0][2]
    c.inventory["n1"]["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
    lifecycle._pump(handle)
    lifecycle._pump(handle)
    assert sum(tp.MARKER in script for _, script, _ in c.scripts) == 2
    commands = trainer_remote.CommandReader(lifecycle.files, 3).poll()
    assert len(commands) == 1 and commands[0].reason == "PREEMPTED"
    assert binding.release_orphan(3)
    assert not c.live and c.writes[-1] == ("preemptible", 8)
    assert ("cordon", "n0", True) in c.calls and ("cordon", "n1", True) not in c.calls


@pytest.mark.parametrize("handoff", [False, True])
def test_stop_or_handoff_while_waiting_for_a_scheduled_trainer(make, tmp_path, handoff):
    from yeto.launch.island_lifecycle import IslandRecordsFenced

    p, c = make(role="trainer")
    args = SimpleNamespace(rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2)
    island = trainer_island.TrainerIsland("held", "together", sky_task=SimpleNamespace(run="trainer"))
    binding = trainer_island.together_binding(args, island, provider=p, journal_dir=tmp_path)
    lifecycle = binding.lifecycle(0)
    handle = lifecycle.start(lifecycle.plan_start({}), resume_from=None)
    c.schedule()
    if handoff:
        lifecycle.handoff(IslandRecordsFenced("taken over"))
        with pytest.raises(IslandRecordsFenced):
            lifecycle.ready(handle, float("inf"))
        assert c.live and not p.released_by_us(handle.job.ticket)
    else:
        lifecycle.interrupt()
        assert not lifecycle.ready(handle, float("inf"))
        assert not c.live and p.released_by_us(handle.job.ticket)
    assert not c.scripts


def test_stop_bounds_an_existing_drain_even_without_a_final_event(make, tmp_path):
    from yeto.rl.leave_code import LeaveReason

    p, c = make(role="trainer")
    args = SimpleNamespace(rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2)
    island = trainer_island.TrainerIsland("held", "together", sky_task=SimpleNamespace(run="trainer"))
    binding = trainer_island.together_binding(args, island, provider=p, journal_dir=tmp_path)
    lifecycle = binding.lifecycle(0)
    lifecycle.clock, lifecycle.sleep = p.clock, c.sleep
    lifecycle.poll_s, lifecycle.interrupted_drain_s = 1, 3
    handle = lifecycle.start(lifecycle.plan_start({}), resume_from=None)
    c.schedule()
    handle.ready_seen = True
    start = c.now

    def pump(_handle):
        assert c.now - start <= 3
        lifecycle.interrupt()

    lifecycle._pump = pump
    lifecycle.stop(handle, LeaveReason.STOPPED)
    assert c.now - start == 3 and not c.live and handle.released


def test_pending_orders_reserve_idle_nodes_and_share_the_limit(make):
    p, c = make(max_gpus=16)
    c.add("ready")
    c.desired["num_preemptible_gpus"] = 8
    p.order(0)
    assert not c.writes
    second = p.order(1)
    assert c.writes == [("preemptible", 16)]
    c.sleep(1800)
    assert p.status(1, second).end_reason == "start_timeout"
    with pytest.raises(tp.TogetherError, match="live worker GPUs"):
        p.release(1, second)
    assert not p.pods(second)
    assert len(c.live) == 1 and len(c.writes) == 1
    assert not p.released_by_us(second)
    c.add("late")
    p.release(1, second)
    assert c.writes[-1] == ("preemptible", 8)
    assert ("cordon", "late", True) in c.calls and ("cordon", "ready", True) not in c.calls


@pytest.mark.parametrize("second_running", [True, False])
def test_cancel_overlapping_growth_only_removes_unallocated_capacity(make, second_running):
    p, c = make(scale_down_confirm_timeout_s=0)
    first = p.order(0)
    second = p.order(1)
    assert c.writes == [("preemptible", 8), ("preemptible", 16)]
    c.add("free")
    c.add("reserved")
    if second_running:
        c.live[1]["spec"]["nodeName"] = "reserved"
        c.live[1]["status"] = {"phase": "Running"}
    p.release(0, first)
    assert c.writes[-1] == ("preemptible", 8)
    assert [x for x in c.calls if isinstance(x, tuple)] == [("cordon", "free", True), ("annotate", "free", True)]
    assert p.account_free(0) and p.run_tickets() == [(1, second)]
    assert p.status(1, second).state == ("active" if second_running else "waiting")


@pytest.mark.parametrize("occupied", ["running", "pending"])
def test_cancel_unscheduled_growth_after_other_tickets_consume_all_capacity(make, occupied):
    p, c = make(scale_down_confirm_timeout_s=0)
    first = p.order(0)
    second = p.order(1)
    c.add("reserved")
    c.desired["num_preemptible_gpus"] = 8  # another resize already reclaimed the excess
    if occupied == "running":
        c.live[1]["spec"]["nodeName"] = "reserved"
        c.live[1]["status"] = {"phase": "Running"}
    p.release(0, first)
    assert p.account_free(0) and p.run_tickets() == [(1, second)]
    assert len(c.writes) == 2 and not any(isinstance(x, tuple) for x in c.calls)


def test_roll_back_every_node_even_when_one_fails(make):
    p, c = make(nodes_per_member=2, scale_down_confirm_timeout_s=0)
    t = p.order(0)
    c.schedule()
    c.confirm = False
    cordon = c.cordon

    def fail_one(name, enabled):
        if name == "n1" and not enabled:
            raise tp.TogetherError("unavailable")
        cordon(name, enabled)

    c.cordon = fail_one
    with pytest.raises(tp.TogetherError, match="rollback failed"):
        p.release(0, t)
    assert ("cordon", "n0", False) in c.calls
    assert ("annotate", "n1", False) in c.calls
    assert c.writes == [("preemptible", 16)]


def test_release_rechecks_pod_ownership(make):
    p, c = make()
    t = p.order(1)
    c.schedule()
    with pytest.raises(PermissionError):
        p.release(0, t)
    assert "delete" not in c.calls
    c.live[0]["metadata"]["name"] = "foreign"
    with pytest.raises(PermissionError):
        p.release(1, t)
    assert "delete" not in c.calls


def test_partial_order_failure_cleans_up_only_this_ticket(make):
    p, c = make(nodes_per_member=2, scale_up_cluster=False, scale_down_cluster=False)
    create = c.create

    def fail_second(pod):
        if c.live:
            raise tp.TogetherError("no capacity")
        create(pod)

    c.create = fail_second
    with pytest.raises(tp.TogetherError, match="capacity"):
        p.order(0)
    assert not c.live and not c.writes
    assert not p.ledger.open_resources()


def test_pool_dry_run_with_weka_and_no_bucket_env(tmp_path, monkeypatch):
    from yeto.launch.nc import pool_run
    from yeto.launch.rollout import pools

    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path))
    config = tmp_path / "pool.json"
    config.write_text(json.dumps({"target": 1, "shard_base": "gpu", "slots": [1],
                                  "provider": {"kind": "together", "cluster_id": "test", "image": "i",
                                               "command": ["sample"], "price_usd_h": 1.25}}))
    uri = f"weka://{tmp_path}/store"
    ref, = pools.resolve({"store": uri, "pool": {"config": str(config)}}, tmp_path)
    cfg = ref.load()
    assert cfg["provider"]["store"] == uri
    assert tp.pool_ops(cfg).provider.env["YETO_RL_STORE_WEKA_URI"] == uri
    assert pool_run.dry_run(cfg, ref.config) == 0


def test_trainer_options_and_secret_delivery(make, tmp_path):
    args = SimpleNamespace(rl_together_config={"cluster_id": "id", "use_spot": False})
    options = trainer_island.together_options(args)
    assert options["gpu_pool"] == "on_demand" and options["evictable"] is False
    p, c = make(role="trainer")
    secrets = {"TOGETHER_API_KEY": "never-echo", "AWS_SECRET_ACCESS_KEY": "trainer-only"}
    task = SimpleNamespace(secrets=secrets, run="train")
    islands = trainer_island.TogetherTrainerIslands(task, p, name="test", jobs_path=tmp_path / "jobs")
    job = islands.launch(1, None)
    assert "trainer-only" not in json.dumps(c.live)
    c.schedule()
    islands.events(job)
    assert "AWS_SECRET_ACCESS_KEY=trainer-only" in c.scripts[0][2]
    assert "never-echo" not in str(c.scripts)


def test_sampler_spec_and_rank_failure(make, tmp_path):
    p, c = make(nodes_per_member=2)
    ticket = p.order(0)
    c.schedule()
    m = SimpleNamespace(shard="shard-1", ticket=ticket, account=0, data_slot=None, replaces_shard=None)
    (tmp_path / "spec").write_text(json.dumps({"store": "/old/stage", "work_dir": "/work"}))
    route = tp.TogetherPodRoute(p, {"spec": str(tmp_path / "spec"), "run_prefix": "run",
                                    "provider": {"kind": "together", "store": "weka:///run"}})
    route.start(m, p.node(0, ticket), ["shard-1"])
    assert len(c.scripts) == 2
    assert all('"store": "weka:///run"' in data and "--spec" in data for _, _, data in c.scripts)
    c.exec = lambda pod, script: "exited 1" if pod.endswith("-1") else "running -"
    assert route.probe(m).exit_code == 1


def test_worker_inventory_get_schema_and_legacy_fallback():
    pre = {"node_id": "gpu-preemptible-p", "name": "ignore", "num_gpus": "8", "status": "Running"}
    od = {"node_id": "gpu-q", "num_gpus": 4, "status": "Running"}
    dead = [{"node_id": str(i), "num_gpus": 8, "status": state}
            for i, state in enumerate(("Deleted", "TERMINATED"))]
    cluster = {"desired_preemptible_gpus": 8, "num_preemptible_gpus": 99, "num_gpus": 4, "desired_gpus": 40,
               "gpu_worker_nodes": [pre, od, *dead, {"name": "system", "num_gpus": None}],
               "workers": [{"name": "obsolete", "num_gpus": 8}]}
    assert tp._workers(cluster) == {"gpu-preemptible-p": pre, "gpu-q": od}
    for pool, count in [("on_demand", 4), ("preemptible", 8)]:
        assert tp._count(cluster, pool) == tp._allocated_gpus(cluster, pool) == count
    cluster["allocated_preemptible_gpus"] = 0
    assert tp._allocated_gpus(cluster, "preemptible") == 0
    cluster["gpu_worker_nodes"] = []
    assert not tp._workers(cluster)
    legacy = {"workers": cluster["workers"], "num_preemptible_gpus": 8}
    assert set(tp._workers(legacy)) == {"obsolete"}
    assert tp._allocated_gpus(legacy, "preemptible") == tp._count(legacy, "preemptible") == 8
    assert tp._count({"desired_gpus": 16}, "on_demand") == 16


@pytest.mark.parametrize("when", ["before", "confirm"])
@pytest.mark.parametrize("change", [{"allocated_preemptible_gpus": 0}, {"allocated_preemptible_gpus": 16},
                                    {"num_gpus": 24}, {"num_gpus": 40}, {"status": "Updating"},
                                    {"desired_preemptible_gpus": 16}])
def test_never_resize_unstable_cluster(make, when, change):
    p, c = make()
    t = p.order(0)
    c.schedule()
    get = c.get_cluster

    def changed():
        state = get()
        if when == "before" or c.workers["n0"]["marked_for_deletion"]:
            state.update(change)
        return state

    c.get_cluster = changed
    with pytest.raises(tp.TogetherError, match="scale-down"):
        p.release(0, t)
    assert c.writes == [("preemptible", 8)]
    if when == "before":
        assert not any(isinstance(call, tuple) for call in c.calls)
    else:
        assert ("annotate", "n0", False) in c.calls and ("cordon", "n0", False) in c.calls


@pytest.mark.parametrize("floor,count", [(0, 2), (3, 1), (8, 1), (9, 0), (16, 0)])
def test_floor_before_cordon_and_exact_target_count(make, floor, count):
    p, c = make(nodes_per_member=2, min_gpus=floor)
    t = p.order(0)
    c.schedule()
    c.calls.clear()
    p.release(0, t)
    actions = [x for x in c.calls if isinstance(x, tuple)]
    assert actions == [(op, f"n{i}", True) for i in range(count) for op in ("cordon", "annotate")]
    for i in range(count):
        cordon = c.calls.index(("cordon", f"n{i}", True))
        annotate = c.calls.index(("annotate", f"n{i}", True))
        assert "all" in c.calls[cordon + 1:annotate]
    assert c.writes[-1] == ("preemptible", 16 - 8 * count)


@pytest.mark.parametrize("reason", ["notice", "draining", "marked", "gone", "terminated"])
def test_preempted_sampler_drain_frees_the_slot_without_shrinking(make, reason):
    p, c = make()
    ticket = p.order(0)
    c.schedule()
    assert p.status(0, ticket).state == "active"
    if reason == "notice":
        c.inventory["n0"]["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
    elif reason == "draining":
        c.workers["n0"]["status"] = "Draining"
    elif reason == "marked":
        c.workers["n0"]["marked_for_deletion"] = True
    else:
        c.live.clear()
        del c.inventory["n0"]
        if reason == "terminated":
            c.workers["n0"]["status"] = "Terminated"
        else:
            del c.workers["n0"]
    ops = registry.ProviderPoolOps(p)
    ops.drain(SimpleNamespace(ticket=ticket, account=0))
    assert ops.released_by_us(ticket) and p.account_free(0) and not p.sweep()
    assert not c.live and not p.ledger.open_resources()
    assert c.writes == [("preemptible", 8)] and not any(isinstance(x, tuple) for x in c.calls)


@pytest.mark.parametrize("floor,reason", [(8, "notice"), (0, "notice"), (0, "draining"), (0, "marked"), (0, "gone")])
def test_preempting_sibling_is_skipped(make, floor, reason):
    p, c = make(nodes_per_member=2, min_gpus=floor)
    t = p.order(0)
    c.schedule()
    if reason == "notice":
        c.inventory["n0"]["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
    elif reason == "draining":
        c.workers["n0"]["status"] = "Draining"
    elif reason == "marked":
        c.workers["n0"]["marked_for_deletion"] = True
    else:
        del c.inventory["n0"], c.workers["n0"]
    assert p.sweep() == [t] and p.account_free(0)
    assert c.writes[-1] == ("preemptible", 8)
    assert [x for x in c.calls if isinstance(x, tuple)] == [("cordon", "n1", True), ("annotate", "n1", True)]


def test_healthy_unmapped_rank_keeps_release_retryable(make):
    p, c = make(nodes_per_member=2)
    ticket = p.order(0)
    c.schedule()
    c.workers["n1"]["node_id"] = "opaque"
    with pytest.raises(tp.TogetherError, match="n1"):
        p.release(0, ticket)
    assert not p.account_free(0) and c.writes == [("preemptible", 16)]
    c.workers["n1"]["host_name"] = "n1"
    assert p.sweep() == [ticket] and c.writes[-1] == ("preemptible", 0)


@pytest.mark.parametrize("reason", ["preemption", "not_ready", "marked", "worker_missing", "k8s_error", "api_error"])
def test_rollback_requires_live_healthy_unmarked_worker(make, reason):
    p, c = make()
    t = p.order(0)
    c.schedule()

    def unavailable():
        raise tp.TogetherError("unavailable")

    def abort(names, **kwargs):
        node = c.inventory["n0"]
        if reason == "preemption":
            node["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
        elif reason == "not_ready":
            node["status"]["conditions"][0]["status"] = "False"
        elif reason == "marked":
            c.confirm = False  # removing the annotation does not clear the live mark
        elif reason == "worker_missing":
            del c.workers["n0"]
            c.confirm = False
        elif reason == "k8s_error":
            c.nodes = unavailable
        else:
            c.get_cluster = unavailable
        raise tp.TogetherError("aborted")

    p._confirm = abort
    with pytest.raises(tp.TogetherError):
        p.release(0, t)
    assert ("cordon", "n0", False) not in c.calls
    if reason in {"preemption", "not_ready", "k8s_error"}:
        assert ("annotate", "n0", False) not in c.calls
    assert c.writes == [("preemptible", 8)]


@pytest.mark.parametrize("stamp,start", [("1970-01-01T00:00:42.500Z", 42.5), ("bad", 100)])
def test_notice_uses_condition_time_and_pending_waits(make, stamp, start):
    p, c = make()
    t = p.order(0)
    c.schedule()
    c.inventory["n0"]["status"]["conditions"].append(
        {"type": "TogetherPreemptionNotified", "status": "True", "lastTransitionTime": stamp})
    c.live[0]["status"]["phase"] = "Pending"
    status = p.status(0, t)
    assert status.state == "waiting" and status.preempt_at == start + 300
    c.sleep(10)
    c.live[0]["status"]["phase"] = "Running"
    assert p.status(0, t) == tp.LeaseStatus("active", gpus=8, preempt_at=start + 300)


def test_free_nodes_cover_order_despite_reservation(make):
    p, c = make(base_reserved_gpus=8)
    c.add("ready")
    c.desired["num_preemptible_gpus"] = 8
    p.order(0)
    assert not c.writes


@pytest.mark.parametrize("unsafe", [None, "busy", "updating"])
def test_failed_unscheduled_order_retires_only_new_idle_capacity(make, unsafe):
    p, c = make(base_reserved_gpus=8, scale_down_confirm_timeout_s=1)
    c.add("old")
    c.inventory["old"]["spec"]["unschedulable"] = True
    c.desired["num_preemptible_gpus"] = 8

    def fail(pod):
        c.add("new")
        if unsafe == "busy":
            c.live.append({"metadata": {}, "spec": {"nodeName": "new"}, "status": {"phase": "Running"}})
        if unsafe == "updating":
            get = c.get_cluster
            c.get_cluster = lambda: dict(get(), status="Scaling")
        raise tp.TogetherError("creation failed")

    c.create = fail
    with pytest.raises(tp.TogetherError, match="creation failed"):
        p.order(0)
    assert c.writes == [("preemptible", 16)] + ([] if unsafe else [("preemptible", 8)])
    assert ("cordon", "old", True) not in c.calls
    assert (("annotate", "new", True) in c.calls) == (not unsafe)


def test_probe_uses_delivered_spec_even_after_restart(make, tmp_path, monkeypatch):
    from yeto.launch.nc import cli

    p, c = make()
    ticket = p.order(0)
    c.schedule()
    m = SimpleNamespace(account=0, ticket=ticket, shard="s")
    cfg = {"spec": str(tmp_path / "base.json"), "run_prefix": "prefix"}
    monkeypatch.setattr(cli, "render_spec", lambda *_: {"event_tape": "/actual/run/shard-s.jsonl"})
    tp.TogetherPodRoute(p, cfg).start(m, c.live, ["s"])
    tp.TogetherPodRoute(p, cfg).probe(m)
    assert "/actual/run/shard-s*.jsonl" in c.scripts[-1][1]


def test_registry_labels_and_dual_credential_check(make, monkeypatch):
    p, c = make(role="role/with spaces", api_key_env="CUSTOM_KEY")
    assert p.labels["yeto.role"] == tp._label(p.role)
    monkeypatch.setenv("CUSTOM_KEY", "another-secret")
    for key in ("never-echo", "another-secret"):
        with pytest.raises(ValueError, match="credentials"):
            p.order(0, env={"OTHER": key})
    assert not c.live
    section = {"kind": "together", "factory": "registry", "cluster_id": "test", "image": "img"}
    assert tp.registry_factory({"provider": section, "shard_base": "s", "slots": [0]}, "run", section).image == "img"


def test_cleanup_releases_only_trainer_by_default(make, monkeypatch):
    trainer, _ = make(role="trainer", pool="trainer")
    rollout, _ = make()
    trainer_id = trainer.order(1)
    rollout_id = rollout.order(0)
    monkeypatch.setattr(ResourceLedger, "for_run", lambda run: trainer.ledger)
    deleted = []
    assert cleanup.cleanup_run("run", SimpleNamespace(together_delete=lambda r: deleted.append(r.id)))
    assert deleted == [trainer_id]
    assert [r.id for r in trainer.ledger.open_resources()] == [rollout_id]


def test_final_logs_carry_stopped_cut_even_when_rank_disappears(make, tmp_path):
    p, c = make(role="trainer", nodes_per_member=2)
    args = SimpleNamespace(rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2)
    island = trainer_island.TrainerIsland("test", "together", sky_task=SimpleNamespace(run="trainer"))
    binding = trainer_island.together_binding(args, island, provider=p, journal_dir=tmp_path)
    lifecycle = binding.lifecycle(1)
    handle = lifecycle.start(lifecycle.plan_start({}), resume_from=None)
    c.schedule()
    lifecycle._pump(handle)
    c.live.pop()
    c.log = "YETO_RL_EVENT " + json.dumps({
        "island_id": 0, "time_unix": 1, "incarnation": 1, "event": trainer_remote.EVENT,
        "phase": "stopped", "state": "stopped", "cut": {"cut_id": "final", "policy_version": 4, "trigger": "preempt"},
    })
    lifecycle._pump(handle)
    assert handle.island_ended and handle.cut.cut_id == "final" and handle.cut.policy_version == 4


def test_trainer_rank_failure_and_bounded_poll_retries(make, tmp_path):
    p, c = make(role="trainer", nodes_per_member=2)
    islands = trainer_island.TogetherTrainerIslands(SimpleNamespace(run="train"), p, name="train",
                                                     jobs_path=tmp_path / "jobs")
    job = islands.launch(1, None)
    c.schedule()
    status = p.status

    def transient(*args):
        raise tp.TogetherError("transient")

    p.status = transient
    islands.events(job)
    assert job.poll_errors == 1 and islands.alive(job)
    p.status = status
    islands.events(job)
    assert job.poll_errors == 0 and islands.alive(job)
    c.exec = lambda name, script: "exited 42" if name.endswith("-1") else "running -"
    islands.events(job)
    assert not islands.alive(job)
    other = islands.launch(2, None)
    p.status = transient
    for _ in range(islands.MAX_POLL_ERRORS):
        islands.events(other)
    assert not islands.alive(other)


def test_recursive_trainer_mounts_and_nested_credential_guard(make, tmp_path):
    p, _ = make(role="trainer", api_key_env="CUSTOM_KEY")
    src = tmp_path / "source"
    (src / "nested folder").mkdir(parents=True)
    file = src / "nested folder" / "it's binary"
    file.write_bytes(b"\x00\xff")
    task = SimpleNamespace(file_mounts={"~/dest": src}, run="true")
    islands = trainer_island.TogetherTrainerIslands(task, p, name="train", jobs_path=tmp_path / "jobs")
    script = islands._script()
    subprocess.run(["bash", "-c", script], env={"HOME": str(tmp_path)}, cwd=tmp_path, check=True)
    assert (tmp_path / "dest" / file.relative_to(src)).read_bytes() == file.read_bytes()
    file.write_bytes(b"never-echo")
    with pytest.raises(ValueError, match="credentials"):
        islands._script()


@pytest.mark.parametrize("config", ["missing", "bad-json", None, [], {"image": "i"}, {"cluster_id": "c"},
                                    {"gpu_pool": "invalid"}, {"evictable": "false"},
                                    {"gpu_pool": "preemptible", "evictable": False}])
def test_preflight_rejects_bad_together_config(tmp_path, monkeypatch, config):
    monkeypatch.delenv("TOGETHER_CLUSTER_ID", raising=False)
    path = tmp_path / "cfg"
    if isinstance(config, dict) and ("gpu_pool" in config or "evictable" in config):
        config.update(cluster_id="c", image="i")
    if config != "missing":
        path.write_text("{" if config == "bad-json" else json.dumps(config))
    args = SimpleNamespace(rl_trainer_island=0, gpu="together:2x8xB200", rl_together_config=str(path),
                           rl_checkpoint_store="weka:///mnt/weka")
    with pytest.raises(SystemExit, match="--rl-together-config"):
        trainer_loop._check_trainer_island(args)


def test_trainer_binding_owns_role_pool_and_node_count(make, tmp_path, monkeypatch):
    cfg = {"store": "weka:///ignored", "pool": "old", "role": "rollout", "image": "i", "cluster_id": "c",
           "nodes_per_member": 1}
    args = SimpleNamespace(rl_trainer_island=0, gpu="together:2x8xB200", rl_together_config=cfg,
                           rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2)
    trainer_loop._check_trainer_island(args)
    island = trainer_island.TrainerIsland("trainer", "together", spec=SimpleNamespace(num_nodes=2, gpus_per_node=8))
    monkeypatch.setattr(trainer_island, "object_store_binding", lambda args, files, islands, **kw: islands.provider)
    p = trainer_island.together_binding(args, island, journal_dir=tmp_path)
    assert p.pool == p.role == "trainer"
    assert p.nodes_per_member == 2


def test_on_demand_shrink_refuses_an_inconsistent_other_pool(make):
    p, c = make(gpu_pool="on_demand")
    ticket = p.order(0)
    c.schedule("gpu")
    get = c.get_cluster
    c.get_cluster = lambda: dict(get(), allocated_preemptible_gpus=8)
    with pytest.raises(tp.TogetherError, match="scale-down"):
        p.release(0, ticket)
    assert c.writes == [("on_demand", 40)]
    assert not any(isinstance(call, tuple) for call in c.calls)


def test_failed_order_waits_for_new_kubernetes_node(make):
    p, c = make(scale_down_confirm_timeout_s=4)

    def fail(pod):
        c.add("new")
        c.inventory["new"]["status"]["conditions"][0]["status"] = "False"
        raise tp.TogetherError("unavailable")

    def register(delay):
        c.sleep(delay)
        c.inventory["new"]["status"]["conditions"][0]["status"] = "True"

    p.sleep = register
    c.create = fail
    with pytest.raises(tp.TogetherError, match="unavailable"):
        p.order(0)
    assert c.writes == [("preemptible", 8), ("preemptible", 0)]
    assert not p.ledger.open_resources()


def test_transient_final_log_failure_retries_before_reporting_exit(make, tmp_path):
    p, c = make(role="trainer")
    islands = trainer_island.TogetherTrainerIslands(SimpleNamespace(run="train"), p, name="train",
                                                     jobs_path=tmp_path / "jobs")
    job = islands.launch(1, None)
    c.schedule()
    islands.events(job)
    c.live.clear()
    log = c.logs

    def transient(name):
        assert name == job.ticket + "-0"
        raise tp.TogetherError("temporary log outage")

    c.logs = transient
    assert not islands.events(job) and islands.alive(job)
    c.logs = log
    c.log = 'YETO_RL_EVENT {"island_id":0,"time_unix":1,"event":"rl_trainer_lifecycle","phase":"stopped"}'
    event, = islands.events(job)
    assert event["phase"] == "stopped" and not islands.alive(job)


def test_annotation_failure_only_rolls_back_completed_marks(make):
    p, c = make(nodes_per_member=2)
    ticket = p.order(0)
    c.schedule()
    annotate = c.annotate

    def fail_second(name, enabled):
        if name == "n1" and enabled:
            raise tp.TogetherError("annotation rejected")
        annotate(name, enabled)

    c.annotate = fail_second
    with pytest.raises(tp.TogetherError, match="annotation rejected"):
        p.release(0, ticket)
    assert ("annotate", "n0", False) in c.calls and ("annotate", "n1", False) not in c.calls
    assert all(("cordon", node, False) in c.calls for node in ("n0", "n1"))
    assert c.writes == [("preemptible", 16)]


def test_cluster_schema_handles_json_null_fields_and_mixed_pool_allocated():
    cluster = {
        "status": "Ready",
        "num_gpus": 16,
        "desired_preemptible_gpus": None,
        "num_preemptible_gpus": None,
        "allocated_preemptible_gpus": 8,
        "gpu_worker_nodes": None,
        "workers": [
            {"name": "node-a", "num_gpus": 8, "status": "Running"},
            {"name": "node-b", "num_gpus": 8, "status": "Running"},
            {"name": "node-c", "num_gpus": 8, "status": "Running"},
        ],
    }
    assert tp._count(cluster, "preemptible") == 0
    assert tp._count(cluster, "on_demand") == 16
    assert sorted(tp._workers(cluster)) == ["node-a", "node-b", "node-c"]
    assert tp._allocated_gpus(cluster, "on_demand") == 16
    assert tp._allocated_gpus(cluster, "preemptible") == 8


def test_b200_csi_resources_and_selectors(make):
    selectors = {"zone": "west"}
    p, c = make(weka_pvc_name="shared", nodes_per_member=2, node_selector=selectors,
                gpu_product="NVIDIA-B200", cpu_request="96", memory_request="1Ti", memory_limit="2Ti",
                rdma_quantity=8)
    p.order(0)
    assert selectors == {"zone": "west"}
    for rank, pod in enumerate(c.live):
        spec = pod["spec"]
        assert spec["hostIPC"] is True
        assert spec["nodeSelector"] == {
            "zone": "west", tp.DATA_PLANE: "gpu-preemptible", "nvidia.com/gpu.product": "NVIDIA-B200",
            "feature.node.kubernetes.io/rdma.capable": "true", "topology.csi.weka.io/accessible": "true",
        }
        volumes = {v["name"]: v for v in spec["volumes"]}
        assert volumes["weka"] == {"name": "weka", "persistentVolumeClaim": {"claimName": "shared"}}
        assert volumes["shm"]["emptyDir"] == {"medium": "Memory", "sizeLimit": "128Gi"}
        assert volumes["nccl-topology"]["hostPath"] == {
            "path": "/var/run/nvidia-topologyd", "type": "DirectoryOrCreate"}
        container, = spec["containers"]
        assert {v["mountPath"]: v["readOnly"] for v in container["volumeMounts"]} == {
            "/mnt/weka": False, "/dev/shm": False, "/var/run/nvidia-topologyd": False}
        assert container["securityContext"]["capabilities"]["add"] == ["IPC_LOCK", "SYS_RESOURCE", "SYS_PTRACE"]
        devices = {tp.GPU: 8, "rdma/infiniband": 8}
        assert container["resources"] == {"limits": {**devices, "memory": "2Ti"},
                                         "requests": {**devices, "cpu": "96", "memory": "1Ti"}}
        env = {e["name"]: e["value"] for e in container["env"]}
        assert env["YETO_MEMBER_NODE_RANK"] == env["SKYPILOT_NODE_RANK"] == str(rank)
        assert env["YETO_MEMBER_NUM_NODES"] == env["SKYPILOT_NUM_NODES"] == "2"
        wrapper = container["command"][-1]
        assert "ulimit -l unlimited 2>/dev/null || true" in wrapper
        assert "ulimit -n 1048576 2>/dev/null || true" in wrapper
        assert wrapper.index("umask 022") < wrapper.index("exec setsid")
    assert "chmod 600 yeto-launch" in tp._START


def test_mount_validation_and_resource_opt_out(make):
    with pytest.raises(ValueError, match="mutually exclusive"):
        make(weka_pvc_name="shared", weka_host_path="/mnt/disk")
    with pytest.raises(ValueError, match="rdma_quantity"):
        make(rdma_quantity=0)
    p, c = make(shm_size=None, host_ipc=False, capabilities=(), rdma_resource=None, nccl_topo_host_path=None)
    p.order(0)
    spec = c.live[0]["spec"]
    assert spec["nodeSelector"] == {tp.DATA_PLANE: "gpu-preemptible"}
    assert "volumes" not in spec and "hostIPC" not in spec
    container, = spec["containers"]
    assert "volumeMounts" not in container and "securityContext" not in container
    assert container["resources"] == {"limits": {tp.GPU: 8}, "requests": {tp.GPU: 8}}
    p, _ = make(weka_host_path="/data", require_rdma_label=False)
    assert p.node_selector["topology.csi.weka.io/accessible"] == "true"
    assert "feature.node.kubernetes.io/rdma.capable" not in p.node_selector


def test_explicit_weka_label_opt_out_keeps_the_volume(make):
    p, c = make(weka_pvc_name="shared", require_weka_label=False)
    p.order(0)
    spec = c.live[0]["spec"]
    assert "topology.csi.weka.io/accessible" not in spec["nodeSelector"]
    assert spec["volumes"][0]["persistentVolumeClaim"] == {"claimName": "shared"}
    with pytest.raises(ValueError, match="booleans"):
        make(require_weka_label="false")


@pytest.mark.parametrize("alias", ["host_name", "name", "node_id"])
def test_worker_aliases_preserve_accounting_and_targeted_confirmation(make, alias):
    p, c = make()
    c.add("n0")
    c.desired["num_preemptible_gpus"] = 8
    worker = dict(node_id="opaque-id", host_name="host-alias", name="name-alias", num_gpus=8,
                  marked_for_deletion=False, gpu_pool="preemptible")
    worker[alias] = "n0"
    c.workers["n0"] = worker
    t = p.order(0)
    assert not c.writes
    c.schedule()
    c.workers["n0"] = worker
    assert tp._allocated_gpus(c.get_cluster(), "preemptible") == 8
    assert p.status(0, t).preempt_at is None
    p.release(0, t)
    assert p._rows()[t]["resize"]["workers"] == {"n0": worker["node_id"]}
    assert ("cordon", "n0", True) in c.calls and c.writes == [("preemptible", 0)]


def test_inventory_outage_is_not_preemption(make, monkeypatch):
    p, c = make()
    t = p.order(0)
    c.schedule()
    get = c.get_cluster

    def fail():
        raise tp.TogetherError("temporary outage")

    for response in (fail, lambda: {}, lambda: {"status": "Scaling", "gpu_worker_nodes": []},
                     lambda: {"workers": [{"host_name": "n0", "node_id": "opaque"}]},
                     lambda: {"workers": [{}]}, get):
        monkeypatch.setattr(c, "get_cluster", response)
        assert p.status(0, t).preempt_at is None and "preempt_at" not in p._rows()[t]
    c.workers["n0"].update(host_name="n0", node_id="opaque", status="Draining")
    assert p.status(0, t).preempt_at == c.now + p.caps.notice_s


@pytest.mark.parametrize("history", ["Deleted", "TERMINATED"])
def test_status_uses_live_worker_when_hostname_is_reused(make, history):
    p, c = make()
    ticket = p.order(0)
    c.schedule()
    c.workers["n0"].update(node_id="new", host_name="n0")
    c.workers["old"] = dict(c.workers["n0"], node_id="old", status=history, marked_for_deletion=True)
    c.workers["incomplete"] = {"node_id": "other", "host_name": "n0"}
    c.workers["malformed"] = {"host_name": "n0", "num_gpus": "unknown"}
    c.workers["bad"] = {}
    c.workers["null"] = None
    assert p.status(0, ticket).preempt_at is None
    c.workers["n0"]["status"] = "Preempting"
    assert p.status(0, ticket).preempt_at == c.now + p.caps.notice_s


@pytest.mark.parametrize("accepted", [True, False])
def test_durable_resize_after_pod_deletion(make, accepted):
    p, c = make(nodes_per_member=2)
    ticket = p.order(0)
    c.schedule()
    c.workers["n1"].update(host_name="n1", node_id="opaque")
    delete, resize = c.delete, c.resize

    def check_delete(selector, timeout):
        assert p._rows()[ticket]["release_nodes"] == ["n0", "n1"]
        delete(selector, timeout)

    def fail(pool, target):
        if accepted:
            resize(pool, target)
        raise tp.TogetherError("response lost")

    c.delete, c.resize = check_delete, fail
    with pytest.raises(tp.TogetherError, match="response lost"):
        p.release(0, ticket)
    assert not c.live and not p.released_by_us(ticket) and p.ledger.open_resources()
    assert p.run_tickets() == [(0, ticket)]
    c.resize = resize
    resumed = tp.TogetherProvider("run", image="image", cluster_id="test", nodes_per_member=2,
                                  client=c, kubectl=c, ledger=p.ledger, record=p.record)
    assert resumed.sweep() == [ticket]
    assert c.writes == [("preemptible", 16), ("preemptible", 0)]
    assert resumed.released_by_us(ticket) and not p.ledger.open_resources()


def _lose_shrink_response(provider, cluster, accepted):
    ticket = provider.order(0)
    cluster.schedule()
    resize = cluster.resize

    def fail(pool, target):
        if accepted:
            resize(pool, target)
            for name in list(cluster.inventory):
                if cluster.workers[name]["marked_for_deletion"]:
                    del cluster.inventory[name], cluster.workers[name]
        raise tp.TogetherError("response lost")

    cluster.resize = fail
    with pytest.raises(tp.TogetherError, match="response lost"):
        provider.release(0, ticket)
    cluster.resize = resize
    assert provider._rows()[ticket]["resize"] and not provider.released_by_us(ticket)
    return ticket


@pytest.mark.parametrize("accepted", [True, False])
def test_retry_lost_shrink_after_external_grow_uses_worker_ids_and_live_count(make, accepted):
    p, c = make(scale_down_confirm_timeout_s=0)
    first = _lose_shrink_response(p, c, accepted)
    c.resize("preemptible", c.desired["num_preemptible_gpus"] + 16)
    c.add("other")
    c.add("spare")
    c.live.append({"metadata": {}, "spec": {"nodeName": "other"}, "status": {"phase": "Running"}})
    before = list(c.writes)
    p.release(0, first)
    assert p.account_free(0) and not p._rows()[first].get("resize")
    assert c.writes == before + ([] if accepted else [("preemptible", 16)])
    assert not any(isinstance(x, tuple) and x[1] in {"other", "spare"} for x in c.calls)


def test_external_shrink_to_same_target_does_not_hide_a_rejected_put(make):
    p, c = make(scale_down_confirm_timeout_s=0)
    c.desired["num_preemptible_gpus"] = 16
    c.add("old")
    c.add("stays")
    for node in c.inventory.values():
        node["spec"]["unschedulable"] = True
    first = _lose_shrink_response(p, c, False)
    assert p._rows()[first]["resize"]["target"] == 16
    del c.workers["old"], c.inventory["old"]
    c.resize("preemptible", 16)
    p.release(0, first)
    assert c.writes[-1] == ("preemptible", 8) and p.account_free(0)
    assert not c.workers["stays"]["marked_for_deletion"]


@pytest.mark.parametrize("accepted", [True, False])
def test_grow_reconciles_another_tickets_lost_shrink_before_order(make, accepted):
    p, c = make(max_gpus=8, scale_down_confirm_timeout_s=0)
    first = _lose_shrink_response(p, c, accepted)
    second = p.order(1)
    assert c.writes == [("preemptible", 8), ("preemptible", 0), ("preemptible", 8)]
    c.inventory.clear()
    c.workers.pop("n0", None)
    c.schedule()
    c.workers["n0"].update(node_id="replacement", host_name="n0")
    p.release(0, first)
    assert p.released_by_us(first) and p.status(1, second).state == "active"
    assert not c.workers["n0"]["marked_for_deletion"] and len(c.writes) == 3
    p.release(1, second)
    assert c.writes[-1] == ("preemptible", 0) and not p.ledger.open_resources()


def test_lingering_mark_after_retry_and_grow_does_not_block_next_shrink(make):
    p, c = make(max_gpus=8, scale_down_confirm_timeout_s=0)
    first = _lose_shrink_response(p, c, False)
    second = p.order(1)
    assert p.released_by_us(first) and c.workers["n0"]["marked_for_deletion"]
    c.add("next")
    c.live[0]["spec"]["nodeName"] = "next"
    c.live[0]["status"] = {"phase": "Running"}
    p.release(1, second)
    assert c.writes == [("preemptible", n) for n in (8, 0, 8, 0)]
    assert c.calls.count(("annotate", "n0", True)) == 1 and ("annotate", "next", True) in c.calls


def test_retry_lost_shrink_only_retires_remaining_workers_and_rejects_unknown_marks(make):
    p, c = make(nodes_per_member=2, scale_down_confirm_timeout_s=0)
    first = _lose_shrink_response(p, c, False)
    del c.inventory["n0"], c.workers["n0"]
    c.add("other")
    c.workers["other"]["marked_for_deletion"] = True
    with pytest.raises(tp.TogetherError, match="unexpected workers"):
        p.release(0, first)
    assert not p.account_free(0) and c.writes == [("preemptible", 16)]
    c.workers["other"]["marked_for_deletion"] = False
    p.release(0, first)
    assert p.account_free(0) and c.writes[-1] == ("preemptible", 8)


@pytest.mark.parametrize("lose_second", [False, True])
def test_shrink_finishes_pending_resize_before_marking_the_next_worker(make, lose_second):
    p, c = make(scale_down_confirm_timeout_s=0)
    first = p.order(0)
    second = p.order(1)
    c.schedule()
    resize = c.resize

    def fail(pool, target):
        raise tp.TogetherError("response lost")

    c.resize = fail
    with pytest.raises(tp.TogetherError, match="response lost"):
        p.release(0, first)
    def retry(pool, target):
        if target == 0 and lose_second:
            raise tp.TogetherError("second response lost")
        resize(pool, target)

    c.resize = retry
    c.calls.clear()
    if lose_second:
        with pytest.raises(tp.TogetherError, match="second response lost"):
            p.release(1, second)
        c.resize = resize
    p.release(1, second)
    assert c.calls.index("put") < c.calls.index(("cordon", "n1", True))
    assert c.writes[-2:] == [("preemptible", 8), ("preemptible", 0)]
    assert not p.run_tickets() and not p.ledger.open_resources()


def test_grow_finds_pending_shrink_in_another_pool_journal(make, tmp_path):
    sampler, c = make(scale_down_confirm_timeout_s=0)
    first = _lose_shrink_response(sampler, c, False)
    trainer = tp.TogetherProvider("run", image="image", cluster_id="test", pool="trainer",
                                  client=c, kubectl=c, ledger=sampler.ledger, record=tmp_path / "trainer.json",
                                  max_gpus=8, scale_down_confirm_timeout_s=0)
    second = trainer.order(1)
    assert c.writes == [("preemptible", 8), ("preemptible", 0), ("preemptible", 8)]
    c.schedule()
    c.workers["n0"].update(node_id="replacement", host_name="n0")
    sampler.release(0, first)
    assert sampler.account_free(0) and trainer.status(1, second).state == "active"
    assert len(c.writes) == 3


def test_shrink_retry_after_mark_confirmation_timeout(make):
    p, c = make(scale_down_confirm_timeout_s=0)
    t = p.order(0)
    c.schedule()
    c.confirm = False
    with pytest.raises(tp.TogetherError, match="confirm"):
        p.release(0, t)
    assert not p.released_by_us(t) and not c.live
    c.confirm = True
    p.release(0, t)
    assert c.writes[-1] == ("preemptible", 0)


@pytest.mark.parametrize("evicted", [False, True])
def test_partial_pod_set_still_releases_the_whole_allocation(make, evicted):
    p, c = make(nodes_per_member=2)
    ticket = p.order(0)
    c.schedule()
    if evicted:
        assert p.status(0, ticket).state == "active"
        c.live.clear()
    else:
        del c.live[1]["spec"]["nodeName"]
        c.live[1]["status"] = {"phase": "Pending"}
    assert p.sweep() == [ticket]
    assert c.writes == [("preemptible", 16), ("preemptible", 0)]
    assert not p.ledger.open_resources()


@pytest.mark.parametrize("reason", ["notice", "marked", "gone"])
def test_partial_member_returns_idle_growth_after_its_scheduled_rank_leaves(make, reason):
    p, c = make(nodes_per_member=2, scale_down_confirm_timeout_s=0)
    ticket = p.order(0)
    c.add("n0")
    c.add("idle")
    c.live[0]["spec"]["nodeName"] = "n0"
    if reason == "notice":
        c.inventory["n0"]["status"]["conditions"].append({"type": "TogetherPreemptionNotified", "status": "True"})
    elif reason == "marked":
        c.workers["n0"]["marked_for_deletion"] = True
    else:
        del c.workers["n0"], c.inventory["n0"]
    p.release(0, ticket)
    assert p.account_free(0) and c.writes[-1] == ("preemptible", 8)
    assert ("cordon", "idle", True) in c.calls and ("cordon", "n0", True) not in c.calls


def test_drain_does_not_acknowledge_an_unknown_desired_count(make):
    p, c = make()
    t = p.order(0)
    c.schedule()
    ops = registry.ProviderPoolOps(p)
    member = SimpleNamespace(ticket=t, account=0)
    get = c.get_cluster
    c.get_cluster = lambda: {}
    with pytest.raises(tp.TogetherError, match="cannot confirm"):
        ops.drain(member)
    assert not ops.released_by_us(t) and not c.live and p.ledger.open_resources()
    c.get_cluster = get
    ops.drain(member)
    assert ops.released_by_us(t) and c.writes[-1] == ("preemptible", 0)


def test_no_partial_order_under_gpu_ceiling(make):
    p, c = make(nodes_per_member=2, max_gpus=8)
    with pytest.raises(tp.TogetherError, match="full member"):
        p.order(0)
    assert not c.live and not c.writes and not p.ledger.open_resources()


@pytest.mark.parametrize("accepted", [True, False])
def test_lost_response_to_growth_is_reconciled(make, accepted):
    p, c = make()
    resize = c.resize

    def resize_then_fail(pool, target):
        if target:
            row, = p._rows().values()
            assert row["growth"][:2] == [0, 8]
            if accepted:
                resize(pool, target)
                c.add("new")
            raise tp.TogetherError("lost growth response")
        resize(pool, target)

    c.resize = resize_then_fail
    with pytest.raises(tp.TogetherError, match="lost growth response"):
        p.order(0)
    assert c.writes == ([("preemptible", 8), ("preemptible", 0)] if accepted else [])
    assert not p.ledger.open_resources() and not c.live


def test_no_growth_when_desired_capacity_is_unknown(make):
    p, c = make()
    c.get_cluster = lambda: {}
    with pytest.raises(tp.TogetherError, match="cannot confirm"):
        p.order(0)
    assert not c.writes and not c.live


def test_shrink_will_not_retire_a_replacement_with_a_reused_hostname(make):
    p, c = make(scale_down_confirm_timeout_s=0)
    t = p.order(0)
    c.schedule()
    c.confirm = False
    with pytest.raises(tp.TogetherError, match="confirm"):
        p.release(0, t)
    c.confirm = True
    c.workers["n0"].update(node_id="replacement", host_name="n0")
    with pytest.raises(tp.TogetherError, match="identity changed"):
        p.release(0, t)
    assert not p.released_by_us(t) and c.writes == [("preemptible", 8)]


def test_together_pool_publishes_the_member_table(tmp_path, monkeypatch):
    from yeto.launch.pool.controller import _member_table
    from yeto.rl.engine.member_table import read_tables

    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path))
    cfg = {"shard_base": "gpu", "slots": [0], "target": 1,
           "provider": {"kind": "together", "image": "img", "cluster_id": "id", "store": f"weka://{tmp_path}"}}
    ops = tp.pool_ops(cfg)
    assert ops.data_path() is ops.fencer
    assert _member_table(ops, "gpu", "gpu").publish(["gpu-0", "gpu-1"])
    table, = read_tables(ops.data_path().records.objects)
    assert table["shards"] == ["gpu-0", "gpu-1"]


@pytest.mark.parametrize("delivery", ["archive", "pvc", "remote_pvc", "configured"])
def test_trainer_delivers_snapshot_before_setup_and_scopes_permissions(make, tmp_path, delivery, caplog):
    workdir = tmp_path / "trainer work"
    (workdir / "yeto").mkdir(parents=True)
    module = workdir / "yeto" / "__init__.py"
    module.write_text("origin = 'trainer'")
    for name in (".git", ".venv", "__pycache__", ".pytest_cache"):
        (workdir / name).mkdir()
        (workdir / name / "ignored").write_text("unwanted")
    mount = tmp_path / "mount"
    if delivery != "remote_pvc":
        mount.mkdir()
    options = {"weka_pvc_name": "shared", "weka_mount_path": str(mount)} if delivery != "archive" else {}
    if delivery == "configured":
        options["yeto_code_dir"] = str(workdir)
    p, _ = make(role="trainer", **options)
    secret = tmp_path / "private"
    secret.write_text("token")
    task = SimpleNamespace(workdir=workdir, file_mounts={"~/key": secret},
                           setup="""python3 -c "import yeto; assert yeto.origin == 'trainer'" """,
                           run='test "$PWD" = "$YETO_WORKDIR_PATH" && echo ok > "$HOME/result"')
    islands = trainer_island.TogetherTrainerIslands(task, p, name="train", jobs_path=tmp_path / "jobs")
    with caplog.at_level("INFO"):
        script = islands._script()
    if delivery == "remote_pvc":
        assert not mount.exists() and "inline" in caplog.text and str(mount) in caplog.text
    assert script.index('python3 -c "import yeto"') < script.index(task.setup)
    if delivery != "configured":
        module.write_text("origin = 'changed'")
    if delivery == "pvc":
        snapshot, = (mount / "_yeto_code").iterdir()
        assert len(snapshot.name) == 64 and str(snapshot) in script
        assert str(snapshot) not in islands._script()
        assert (snapshot / "yeto" / "__init__.py").read_text() == "origin = 'trainer'"
    elif delivery in ("archive", "remote_pvc"):
        assert "tar -xzf" in script
    else:
        assert not (mount / "_yeto_code").exists()
    home = tmp_path / "pod"
    home.mkdir()
    subprocess.run(["bash"], input=script, text=True, cwd=home, env={"HOME": str(home)}, check=True)
    assert (home / "result").stat().st_mode & 0o777 == 0o644
    assert (home / "key").stat().st_mode & 0o777 == 0o600
    if delivery != "configured":
        assert not list((home / "sky_workdir").rglob("ignored"))
    stale = home / "sky_workdir" / "stale.py"
    stale.write_text("raise RuntimeError('stale module')")
    subprocess.run(["bash"], input=script, text=True, cwd=home, env={"HOME": str(home)}, check=True)
    assert not stale.exists()


def test_weka_workdir_readable_under_private_head_umask(make, tmp_path):
    from yeto.launch.code_pack import together_workdir

    source = tmp_path / "source"
    package = source / "yeto" / "launch"
    package.mkdir(parents=True)
    (package / "module.py").write_text("value = 1")
    command = package / "run"
    command.write_text("#!/bin/sh\n")
    command.chmod(0o700)
    (package / "link").symlink_to("module.py")
    mount = tmp_path / "shared"
    mount.mkdir()
    p, _ = make(weka_host_path=str(mount))
    previous = os.umask(0o077)
    try:
        together_workdir(p, source)
    finally:
        os.umask(previous)
    root = mount / "_yeto_code"
    snapshot, = root.iterdir()
    nested = snapshot / "yeto" / "launch"
    for directory in (root, snapshot, nested.parent, nested):
        assert directory.stat().st_mode & 0o777 == 0o755
    assert (nested / "module.py").stat().st_mode & 0o777 == 0o644
    assert (nested / "run").stat().st_mode & 0o777 == 0o755
    assert (nested / "link").is_symlink()


@pytest.mark.parametrize("explicit", [True, False])
def test_weka_workdir_write_failure_requires_an_explicit_host_path(make, tmp_path, explicit):
    from yeto.launch.code_pack import together_workdir

    mount = tmp_path / "weka"
    mount.mkdir()
    (mount / "_yeto_code").write_text("cannot create the staging directory")
    if explicit:
        p, _ = make(weka_host_path=str(mount))
        with pytest.raises(FileExistsError):
            together_workdir(p)
    else:
        p, _ = make(weka_pvc_name="shared", weka_mount_path=str(mount))
        assert "tar -xzf" in together_workdir(p)


@pytest.mark.parametrize("count", [1, 2])
def test_sampler_bootstrap_executes_with_rank_ordered_peers(make, tmp_path, count):
    source = tmp_path / "rollout"
    (source / "yeto").mkdir(parents=True)
    (source / "yeto" / "__init__.py").write_text("origin = 'rollout'")
    command = ["python3", "-c", """import json, os, yeto
print(json.dumps([yeto.origin, os.getcwd(), os.environ['YETO_WORKDIR_PATH'],
                  os.environ['YETO_MEMBER_NODE_RANK'], os.environ['YETO_MEMBER_NUM_NODES'],
                  os.environ['YETO_MEMBER_NODE_IPS'], os.environ['SKYPILOT_NODE_IPS']]))"""]
    opts = {"weka_host_path": str(tmp_path)} if count > 1 else {}
    p, c = make(command=command, nodes_per_member=count, **opts)
    t = p.order(0)
    c.schedule()
    m = SimpleNamespace(shard="s", ticket=t, account=0)
    route = tp.TogetherPodRoute(p, {"workdir": str(source)})
    route.start(m, list(reversed(c.live)), ["s"])
    ips = "\n".join(pod["status"]["podIP"] for pod in c.live)
    for rank, (name, _, script) in enumerate(c.scripts):
        pod = c.live[rank]
        assert name == pod["metadata"]["name"]
        assert script.index('python3 -c "import yeto"') < script.index("exec python3")
        env = {e["name"]: e["value"] for e in pod["spec"]["containers"][0]["env"]}
        home = tmp_path / f"pod-{rank}"
        home.mkdir()
        result = subprocess.run(["bash"], input=script, text=True, cwd=home, env=dict(env, HOME=str(home)),
                                capture_output=True, check=True)
        path = str(home / "sky_workdir")
        assert json.loads(result.stdout.splitlines()[-1]) == ["rollout", path, path, str(rank), str(count), ips, ips]


def test_together_binding_rejects_wrong_gpu_count_and_sets_release_mode(make, tmp_path, monkeypatch):
    cfg = {"image": "i", "cluster_id": "c", "gpus_per_node": 4}
    args = SimpleNamespace(rl_trainer_island=0, gpu="together:2x8xB200", rl_together_config=cfg,
                           rl_checkpoint_store=f"weka://{tmp_path}/store", rollout_batch_size=2,
                           rl_round_cuts="off", tuning="full")
    island = trainer_island.TrainerIsland("trainer", "together", spec=SimpleNamespace(num_nodes=2, gpus_per_node=8))
    with pytest.raises(SystemExit, match="gpus_per_node"):
        trainer_loop._check_trainer_island(args)
    with pytest.raises(ValueError, match="gpus_per_node"):
        trainer_island.together_binding(args, island, journal_dir=tmp_path)
    monkeypatch.setattr(trainer_island, "object_store_binding", lambda args, files, islands, **kw: islands)
    cfg["gpus_per_node"] = 8
    bound = trainer_island.together_binding(args, island, journal_dir=tmp_path)
    assert bound.init_release and bound.provider.gpus_per_node == 8
