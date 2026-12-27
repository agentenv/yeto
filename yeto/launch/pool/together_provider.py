"""Together managed Kubernetes. One ticket owns one pod per GPU node.

The head alone talks to the compute API. Kubernetes schedules the pods. To
shrink, both control planes must agree on exactly which workers may go.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shlex
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib import request
from urllib.parse import quote

from yeto.cloud.eviction import ALIASES, eviction_choice

from ..nc.client import state_file_lock, write_json_atomic
from ..nc.tunnel import state_dir
from .provider import ProviderPoolOps, provider_caps
from .status import LeaseStatus, Probe

API_BASE = "https://api.together.ai/v1/compute"
DELETE_ANNOTATION = "node.together.ai/delete-node-on-scale-down"
DATA_PLANE = "clusters.together.ai/data-plane"
GPU = "nvidia.com/gpu"
FIELDS = {"preemptible": "num_preemptible_gpus", "on_demand": "num_gpus"}
LEDGER_KIND = "together_pod"
MARKER = "/tmp/yeto-reclaim.json"


class TogetherError(RuntimeError):
    pass


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # never forward the Authorization header to a redirect


class TogetherClusterClient:
    def __init__(self, cluster_id: str, *, api_key_env: str = "TOGETHER_API_KEY", api_base: str = API_BASE,
                 runner=None, timeout_s: float = 30):
        self.url = f"{api_base.rstrip('/')}/clusters/{quote(cluster_id, safe='')}"
        self.api_key_env, self.timeout_s = api_key_env, timeout_s
        self.runner = runner or request.build_opener(_NoRedirect()).open

    def _request(self, method: str, body: dict | None = None) -> dict:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise TogetherError(f"Together API credential missing ({self.api_key_env})")
        try:
            req = request.Request(self.url, method=method, data=None if body is None else json.dumps(body).encode(),
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                           "Accept": "application/json", "User-Agent": "yeto/0.1"})
            with self.runner(req, timeout=self.timeout_s) as response:
                doc = json.loads(response.read() or b"{}")
            if isinstance(doc, dict):
                return doc
        except Exception:
            pass  # neither a request exception nor a response body is safe to log
        raise TogetherError(f"Together cluster {method} failed")

    def get_cluster(self) -> dict:
        return self._request("GET")

    def resize(self, gpu_pool: str, target_gpus: int) -> dict:
        # The absent field is what preserves the other pool.
        return self._request("PUT", {FIELDS[gpu_pool]: target_gpus})


class KubectlClient:
    def __init__(self, *, kubeconfig=None, context=None, namespace="default", runner=None,
                 api_key_env="TOGETHER_API_KEY"):
        self.argv = ["kubectl"]
        if kubeconfig:
            self.argv += ["--kubeconfig", os.path.expanduser(kubeconfig)]
        if context:
            self.argv += ["--context", context]
        self.namespace, self.runner, self.api_key_env = namespace, runner or subprocess.run, api_key_env

    def _run(self, *args, data=None, timeout=60, namespaced=False) -> str:
        argv = self.argv + (["--namespace", self.namespace] if namespaced else []) + list(args)
        env = dict(os.environ)
        env.pop(self.api_key_env, None)
        env.pop("TOGETHER_API_KEY", None)
        try:
            result = self.runner(argv, input=data, text=True, capture_output=True, timeout=timeout, env=env)
            if result.returncode == 0:
                return result.stdout
        except (OSError, subprocess.SubprocessError):
            pass
        raise TogetherError(f"kubectl {args[0]} failed")

    def pods(self, selector=None) -> list[dict]:
        scope = ["-l", selector] if selector else ["--all-namespaces"]
        raw = self._run("get", "pods", *scope, "-o", "json", namespaced=bool(selector))
        return json.loads(raw)["items"]

    def nodes(self) -> list[dict]:
        return json.loads(self._run("get", "nodes", "-o", "json"))["items"]

    def create(self, pod: dict) -> None:
        self._run("create", "-f", "-", data=json.dumps(pod), namespaced=True)

    def delete(self, selector: str, timeout_s: int) -> None:
        self._run("delete", "pods", "-l", selector, "--ignore-not-found", "--wait=true",
                  f"--timeout={timeout_s}s", timeout=timeout_s + 10, namespaced=True)

    def annotate(self, name: str, enabled: bool) -> None:
        self._run("annotate", "node", name, DELETE_ANNOTATION + ("=true" if enabled else "-"), "--overwrite")

    def cordon(self, name: str, enabled: bool) -> None:
        self._run("cordon" if enabled else "uncordon", name)

    def exec(self, pod: str, script: str, *, data=None) -> str:
        return self._run("exec", "-i", pod, "--", "bash", "-c", script, data=data, namespaced=True)

    def logs(self, pod: str) -> str:
        return self._run("logs", pod, namespaced=True)


def _name(obj):
    return obj["metadata"]["name"]


def _phase(pod):
    return pod.get("status", {}).get("phase", "Pending")


def _node(pod):
    return pod.get("spec", {}).get("nodeName")


def _busy(pods):
    """Include terminating workloads until their phase is terminal, in every namespace."""
    return {_node(p) for p in pods if _node(p) and _phase(p) not in ("Failed", "Succeeded")
            and not any(ref.get("kind") == "DaemonSet" and ref.get("controller", True)
                        for ref in p["metadata"].get("ownerReferences", []))}


def _healthy(node):
    conditions = {c["type"]: str(c["status"]) for c in node.get("status", {}).get("conditions", [])}
    return (conditions.get("Ready") == "True" and conditions.get("TogetherPreemptionNotified") != "True"
            and not node["metadata"].get("deletionTimestamp"))


def _leaving(node):
    return node.get("spec", {}).get("unschedulable") or not _healthy(node)


def _notice_time(node):
    for condition in node.get("status", {}).get("conditions", []):
        if condition["type"] == "TogetherPreemptionNotified" and str(condition["status"]) == "True":
            try:
                stamp = datetime.fromisoformat(condition.get("lastTransitionTime", ""))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                return stamp.timestamp()
            except (TypeError, ValueError, OverflowError, OSError):
                pass
    return None


def _workers(cluster):
    workers = cluster.get("gpu_worker_nodes")
    if workers is None:
        workers = cluster.get("workers") or ()
    return {name: w for w in workers if (name := w.get("node_id") or w.get("name"))
            and int(w.get("num_gpus") or 0) > 0 and str(w.get("status", "")).lower() not in ("deleted", "terminated")}


def _count(cluster, pool):
    # GET reports desired capacity. FIELDS contains the distinct PUT spellings.
    fields = ("desired_preemptible_gpus", "num_preemptible_gpus") if pool == "preemptible" else (
        "num_gpus", "desired_gpus")
    value = cluster.get(fields[0])
    if value is None:
        value = cluster.get(fields[1])
    return int(0 if value is None else value)


def _allocated_gpus(cluster, pool):
    if pool == "preemptible" and cluster.get("allocated_preemptible_gpus") is not None:
        return int(cluster["allocated_preemptible_gpus"])
    if pool == "on_demand" and cluster.get("allocated_preemptible_gpus") is not None:
        live = sum(int(worker["num_gpus"]) for worker in _workers(cluster).values())
        return max(0, live - int(cluster["allocated_preemptible_gpus"]))
    other = "on_demand" if pool == "preemptible" else "preemptible"
    single_pool = _count(cluster, other) == 0
    total = 0
    for name, worker in _workers(cluster).items():
        plane = worker.get("gpu_pool") or worker.get("pool")
        if plane is None:
            if name.startswith("gpu-preemptible-"):
                plane = "preemptible"
            else:
                # Older, single-pool responses have arbitrary node names.
                plane = pool if single_pool else "on_demand"
        if plane == pool:
            total += int(worker["num_gpus"])
    return total


def _require_stable(cluster, pool, current):
    if str(cluster.get("status", "Ready")).lower() != "ready":
        raise TogetherError("refusing scale-down: Together cluster is not Ready")
    desired = {kind: _count(cluster, kind) for kind in FIELDS}
    if desired[pool] != current:
        raise TogetherError("refusing scale-down: desired GPU count changed")
    live = sum(int(w["num_gpus"]) for w in _workers(cluster).values())
    if live != sum(desired.values()):
        raise TogetherError(f"refusing scale-down: {live} live worker GPUs, {sum(desired.values())} desired")
    # Even an on-demand resize must wait for a preemptible resize to settle.
    check = {pool}
    if cluster.get("allocated_preemptible_gpus") is not None:
        check.add("preemptible")
    for kind in check:
        allocated = _allocated_gpus(cluster, kind)
        if allocated != desired[kind]:
            raise TogetherError(f"refusing scale-down: {kind} GPUs allocated {allocated}, desired {desired[kind]}")


def _label(value):
    if re.fullmatch(r"[a-zA-Z0-9]([-_.a-zA-Z0-9]{0,61}[a-zA-Z0-9])?", value):
        return value
    return "yeto-" + hashlib.sha256(value.encode()).hexdigest()[:32]


def _argv(value):
    if isinstance(value, str):
        return [value]
    return list(value or ())


# A pod stays allocated across in-place sampler restarts. The head supplies the
# shard and the ordered peer IPs once every rank is scheduled. The child inherits
# stdout/stderr so the trainer's event tape is available through kubectl logs.
_SUPERVISOR = """
umask 077
workdir=$PWD
cd /tmp
trap 'kill -TERM -- "-$child" 2>/dev/null; wait; exit' TERM
while true; do
  if mv yeto-next yeto-running 2>/dev/null; then
    rm -f yeto-exit
    (cd "$workdir" && exec setsid bash /tmp/yeto-running) &
    child=$!
    echo "$child" > yeto-pid
    wait "$child"
    echo "$?" > yeto-exit
    rm -f yeto-pid yeto-running
  fi
  sleep 1
done
"""


class TogetherProvider:
    kind = "together"
    ledger_kind = LEDGER_KIND
    caps = provider_caps(kind)

    def __init__(self, run_id: str, *, cluster_id: str, image: str, slots=None, pool="rollout", role="rollout",
                 api_key_env="TOGETHER_API_KEY", api_base=API_BASE, kubeconfig=None, context=None, namespace="default",
                 gpu_pool=None, evictable=None, gpus_per_node=8, nodes_per_member=1, min_gpus=0, max_gpus=None,
                 base_reserved_gpus=0, scale_up_cluster=True, scale_down_cluster=True, weka_host_path=None,
                 weka_mount_path=None, command=None, args=None, env=None, node_selector=None, tolerations=None,
                 rdma_resource=None, termination_grace_period_s=270, start_timeout_s=1800,
                 scale_down_confirm_timeout_s=120, price_usd_h=None, client=None, kubectl=None, record=None,
                 clock=time.time, sleep=time.sleep, ledger=None):
        if not cluster_id or not image:
            raise ValueError("together provider requires cluster_id and image")
        if gpu_pool is None:
            gpu_pool = "on_demand" if evictable is False else "preemptible"
        if evictable is not None and not isinstance(evictable, bool):
            raise ValueError("Together evictable must be a boolean")
        if gpu_pool not in FIELDS or (evictable is not None and evictable != (gpu_pool == "preemptible")):
            raise ValueError("together gpu_pool must be preemptible or on_demand and agree with evictable")
        for value in (gpus_per_node, nodes_per_member, min_gpus, max_gpus, base_reserved_gpus,
                      termination_grace_period_s):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Together GPU counts and termination grace must be non-negative integers")
        if not gpus_per_node or not nodes_per_member or termination_grace_period_s > self.caps.notice_s:
            raise ValueError("Together needs positive node and GPU counts and termination grace <= 300s")
        if max_gpus is not None and max_gpus < max(min_gpus, base_reserved_gpus):
            raise ValueError("Together max_gpus is below the reserved minimum")
        if not all(isinstance(v, bool) for v in (scale_up_cluster, scale_down_cluster)):
            raise ValueError("Together scale switches must be booleans")
        if not 0 < start_timeout_s < math.inf or not 0 <= scale_down_confirm_timeout_s < math.inf:
            raise ValueError("invalid Together timeout")
        if price_usd_h is not None and not 0 <= float(price_usd_h) < math.inf:
            raise ValueError("invalid Together price_usd_h")
        if weka_mount_path and not weka_host_path or any(p and not Path(p).is_absolute()
                                                        for p in (weka_host_path, weka_mount_path)):
            raise ValueError("Together WekaFS requires an absolute host path and mount path")
        self.run_id, self.pool, self.role = run_id, pool, role
        self.slots = list(slots or [])
        self.cluster_id, self.image, self.namespace = cluster_id, image, namespace
        self.api_key_env = api_key_env
        self.gpu_pool, self.evictable = gpu_pool, gpu_pool == "preemptible"
        self.gpus_per_node, self.nodes_per_member = gpus_per_node, nodes_per_member
        self.min_gpus, self.max_gpus, self.base_reserved_gpus = min_gpus, max_gpus, base_reserved_gpus
        self.scale_up_cluster, self.scale_down_cluster = scale_up_cluster, scale_down_cluster
        self.weka_host_path, self.weka_mount_path = weka_host_path, weka_mount_path or weka_host_path
        self.command, self.args, self.env = _argv(command), _argv(args), dict(env or {})
        self.node_selector, self.tolerations = dict(node_selector or {}), list(tolerations or [])
        plane = "gpu-preemptible" if self.evictable else "gpu"
        if self.node_selector.setdefault(DATA_PLANE, plane) != plane:
            raise ValueError("Together node_selector data plane must match gpu_pool")
        self.rdma_resource = rdma_resource
        self.termination_grace_period_s = termination_grace_period_s
        self.start_timeout_s, self.scale_down_confirm_timeout_s = start_timeout_s, scale_down_confirm_timeout_s
        self.price_usd_h = None if price_usd_h is None else float(price_usd_h)
        self.client = client or TogetherClusterClient(cluster_id, api_key_env=api_key_env, api_base=api_base)
        self.kubectl = kubectl or KubectlClient(kubeconfig=kubeconfig, context=context, namespace=namespace,
                                                api_key_env=api_key_env)
        self.clock, self.sleep, self.ledger = clock, sleep, ledger
        self.labels = {"yeto.run": _label(run_id), "yeto.pool": _label(pool), "yeto.role": _label(role)}
        filename = f"together-{_label(cluster_id)}-{_label(run_id)}-{_label(pool)}.json"
        self.record = Path(record) if record else state_dir() / filename
        self.cluster_lock = self.record.parent / f"together-resize-{_label(cluster_id)}.json"
        self.cleanup = dict(cluster_id=cluster_id, pool=pool, role=role, api_key_env=api_key_env, api_base=api_base,
                            namespace=namespace, context=context, kubeconfig=kubeconfig, gpu_pool=gpu_pool,
                            gpus_per_node=gpus_per_node, nodes_per_member=nodes_per_member, min_gpus=min_gpus,
                            base_reserved_gpus=base_reserved_gpus, scale_down_cluster=scale_down_cluster,
                            termination_grace_period_s=termination_grace_period_s,
                            scale_down_confirm_timeout_s=scale_down_confirm_timeout_s)

    def _rows(self):
        try:
            return json.loads(self.record.read_text())
        except FileNotFoundError:
            return {}

    def _update(self, ticket, **fields):
        with state_file_lock(self.record):
            rows = self._rows()
            rows.setdefault(ticket, {}).update(fields)
            write_json_atomic(self.record, rows)

    def _ledger(self, op, ticket, slot, *, intent_only=False):
        from yeto.cost.ledger import record_safely

        attrs = dict(run_id=self.run_id, slot=slot, together=self.cleanup, usd_per_hour=self.hourly_cost(),
                     gpus=self.nodes_per_member * self.gpus_per_node, role=self.role)
        if op == "intent":
            record_safely(op, LEDGER_KIND, ticket, ledger=self.ledger, **attrs)
        else:
            record_safely(op, LEDGER_KIND, None if intent_only else ticket, ticket, ledger=self.ledger, **attrs)

    def _selector(self, ticket=None):
        labels = dict(self.labels)
        if ticket is not None:
            if not re.fullmatch(r"yeto-[a-f0-9]{32}", ticket):
                raise PermissionError("invalid Together ticket")
            labels["yeto.ticket"] = ticket
        return ",".join(f"{key}={value}" for key, value in labels.items())

    def pods(self, ticket, slot=None):
        pods = self.kubectl.pods(self._selector(ticket))
        for pod in pods:
            labels = pod["metadata"]["labels"]
            if (not self.labels.items() <= labels.items() or labels.get("yeto.ticket") != ticket
                    or slot is not None and labels.get("yeto.slot") != str(slot)
                    or labels.get("yeto.evictable") != str(self.evictable).lower()
                    or _name(pod) not in {f"{ticket}-{i}" for i in range(self.nodes_per_member)}):
                raise PermissionError("refusing foreign Together pod")
        return sorted(pods, key=lambda p: int(_name(p).rsplit("-", 1)[1]))

    def _pod(self, ticket, slot, rank, env):
        labels = {**self.labels, "yeto.ticket": ticket, "yeto.slot": str(slot),
                  "yeto.evictable": str(self.evictable).lower()}
        limits = {GPU: self.gpus_per_node}
        if self.rdma_resource:
            limits[self.rdma_resource] = 1
        values = {**self.env, **env, "SKYPILOT_NODE_RANK": rank, "SKYPILOT_NUM_NODES": self.nodes_per_member,
                  "SKYPILOT_NUM_GPUS_PER_NODE": self.gpus_per_node, "YETO_SPOT_RECLAIM_MARKER": MARKER}
        values.pop(self.api_key_env, None)
        values.pop("TOGETHER_API_KEY", None)
        container = {"name": "yeto", "image": self.image, "command": ["bash", "-c", _SUPERVISOR],
                     "env": [{"name": k, "value": str(v)} for k, v in values.items()],
                     "resources": {"limits": limits}}
        tolerations = list(self.tolerations)
        if self.evictable:
            tolerations.append({"key": "node.together.ai/preemptible", "operator": "Exists", "effect": "NoSchedule"})
        spec = {"containers": [container], "restartPolicy": "Never", "nodeSelector": self.node_selector,
                "tolerations": tolerations, "terminationGracePeriodSeconds": self.termination_grace_period_s}
        if self.nodes_per_member > 1:
            distinct = {"labelSelector": {"matchLabels": {"yeto.ticket": ticket}},
                        "topologyKey": "kubernetes.io/hostname"}
            spec["affinity"] = {"podAntiAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": [distinct]}}
        if self.weka_host_path:
            spec["volumes"] = [{"name": "weka", "hostPath": {"path": self.weka_host_path, "type": "Directory"}}]
            container["volumeMounts"] = [{"name": "weka", "mountPath": self.weka_mount_path}]
        pod = {"kind": "Pod", "apiVersion": "v1", "metadata": {"name": f"{ticket}-{rank}", "labels": labels,
                                                               "namespace": self.namespace}, "spec": spec}
        self._check_credentials(json.dumps(pod, ensure_ascii=False))
        return pod

    def _check_credentials(self, text):
        for env in {self.api_key_env, "TOGETHER_API_KEY"}:
            key = os.environ.get(env)
            if key and (key in text or json.dumps(key, ensure_ascii=False)[1:-1] in text):
                raise ValueError("Together API credentials must stay on the head")

    def _grow(self):
        cluster = self.client.get_cluster()
        current = _count(cluster, self.gpu_pool)
        pods = self.kubectl.pods()
        busy = _busy(pods)
        workers = _workers(cluster)
        free = 0
        for node in self.kubectl.nodes():
            name = _name(node)
            labels = node["metadata"].get("labels", {})
            count = int(node["status"].get("allocatable", {}).get(GPU, 0))
            if (name in busy or name not in workers or workers[name].get("marked_for_deletion")
                    or count < self.gpus_per_node or _leaving(node)
                    or any(labels.get(k) != v for k, v in self.node_selector.items())):
                continue
            free += 1
        # An earlier ticket waiting for the scheduler gets first use of idle nodes.
        pending = sum(1 for p in pods if not _node(p) and _phase(p) == "Pending"
                      and p["metadata"].get("labels", {}).get("yeto.evictable") == str(self.evictable).lower())
        shortage = max(0, self.nodes_per_member - max(0, free - pending))
        if shortage <= 0:
            return None
        target = max(self.min_gpus, self.base_reserved_gpus + self.gpus_per_node * self.nodes_per_member,
                     current + shortage * self.gpus_per_node)
        if self.max_gpus is not None:
            target = min(target, self.max_gpus)
        if target > current:
            self.client.resize(self.gpu_pool, target)
            return current, target, set(workers)
        return None

    def _undo_growth(self, growth):
        """Only retire idle workers added by this resize. Never reduce the old allocation."""
        previous, target, existing = growth
        floor = max(previous, self.min_gpus, self.base_reserved_gpus)
        removable = (target - floor) // self.gpus_per_node
        if removable <= 0:
            return
        deadline = self.clock() + self.scale_down_confirm_timeout_s
        while True:
            cluster = self.client.get_cluster()
            if _count(cluster, self.gpu_pool) != target:
                return  # another resize owns the new desired size
            try:
                _require_stable(cluster, self.gpu_pool, target)
            except TogetherError:
                if self.clock() >= deadline:
                    raise
            else:
                # Kubernetes registration can lag Together's Ready response.
                added = _workers(cluster).keys() - existing
                names = {_name(n) for n in self.kubectl.nodes() if _name(n) in added and not _leaving(n)
                         and n["metadata"].get("labels", {}).get(DATA_PLANE) == self.node_selector[DATA_PLANE]}
                if len(names) >= removable or self.clock() >= deadline:
                    idle = names - _busy(self.kubectl.pods())
                    if idle:
                        self._shrink(idle, minimum=previous, expected=target)
                    return
            self.sleep(min(2, max(0, deadline - self.clock())))

    def order(self, slot, *, env=None, on_ticket=None) -> str:
        ticket = "yeto-" + uuid.uuid4().hex
        pods = [self._pod(ticket, slot, i, env or {}) for i in range(self.nodes_per_member)]
        self._update(ticket, slot=slot, ordered_at=self.clock(), open=True)
        if on_ticket:
            on_ticket(ticket)
        self._ledger("intent", ticket, slot)
        with state_file_lock(self.cluster_lock):
            growth = None
            try:
                if self.scale_up_cluster:
                    growth = self._grow()
                for pod in pods:
                    self.kubectl.create(pod)
            except Exception:
                # A failed create can still have reached the API server. Delete
                # those pods before looking for new, idle workers to retire.
                try:
                    self._release_locked(slot, ticket, intent_only=True, growth=growth)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to clean up Together order %s", ticket)
                raise
        self._ledger("created", ticket, slot)
        return ticket

    def status(self, slot, ticket) -> LeaseStatus:
        row = self._rows().get(ticket, {})
        if row.get("released"):
            return LeaseStatus("ended", end_reason="released")
        pods = self.pods(ticket, slot)
        if len(pods) != self.nodes_per_member or any(_phase(p) in ("Failed", "Succeeded") for p in pods):
            return LeaseStatus("ended", end_reason="preempted")
        names = {_node(p) for p in pods if _node(p)}
        leaving = any(p["metadata"].get("deletionTimestamp") for p in pods)
        nodes = {}
        if names:
            nodes = {_name(n): n for n in self.kubectl.nodes()}
            leaving |= any(n not in nodes or _leaving(nodes[n]) for n in names)
            if not leaving:
                workers = _workers(self.client.get_cluster())
                leaving = any(n not in workers or workers[n].get("marked_for_deletion") for n in names)
        now = self.clock()
        deadline = row.get("preempt_at")
        if leaving:
            notices = (_notice_time(nodes[n]) for n in names if n in nodes)
            start = min((stamp for stamp in notices if stamp is not None), default=now)
            if deadline is None or start + self.caps.notice_s < deadline:
                deadline = start + self.caps.notice_s
                self._update(ticket, preempt_at=deadline, slot=slot)
        if any(_phase(p) != "Running" for p in pods):
            if now - row.get("ordered_at", now) >= self.start_timeout_s:
                return LeaseStatus("ended", end_reason="start_timeout")
            return LeaseStatus("waiting", preempt_at=deadline)
        return LeaseStatus("active", preempt_at=deadline, gpus=self.gpus_per_node * self.nodes_per_member)

    def _idle(self, names):
        busy = names & _busy(self.kubectl.pods())
        if busy:
            raise TogetherError(f"refusing scale-down, active workloads remain on {sorted(busy)}")

    def _confirm(self, names):
        deadline = self.clock() + self.scale_down_confirm_timeout_s
        while True:
            cluster = self.client.get_cluster()
            marked = {name for name, w in _workers(cluster).items() if w.get("marked_for_deletion") is True}
            if marked - names:
                raise TogetherError(f"unexpected workers marked for deletion: {sorted(marked - names)}")
            if marked == names:
                return cluster
            left = deadline - self.clock()
            if left <= 0:
                raise TogetherError("Together did not confirm every target marked for deletion")
            self.sleep(min(2, left))

    def _rollback(self, cordoned, annotated):
        failed = []
        for name in reversed(cordoned):
            try:
                # Ignore our own cordon, but leave a preempting worker alone.
                nodes = {_name(n): n for n in self.kubectl.nodes()}
                if name not in nodes or not _healthy(nodes[name]):
                    continue
                if name in annotated:
                    self.kubectl.annotate(name, False)
                # The annotation may still be propagating. Only a fresh positive
                # read from both planes makes the worker safe to schedule again.
                worker = _workers(self.client.get_cluster()).get(name)
                node = next((n for n in self.kubectl.nodes() if _name(n) == name), None)
                if (node and _healthy(node) and worker and worker.get("marked_for_deletion") is False
                        and DELETE_ANNOTATION not in node["metadata"].get("annotations", {})):
                    self.kubectl.cordon(name, False)
            except Exception:
                failed.append(name)
        if failed:
            raise TogetherError(f"Together scale-down aborted, rollback failed for {failed}")

    def _shrink(self, names, *, minimum=0, expected=None):
        cluster = self.client.get_cluster()
        current = _count(cluster, self.gpu_pool)
        floor = max(minimum, self.min_gpus, self.base_reserved_gpus)
        removable = min(len(names), max(0, (current - floor) // self.gpus_per_node))
        if removable <= 0:
            return
        _require_stable(cluster, self.gpu_pool, current if expected is None else expected)
        workers = _workers(cluster)
        nodes = {_name(n): n for n in self.kubectl.nodes()}
        eligible = [name for name in sorted(names) if name in nodes and not _leaving(nodes[name])
                    and name in workers and not workers[name].get("marked_for_deletion")]
        targets = eligible[:removable]
        if not targets:
            return
        for name in targets:
            node = nodes[name]
            if (int(workers[name]["num_gpus"]) != self.gpus_per_node
                    or node["metadata"].get("labels", {}).get(DATA_PLANE) != self.node_selector[DATA_PLANE]
                    or DELETE_ANNOTATION in node["metadata"].get("annotations", {})):
                raise TogetherError(f"cannot confirm target pool or ownership of {name}")
        target_set = set(targets)
        self._idle(target_set)
        cordoned, annotated = [], set()
        try:
            for name in targets:
                self.kubectl.cordon(name, True)
                cordoned.append(name)
                self._idle({name})
                self.kubectl.annotate(name, True)
                annotated.add(name)
            confirmed = self._confirm(target_set)
            self._idle(target_set)
            _require_stable(confirmed, self.gpu_pool, current)
        except Exception:
            self._rollback(cordoned, annotated)
            raise
        # A failed PUT can have been accepted. Never uncordon after sending it.
        self.client.resize(self.gpu_pool, current - len(targets) * self.gpus_per_node)

    def release(self, slot, ticket, *, intent_only=False):
        with state_file_lock(self.cluster_lock):
            return self._release_locked(slot, ticket, intent_only=intent_only)

    def _release_locked(self, slot, ticket, *, intent_only, growth=None):
        if self.released_by_us(ticket):
            return {"ticket": ticket, "state": "ended"}
        pods = self.pods(ticket, slot)
        names = {_node(p) for p in pods if _node(p)}
        if pods:
            self.kubectl.delete(self._selector(ticket), self.termination_grace_period_s + 60)
            if self.pods(ticket, slot):
                raise TogetherError("Together pod termination unconfirmed")
        if self.scale_down_cluster:
            if growth:
                self._undo_growth(growth)
            elif names:
                self._shrink(names)
        self._update(ticket, slot=slot, open=False, released=True)
        self._ledger("released", ticket, slot, intent_only=intent_only)
        return {"ticket": ticket, "state": "ended"}

    def released_by_us(self, ticket):
        return bool(self._rows().get(ticket, {}).get("released"))

    def node(self, slot, ticket):
        return self.pods(ticket, slot)

    def balance(self):
        return None

    def account_free(self, slot):
        return not any(s == slot for s, _ in self.run_tickets())

    def run_tickets(self):
        pairs = set()
        for pod in self.kubectl.pods(self._selector()):
            labels = pod["metadata"]["labels"]
            if self.labels.items() <= labels.items():
                pairs.add((int(labels["yeto.slot"]), labels["yeto.ticket"]))
        return sorted(pairs)

    def sweep(self):
        return [self.release(slot, ticket)["ticket"] for slot, ticket in self.run_tickets()]

    def hourly_cost(self, ticket=None):
        return self.price_usd_h


_START = """
set -e
umask 077
cd /tmp
if test ! -e yeto-running && test ! -e yeto-next; then
  cat > yeto-launch
  rm -f yeto-exit
  mv yeto-launch yeto-next
fi
"""
_STOP = """
cd /tmp
rm -f yeto-next
for i in {1..30}; do
  test -e yeto-running || exit 0
  if test -s yeto-pid; then kill -TERM -- "-$(cat yeto-pid)" || true; fi
  sleep 1
done
exit 1
"""
_STATE = """cd /tmp
if test -f yeto-exit; then echo exited "$(cat yeto-exit)"
elif test -f yeto-running || test -f yeto-next; then echo running -
else echo absent -; fi"""


def start_pods(provider, pods, script):
    """Deliver one script after scheduling so all ranks have the same rendezvous."""
    if len(pods) != provider.nodes_per_member or any(_phase(p) != "Running" for p in pods):
        raise TogetherError("Together pods are not all running")
    ips = "\n".join(p["status"]["podIP"] for p in pods)
    script = f"export SKYPILOT_NODE_IPS={shlex.quote(ips)}\n" + script
    provider._check_credentials(script)
    for pod in pods:
        provider.kubectl.exec(_name(pod), _START, data=script)


class TogetherPodRoute:
    def __init__(self, provider: TogetherProvider, cfg=None):
        self.provider, self.cfg = provider, cfg or {}

    def start(self, member, node, shards):
        command = self.provider.command or ["python", "-m", "yeto.rl.engine.engine_sampler_entry",
                                            "--spec", "/tmp/yeto-spec.json"]
        script = f"set -e\nexport YETO_SHARD={shlex.quote(member.shard)}\n"
        if self.cfg.get("spec"):
            from ..nc.cli import render_spec

            spec = render_spec(self.cfg, member, shards)
            self.provider._update(member.ticket, event_tape=spec.get("event_tape"))
            script += f"printf '%s' {shlex.quote(json.dumps(spec))} > /tmp/yeto-spec.json\n"
        start_pods(self.provider, node, script + "exec " + shlex.join([*command, *self.provider.args]))

    def restart(self, member, node, shards):
        self.stop(member)
        self.start(member, node, shards)

    def probe(self, member):
        from ..nc.elastic import probe_script

        pods = self.provider.node(member.account, member.ticket)
        if len(pods) != self.provider.nodes_per_member or any(_phase(p) != "Running" for p in pods):
            return Probe("unreachable")
        for pod in reversed(pods):
            if pod is pods[0] and self.cfg.get("spec"):
                break  # the event-tape probe below also checks the leader process
            state = self.provider.kubectl.exec(_name(pod), _STATE).strip().split()
            if len(state) != 2:
                return Probe("unreachable")
            if state[0] != "running" or pod is pods[0]:
                return Probe("ok", state[0], exit_code=None if state[1] == "-" else int(state[1]),
                             joined=state[0] == "running")
        # Use the path delivered to this ticket, even after a head restart
        # or a change to the base spec.
        row = self.provider._rows().get(member.ticket, {})
        if "event_tape" not in row:
            from ..nc.cli import render_spec

            row = render_spec(self.cfg, member, [member.shard])
        tape = str(row.get("event_tape") or f"/work/sampler/events-{member.shard}.jsonl")
        script = probe_script("", shlex.quote(tape.removesuffix(".jsonl")) + "*.jsonl",
                              state_script=_STATE, logs_script="true")
        return Probe.parse(self.provider.kubectl.exec(_name(pods[0]), script), 0)

    def stop(self, member):
        for pod in self.provider.node(member.account, member.ticket):
            if _phase(pod) == "Running":
                self.provider.kubectl.exec(_name(pod), _STOP)


def provider_options(section: dict) -> dict:
    """Normalize the pool and trainer spellings before checking the selected GPU pool."""
    options = dict(section)
    options.pop("kind", None)
    options.pop("factory", None)
    choice = eviction_choice(options, "together provider")
    for alias in ALIASES:
        options.pop(alias, None)
    if choice is not None:
        options["evictable"] = choice
    return options


def registry_factory(cfg, run_id, section):
    from ..nc.cli import slot_list

    options = provider_options(section)
    store = options.pop("store", None)
    if store and store.startswith("weka://"):
        from yeto.cloud.weka_store import island_envs

        options["env"] = {**options.get("env", {}), **island_envs(store)}
    return TogetherProvider(run_id, slots=slot_list(cfg), pool=cfg["shard_base"], **options)


def pool_ops(cfg):
    from yeto.node.store import open_objects, pool_fence_store
    from yeto.rl.engine.store_dispense import DEFAULT_NAMESPACE

    from ..nc import cli, elastic

    section = cfg["provider"]
    provider = registry_factory(cfg, cli.run_id(cfg), section)
    store = section.get("store")

    def records():
        if store:
            return elastic.ObjectRecords(open_objects(store, env_file=cfg.get("r2_env_file")))
        return pool_fence_store(cfg)

    def dispense():
        config = cli.pool_dispense(cfg)
        if config is None:
            return None
        shared = cli.pool_dispense_store(cfg)
        objects = open_objects(shared, env_file=cfg.get("r2_env_file")) if shared else records().objects
        return objects, config.get("namespace") or DEFAULT_NAMESPACE

    path = cli.pool_data_path(cfg, records, dispense) if store or cfg.get("r2_env_file") or cfg.get("syncer") else None
    return ProviderPoolOps(provider, TogetherPodRoute(provider, cfg), path)


def offline_problems(cfg):
    from ..nc.cli import run_id

    section = cfg.get("provider") or {}
    try:
        registry_factory(cfg, run_id(cfg), section)
    except (TypeError, ValueError, KeyError) as error:
        return [f"together provider: {error}"]
    if not cfg.get("spec") and not section.get("command"):
        return ["together provider requires a sampler spec or command"]
    return []


def cleanup_release(r, ops, dry_run):
    ticket = r.id or r.name
    if dry_run:
        return True, f"would release Together ticket {ticket}", None
    if getattr(ops, "together_delete", None):
        result = ops.together_delete(r)
    else:
        attrs = r.attrs
        if not attrs.get("run_id") or not attrs.get("together") or "slot" not in attrs:
            return False, "Together ticket missing ownership information", None
        provider = TogetherProvider(attrs["run_id"], image="ledger", **attrs["together"])
        result = provider.release(attrs["slot"], ticket)
    return True, f"released Together ticket {ticket}", result


def ledger_cost(r, now, rates):
    from yeto.cost import billing

    rate = r.attrs.get("usd_per_hour")
    return billing._span_cost(r, r.created_at, now, None if rate is None else float(rate),
                              "" if rate is not None else "no price_usd_h configured")
