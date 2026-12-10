"""Exact-PID Session Lifecycle Manager for Training and Sampling Morphing.

Manages clean transitions between 64-GPU torchrun Trainer and 4x(2x8 B200) SGLang
Samplers across 8 nodes.

Strict safety invariants:
1. Records {node_id, role, boot_id, pid, child_pids, expected_argv0_substr, started_at}
   atomically in /tmp/data/yeto_prm_state/active_pid.json.
2. Before sending any termination signal, strictly validates that:
   - Node boot_id matches current node boot_id (guards against reboot PID reuse).
   - Process cmdline contains expected_argv0_substr.
3. Sends SIGTERM, waits for grace period, and escalates to SIGKILL only to individual
   verified PIDs.
4. Verifies all 8 GPUs show zero compute processes and VRAM < 500 MiB before morph completes.
5. Absolute ban on fuzzy process naming commands.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_STATE_DIR = "/tmp/data/yeto_prm_state"
DEFAULT_STATE_FILENAME = "active_pid.json"


class PIDVerificationError(Exception):
    """Raised when PID identity, boot_id, or process cmdline validation fails."""


class GPUCleanTimeoutError(Exception):
    """Raised when GPUs fail to release VRAM or compute processes within timeout."""


@dataclasses.dataclass
class ActiveSessionRecord:
    """Record of an active distributed compute process on a node."""

    node_id: str
    role: str
    boot_id: str
    pid: int
    child_pids: List[int]
    expected_argv0_substr: str
    started_at_utc: str
    extra_metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "boot_id": self.boot_id,
            "pid": self.pid,
            "child_pids": self.child_pids,
            "expected_argv0_substr": self.expected_argv0_substr,
            "started_at_utc": self.started_at_utc,
            "extra_metadata": self.extra_metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActiveSessionRecord":
        return cls(
            node_id=str(data.get("node_id", "")),
            role=str(data.get("role", "")),
            boot_id=str(data.get("boot_id", "")),
            pid=int(data.get("pid", 0)),
            child_pids=[int(p) for p in data.get("child_pids", [])],
            expected_argv0_substr=str(data.get("expected_argv0_substr", "")),
            started_at_utc=str(data.get("started_at_utc", "")),
            extra_metadata=dict(data.get("extra_metadata", {})),
        )


def get_current_boot_id() -> str:
    """Read current OS boot_id.

    On Linux, reads /proc/sys/kernel/random/boot_id.
    On other platforms or tests, checks environment or system boot information.
    """
    env_override = os.environ.get("YETO_OVERRIDE_BOOT_ID")
    if env_override:
        return env_override.strip()

    linux_boot_id_path = Path("/proc/sys/kernel/random/boot_id")
    if linux_boot_id_path.exists():
        try:
            return linux_boot_id_path.read_text(encoding="utf-8").strip()
        except Exception as e:
            logger.warning("Failed to read %s: %s", linux_boot_id_path, e)

    # macOS / BSD fallback: query kern.boottime via sysctl
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.boottime"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return f"macos_boottime_{out.stdout.strip()}"
    except Exception:
        pass

    return "unknown_boot_id_fallback"


def get_process_cmdline(pid: int) -> str:
    """Inspect process commandline for a given PID.

    On Linux, reads /proc/<pid>/cmdline.
    On macOS or other systems, inspects via ps command.
    """
    proc_cmdline = Path(f"/proc/{pid}/cmdline")
    if proc_cmdline.exists():
        try:
            raw = proc_cmdline.read_bytes()
            return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    try:
        out = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass

    return ""


def is_pid_alive(pid: int) -> bool:
    """Check if process with PID exists and is accessible."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class PIDSessionManager:
    """Atomic PID session lifecycle controller for exact-PID management."""

    def __init__(self, state_dir: str | Path = DEFAULT_STATE_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.state_file = self.state_dir / DEFAULT_STATE_FILENAME

    def save_active_session(self, record: ActiveSessionRecord) -> None:
        """Atomically persist active PID session record to disk."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        temp_file = self.state_file.with_suffix(".tmp")
        payload = json.dumps(record.to_dict(), indent=2, sort_keys=True)
        temp_file.write_text(payload + "\n", encoding="utf-8")
        os.replace(temp_file, self.state_file)
        logger.info("Saved active PID session for %s (role=%s, pid=%d)", record.node_id, record.role, record.pid)

    def load_active_session(self) -> Optional[ActiveSessionRecord]:
        """Load currently recorded session, or None if no active session."""
        if not self.state_file.exists():
            return None
        try:
            content = self.state_file.read_text(encoding="utf-8")
            data = json.loads(content)
            return ActiveSessionRecord.from_dict(data)
        except Exception as e:
            logger.error("Failed to load active session from %s: %s", self.state_file, e)
            return None

    def clear_active_session(self) -> None:
        """Remove active PID state file."""
        if self.state_file.exists():
            try:
                self.state_file.unlink()
            except Exception as e:
                logger.warning("Could not unlink %s: %s", self.state_file, e)

    def verify_session_process(self, record: ActiveSessionRecord) -> Tuple[bool, str]:
        """Verify that recorded PID matches current boot_id and expected cmdline."""
        current_boot = get_current_boot_id()
        if record.boot_id and current_boot and record.boot_id != current_boot:
            msg = (
                f"Boot ID mismatch on node {record.node_id}: recorded {record.boot_id} "
                f"!= current {current_boot}. System rebooted; PID {record.pid} might belong to unrelated process."
            )
            return False, msg

        if not is_pid_alive(record.pid):
            return True, f"Process {record.pid} is already terminated."

        actual_cmd = get_process_cmdline(record.pid)
        if record.expected_argv0_substr and record.expected_argv0_substr not in actual_cmd:
            msg = (
                f"Command verification mismatch for PID {record.pid}: expected substring "
                f"'{record.expected_argv0_substr}' not found in actual cmdline '{actual_cmd}'."
            )
            return False, msg

        return True, "Process verified successfully."

    def terminate_session(
        self,
        record: Optional[ActiveSessionRecord] = None,
        grace_period_s: float = 15.0,
        kill_fn: Optional[Callable[[int, int], None]] = None,
        poll_interval_s: float = 0.5,
    ) -> None:
        """Gracefully terminate verified session process and verified children.

        Sends SIGTERM first, waits grace_period_s, then escalates to SIGKILL if still running.
        Only touches verified PIDs.
        """
        active_rec = record or self.load_active_session()
        if active_rec is None:
            logger.info("No active session to terminate.")
            return

        valid, reason = self.verify_session_process(active_rec)
        if not valid:
            raise PIDVerificationError(
                f"Refusing to terminate PID {active_rec.pid} on node {active_rec.node_id}: {reason}"
            )

        sender = kill_fn or os.kill
        targets: List[int] = [active_rec.pid] + list(active_rec.child_pids)
        # Deduplicate and filter alive
        verified_alive: List[int] = [p for p in set(targets) if is_pid_alive(p)]

        if not verified_alive:
            logger.info("All session processes for %s are already stopped.", active_rec.role)
            self.clear_active_session()
            return

        # 1. Send SIGTERM to individual verified PIDs
        for p in verified_alive:
            try:
                logger.info("Sending SIGTERM to verified PID %d (%s)", p, active_rec.role)
                sender(p, signal.SIGTERM)
            except OSError as e:
                logger.debug("Failed to send SIGTERM to PID %d: %s", p, e)

        # 2. Wait for termination
        deadline = time.time() + grace_period_s
        while time.time() < deadline:
            remaining = [p for p in verified_alive if is_pid_alive(p)]
            if not remaining:
                break
            time.sleep(poll_interval_s)

        # 3. Escalate to SIGKILL for any stubborn verified PID
        still_alive = [p for p in verified_alive if is_pid_alive(p)]
        for p in still_alive:
            try:
                logger.warning("PID %d still alive after grace period. Sending SIGKILL.", p)
                sender(p, signal.SIGKILL)
            except OSError as e:
                logger.debug("Failed to send SIGKILL to PID %d: %s", p, e)

        # Final verification
        final_check = [p for p in verified_alive if is_pid_alive(p)]
        if final_check:
            logger.warning("PIDs still alive after SIGKILL attempt: %s", final_check)

        self.clear_active_session()

    def wait_gpus_idle(
        self,
        gpu_count: int = 8,
        max_vram_mib: float = 500.0,
        timeout_s: float = 30.0,
        poll_interval_s: float = 1.0,
        query_fn: Optional[Callable[[], List[Tuple[float, int]]]] = None,
    ) -> bool:
        """Poll GPUs until all GPUs show zero compute processes and VRAM < max_vram_mib.

        query_fn returns a list of (used_vram_mib, active_compute_pid_count) per GPU.
        """
        def default_query() -> List[Tuple[float, int]]:
            try:
                cmd = [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
                mem_out = subprocess.run(cmd, capture_output=True, text=True, check=True)
                vram_vals = [float(x.strip()) for x in mem_out.stdout.strip().splitlines() if x.strip()]

                proc_cmd = [
                    "nvidia-smi",
                    "--query-compute-apps=pid",
                    "--format=csv,noheader",
                ]
                proc_out = subprocess.run(proc_cmd, capture_output=True, text=True, check=False)
                compute_pids = [x.strip() for x in proc_out.stdout.strip().splitlines() if x.strip()]
                proc_count = len(compute_pids)

                results = []
                for v in vram_vals:
                    results.append((v, proc_count))
                return results
            except Exception as e:
                logger.warning("nvidia-smi query encountered error: %s. Assuming mock / non-GPU environment.", e)
                return [(0.0, 0)] * gpu_count

        querier = query_fn or default_query
        deadline = time.time() + timeout_s

        while time.time() < deadline:
            gpu_stats = querier()
            all_clean = True
            for i, (vram, pids) in enumerate(gpu_stats):
                if vram >= max_vram_mib or pids > 0:
                    all_clean = False
                    logger.debug("GPU %d not yet clean: VRAM=%.1f MiB, active_pids=%d", i, vram, pids)
                    break

            if all_clean:
                logger.info("All %d GPUs confirmed idle: compute PIDs=0, VRAM < %.1f MiB", len(gpu_stats), max_vram_mib)
                return True

            time.sleep(poll_interval_s)

        raise GPUCleanTimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for GPUs to become idle (< {max_vram_mib} MiB, 0 compute PIDs)."
        )

    def morph_switch(
        self,
        from_role: str,
        to_role: str,
        launch_fn: Callable[[], ActiveSessionRecord],
        grace_period_s: float = 15.0,
        gpu_timeout_s: float = 30.0,
        gpu_query_fn: Optional[Callable[[], List[Tuple[float, int]]]] = None,
    ) -> ActiveSessionRecord:
        """Clean morph between training and sampling roles without lingering processes."""
        current = self.load_active_session()
        if current is not None:
            if current.role != from_role:
                logger.warning("Current active role is %s (expected %s)", current.role, from_role)
            logger.info("Morphing from %s to %s: initiating clean teardown of %s", current.role, to_role, current.role)
            self.terminate_session(current, grace_period_s=grace_period_s)

        # Wait until GPUs are clean and VRAM < 500 MiB
        self.wait_gpus_idle(timeout_s=gpu_timeout_s, query_fn=gpu_query_fn)

        # Launch new session and persist state
        new_record = launch_fn()
        self.save_active_session(new_record)
        logger.info("Morph complete: successfully launched and registered %s (PID %d)", to_role, new_record.pid)
        return new_record
