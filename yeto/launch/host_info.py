"""Host memory and cgroup v2 resource limits for container and rootfs runtimes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HostResourceReport:
    """Probed host resources and effective cgroup limits."""

    mem_total_bytes: int | None
    cgroup_memory_max_bytes: int | None
    effective_mem_bytes: int | None
    shm_bytes: int | None
    tmp_data_free_bytes: int | None
    workspace_free_bytes: int | None

    @property
    def effective_mem_gib(self) -> float | None:
        return round(self.effective_mem_bytes / (1 << 30), 2) if self.effective_mem_bytes is not None else None

    @property
    def shm_gib(self) -> float | None:
        return round(self.shm_bytes / (1 << 30), 2) if self.shm_bytes is not None else None


def parse_cgroup_memory_max(text: str | None) -> int | None:
    """Parse /sys/fs/cgroup/memory.max value.

    Returns None if 'max' or unreadable (indicating no cgroup limit),
    otherwise the byte limit as an integer.
    """
    if text is None:
        return None
    val = text.strip()
    if not val or val == "max":
        return None
    try:
        limit = int(val)
        return None if limit >= (1 << 60) else limit
    except ValueError:
        return None


def parse_meminfo_bytes(text: str | None) -> int | None:
    """Parse MemTotal from /proc/meminfo text in bytes."""
    if not text:
        return None
    for line in text.splitlines():
        key, _, val = line.partition(":")
        if key.strip() == "MemTotal":
            parts = val.strip().split()
            if parts:
                try:
                    return int(parts[0]) * 1024  # kB to bytes
                except ValueError:
                    return None
    return None


def effective_host_memory_bytes(
    mem_total_bytes: int | None,
    cgroup_memory_max_bytes: int | None,
) -> int | None:
    """Compute effective host RAM bytes: min(mem_total_bytes, cgroup_memory_max_bytes).

    If only one is present, returns that value. If neither is present, returns None.
    """
    if mem_total_bytes is not None and cgroup_memory_max_bytes is not None:
        return min(mem_total_bytes, cgroup_memory_max_bytes)
    return mem_total_bytes if mem_total_bytes is not None else cgroup_memory_max_bytes


def effective_host_memory_gib(
    mem_total_bytes: int | None,
    cgroup_memory_max_bytes: int | None,
) -> float | None:
    """Compute effective host RAM in GiB."""
    bytes_val = effective_host_memory_bytes(mem_total_bytes, cgroup_memory_max_bytes)
    return round(bytes_val / (1 << 30), 2) if bytes_val is not None else None


def parse_shm_size_bytes(text: str | None) -> int | None:
    """Parse /dev/shm capacity from df or statvfs output."""
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    # If single integer byte count
    try:
        return int(lines[0])
    except ValueError:
        pass
    # If df -Pk / df -B1 output
    target = lines[-1]
    parts = target.split()
    if len(parts) >= 2:
        try:
            return int(parts[1])
        except ValueError:
            pass
    return None


def parse_shm_size_gib(text: str | None) -> float | None:
    """Parse /dev/shm capacity in GiB."""
    bytes_val = parse_shm_size_bytes(text)
    return round(bytes_val / (1 << 30), 2) if bytes_val is not None else None


def read_local_cgroup_memory_max() -> int | None:
    """Read local cgroup v2 memory.max limit if running under cgroup v2."""
    path = Path("/sys/fs/cgroup/memory.max")
    try:
        if path.is_file():
            return parse_cgroup_memory_max(path.read_text())
    except OSError:
        pass
    return None


def read_local_meminfo_bytes() -> int | None:
    """Read local MemTotal from /proc/meminfo or sysconf."""
    path = Path("/proc/meminfo")
    try:
        if path.is_file():
            return parse_meminfo_bytes(path.read_text())
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def read_local_shm_bytes() -> int | None:
    """Read capacity of /dev/shm locally."""
    path = Path("/dev/shm")
    try:
        if path.exists():
            st = os.statvfs(path)
            return st.f_blocks * st.f_frsize
    except (OSError, AttributeError):
        pass
    return None


def probe_local_host_resources(
    tmp_data_dir: str | Path = "/tmp/data",
    workspace_dir: str | Path = "/workspace",
) -> HostResourceReport:
    """Probe local host memory, cgroup ceiling, shm, and storage partitions."""
    mem_total = read_local_meminfo_bytes()
    cg_max = read_local_cgroup_memory_max()
    eff_mem = effective_host_memory_bytes(mem_total, cg_max)
    shm = read_local_shm_bytes()

    tmp_free: int | None = None
    try:
        p = Path(tmp_data_dir)
        if p.exists():
            st = os.statvfs(p)
            tmp_free = st.f_bavail * st.f_frsize
    except (OSError, AttributeError):
        pass

    ws_free: int | None = None
    try:
        p = Path(workspace_dir)
        if p.exists():
            st = os.statvfs(p)
            ws_free = st.f_bavail * st.f_frsize
    except (OSError, AttributeError):
        pass

    return HostResourceReport(
        mem_total_bytes=mem_total,
        cgroup_memory_max_bytes=cg_max,
        effective_mem_bytes=eff_mem,
        shm_bytes=shm,
        tmp_data_free_bytes=tmp_free,
        workspace_free_bytes=ws_free,
    )
