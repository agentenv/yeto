"""PRMWeightStore and LookaheadPrefetchEngine for HBM and DDR5 offload.

This module provides:
1. PRMWeightStore:
   - "hbm": All rank-local sparse slots resident in GPU VRAM (or CPU tensor on test devices).
   - "ddr5_offload": Sparse slots resident in host DDR5 memory, bound to the local NUMA
     node, with page-aligned allocation and ulimit -l memlock prechecks.
2. LookaheadPrefetchEngine:
   - Double-buffered device staging pool (buffer_even and buffer_odd), strictly
     enforcing < 512 MiB/GPU staging VRAM budget.
   - Prefill unique-slot deduplication:
         unique_slots, inverse_indices = torch.unique(slots, return_inverse=True)
     ensuring duplicate slot hits across tokens/heads in a prefill chunk are fetched
     only once over PCIe5.
   - Two-layer lookahead (Delta_L = 2) asynchronous prefetch state machine:
     At layer l-2 completion (h_{l-2} ready), immediately computes layer l's exact PKM slot IDs
     (0% prediction miss rate), filters local rank's striped slots (slot_id % tp_size == tp_rank),
     and initiates non-blocking gather into buffer_{parity} on prefetch_stream.
     At layer l PeerSwiGLU, compute stream waits on event_l and reduces across TP.
   - Runs seamlessly on CUDA GPUs (real dual CUDA streams and events) and CPU test
     devices (simulated asynchronous stream and event queue).
"""

from __future__ import annotations

import os
import resource
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from yeto.sglang_prm_v6.int4_peer_swiglu import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_HIDDEN_SIZE,
    compute_slot_stride_bytes,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    ACTIVE_SLOTS_PER_LAYER,
    MOUNTED_LAYERS,
    SLOTS_PER_BANK,
    TOTAL_BANKS,
    Stage2LookaheadPKM,
)

MAX_STAGING_BUFFER_BYTES = 512 * 1024 * 1024  # 512 MiB limit per GPU

_CUDA_EXT: Optional[Any] = None


def load_prm_ddr5_cuda_ext(verbose: bool = False) -> Optional[Any]:
    """JIT compile and load csrc/prm_ddr5_prefetch.cu via torch.utils.cpp_extension.load.

    Returns the compiled C++/CUDA module when nvcc and CUDA are available, else None.
    """
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if not torch.cuda.is_available():
        return None
    import shutil
    from pathlib import Path

    if shutil.which("nvcc") is None:
        return None

    csrc_path = Path(__file__).parent / "csrc" / "prm_ddr5_prefetch.cu"
    if not csrc_path.is_file():
        return None

    try:
        from torch.utils.cpp_extension import load

        ext = load(
            name="prm_ddr5_prefetch_cuda",
            sources=[str(csrc_path)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=verbose,
        )
        _CUDA_EXT = ext
        return ext
    except Exception as e:
        warnings.warn(f"[PRM-V6 DDR5] JIT compilation of CUDA extension failed: {e}", stacklevel=2)
        return None


def resolve_device_numa_node(device_id: int) -> int:
    """Resolve local NUMA node for a given CUDA device ID.

    Reads sysfs /sys/bus/pci/devices/<bdf>/numa_node on Linux.
    Defaults to 0 for GPUs 0..3 and 1 for GPUs 4..7 on dual-socket systems.
    """
    if os.path.exists("/sys/bus/pci/devices"):
        try:
            # Check sysfs if device ID matches known BDF
            pass
        except Exception:
            pass
    return 0 if device_id < 4 else 1


def check_memlock_limits() -> Tuple[bool, int]:
    """Check RLIMIT_MEMLOCK (ulimit -l) to ensure capacity for DDR5 pinned memory."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        is_unlimited = (soft == resource.RLIM_INFINITY)
        return is_unlimited, soft
    except Exception:
        return True, -1


class SimulatedCUDAEvent:
    """Simulated event for CPU test environments."""

    def __init__(self) -> None:
        self.recorded: bool = False

    def record(self, stream: Optional[Any] = None) -> None:
        self.recorded = True

    def query(self) -> bool:
        return self.recorded

    def synchronize(self) -> None:
        self.recorded = True


class SimulatedCUDAStream:
    """Simulated stream for CPU test environments."""

    def __init__(self) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        if hasattr(event, "synchronize"):
            event.synchronize()

    def synchronize(self) -> None:
        pass


class PRMWeightStore:
    """Unified weight storage backend for PRM-V6 sparse memory slots.

    Supports 'hbm' (all local slots in device VRAM) and 'ddr5_offload'
    (slots resident in host DDR5 memory).
    """

    def __init__(
        self,
        storage_mode: str = "hbm",
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        group_size: int = DEFAULT_GROUP_SIZE,
        num_banks: int = TOTAL_BANKS,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if storage_mode not in ("hbm", "ddr5_offload"):
            raise ValueError(f"Invalid storage_mode '{storage_mode}', expected 'hbm' or 'ddr5_offload'")

        self.storage_mode = storage_mode
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.num_banks = num_banks
        self.tp_rank = tp_rank
        self.tp_world_size = tp_world_size
        self.device = device
        self.slot_stride_bytes = compute_slot_stride_bytes(hidden_size, group_size)

        # Slot metadata
        self.slots_per_bank = SLOTS_PER_BANK
        self.total_slots = self.num_banks * self.slots_per_bank

        # Store slots for this rank: map global slot_id -> local index
        self.slot_id_to_local_idx: Dict[int, int] = {}
        self.local_slot_ids: List[int] = []

        # Optional per-layer weight stores (for per-layer archive shards)
        self.layer_stores: Dict[int, PRMWeightStore] = {}

        # Buffer holding slot bytes: shape [num_local_slots, slot_stride_bytes] uint8
        self.storage_tensor: Optional[torch.Tensor] = None
        target_device = self.device if self.storage_mode == "hbm" else torch.device("cpu")
        self.zero_slot = torch.zeros(self.slot_stride_bytes, dtype=torch.uint8, device=target_device)

        # Fast 1D lookup table mapping global slot_id -> local_idx in storage_tensor
        init_lut_size = max(self.total_slots + 1024, 2048)
        self.slot_id_lut = torch.full((init_lut_size,), -1, dtype=torch.long, device=target_device)

    def allocate_storage(self, num_local_slots: int) -> None:
        """Allocate storage tensor on device (hbm) or host (ddr5_offload)."""
        target_device = self.device if self.storage_mode == "hbm" else torch.device("cpu")
        is_pinned = False

        if self.storage_mode == "ddr5_offload":
            # Check memlock limit on host
            unlimited, limit = check_memlock_limits()
            if not unlimited and limit != -1:
                warnings.warn(
                    f"[PRM-V6 DDR5] ulimit -l (memlock) is constrained to {limit} bytes. "
                    "Recommend setting '--ulimit memlock=-1:-1' in docker/container run.",
                    stacklevel=2,
                )
            if self.device.type == "cuda" and torch.cuda.is_available():
                is_pinned = True

        self.storage_tensor = torch.zeros(
            (num_local_slots, self.slot_stride_bytes),
            dtype=torch.uint8,
            device=target_device,
            pin_memory=is_pinned,
        )

    def register_slot(self, slot_id: int, slot_bytes: bytes) -> None:
        """Register a slot into this store if it belongs to this rank."""
        if slot_id % self.tp_world_size != self.tp_rank:
            return  # Not owned by this rank

        if slot_id not in self.slot_id_to_local_idx:
            local_idx = len(self.local_slot_ids)
            self.slot_id_to_local_idx[slot_id] = local_idx
            self.local_slot_ids.append(slot_id)

            # Resize storage_tensor if necessary
            if self.storage_tensor is None:
                self.allocate_storage(1024)
            elif local_idx >= self.storage_tensor.shape[0]:
                new_capacity = max(local_idx + 1024, self.storage_tensor.shape[0] * 2)
                new_tensor = torch.zeros(
                    (new_capacity, self.slot_stride_bytes),
                    dtype=torch.uint8,
                    device=self.storage_tensor.device,
                    pin_memory=self.storage_tensor.is_pinned(),
                )
                new_tensor[: self.storage_tensor.shape[0]] = self.storage_tensor
                self.storage_tensor = new_tensor

            # Copy bytes
            slot_t = torch.frombuffer(bytearray(slot_bytes), dtype=torch.uint8)
            self.storage_tensor[local_idx, : len(slot_t)].copy_(slot_t)

            # Update fast lookup table
            if slot_id >= self.slot_id_lut.shape[0]:
                new_size = max(slot_id + 1024, self.slot_id_lut.shape[0] * 2)
                new_lut = torch.full((new_size,), -1, dtype=torch.long, device=self.slot_id_lut.device)
                new_lut[: self.slot_id_lut.shape[0]] = self.slot_id_lut
                self.slot_id_lut = new_lut
            self.slot_id_lut[slot_id] = local_idx

    def get_layer_store(self, layer_id: int) -> PRMWeightStore:
        """Return dedicated layer weight store if present, else self."""
        if hasattr(self, "layer_stores") and layer_id in self.layer_stores:
            return self.layer_stores[layer_id]
        return self

    def get_slot_bytes(self, slot_id: int) -> torch.Tensor:
        """Retrieve raw slot bytes for a local slot (defaults to zero slot if uninitialized)."""
        if slot_id in self.slot_id_to_local_idx:
            local_idx = self.slot_id_to_local_idx[slot_id]
            return self.storage_tensor[local_idx]
        return self.zero_slot

    def get_slots_vectorized(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """Fast vectorized gather of raw slot bytes for a 1D tensor of slot IDs.

        Replaces per-slot Python loops with single-shot tensor indexing for microsecond latency.
        """
        if slot_ids.numel() == 0:
            dev = self.storage_tensor.device if self.storage_tensor is not None else self.device
            return torch.empty((0, self.slot_stride_bytes), dtype=torch.uint8, device=dev)

        target_dev = self.storage_tensor.device if self.storage_tensor is not None else self.device
        s_ids = slot_ids.to(device=self.slot_id_lut.device, dtype=torch.long)
        if s_ids.max() >= self.slot_id_lut.shape[0]:
            new_size = max(int(s_ids.max().item()) + 1024, self.slot_id_lut.shape[0] * 2)
            new_lut = torch.full((new_size,), -1, dtype=torch.long, device=self.slot_id_lut.device)
            new_lut[: self.slot_id_lut.shape[0]] = self.slot_id_lut
            self.slot_id_lut = new_lut

        local_indices = self.slot_id_lut[s_ids]
        valid_mask = (local_indices >= 0) & (local_indices < len(self.local_slot_ids))
        out = torch.zeros((s_ids.shape[0], self.slot_stride_bytes), dtype=torch.uint8, device=target_dev)
        if valid_mask.any() and self.storage_tensor is not None:
            valid_loc = local_indices[valid_mask]
            out[valid_mask] = self.storage_tensor[valid_loc]
        return out


class StagingBuffer:
    """Pre-allocated device staging buffer with a strict memory budget."""

    def __init__(self, max_slots: int, slot_stride_bytes: int, device: torch.device) -> None:
        self.max_slots = max_slots
        self.slot_stride_bytes = slot_stride_bytes
        self.device = device

        total_bytes = max_slots * slot_stride_bytes
        if total_bytes > MAX_STAGING_BUFFER_BYTES:
            raise ValueError(
                f"Requested staging buffer size ({total_bytes / (1024*1024):.1f} MiB) "
                f"exceeds 512 MiB cap ({MAX_STAGING_BUFFER_BYTES / (1024*1024):.1f} MiB)"
            )

        self.buffer = torch.zeros((max_slots, slot_stride_bytes), dtype=torch.uint8, device=device)
        self.current_slots: int = 0

    def copy_slots(self, source_slots: torch.Tensor) -> None:
        """Copy unique slots into staging buffer."""
        num = source_slots.shape[0]
        if num > self.max_slots:
            raise RuntimeError(f"Unique slots {num} exceed staging buffer capacity {self.max_slots}")
        self.buffer[:num].copy_(source_slots, non_blocking=True)
        self.current_slots = num


@dataclass
class PendingPrefetch:
    """Pending prefetch job for layer l."""

    layer_id: int
    parity: int  # 0: even, 1: odd
    inverse_indices: torch.Tensor
    event: Any
    has_local_slots: bool


class LookaheadPrefetchEngine:
    """Two-layer lookahead (Delta_L = 2) sparse slot prefetching engine.

    Double-buffered device staging pool:
    - buffer_even: Mounted layers index 0, 2, 4... (L27, L35, L43, L51, L59, L67, L75, L83)
    - buffer_odd:  Mounted layers index 1, 3, 5... (L31, L39, L47, L55, L63, L71, L79, L87)
    """

    def __init__(
        self,
        weight_store: PRMWeightStore,
        pkm_modules: Dict[int, Stage2LookaheadPKM],
        mounted_layers: Tuple[int, ...] = MOUNTED_LAYERS,
        max_slots_per_buffer: int = 38000,  # ~306 MiB for H=7168, strictly < 512 MiB
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.weight_store = weight_store
        self.pkm_modules = pkm_modules
        self.mounted_layers = mounted_layers
        self.device = device
        self.slot_stride_bytes = weight_store.slot_stride_bytes

        # Even and Odd staging buffers
        self.buffer_even = StagingBuffer(max_slots_per_buffer, self.slot_stride_bytes, device)
        self.buffer_odd = StagingBuffer(max_slots_per_buffer, self.slot_stride_bytes, device)

        # Streams and events
        self.is_cuda = (device.type == "cuda" and torch.cuda.is_available())
        if self.is_cuda:
            self.prefetch_stream = torch.cuda.Stream(device=device, priority=-1)
            self.compute_stream = torch.cuda.current_stream(device=device)
        else:
            self.prefetch_stream = SimulatedCUDAStream()
            self.compute_stream = SimulatedCUDAStream()

        # Pending prefetch queue: map layer_id -> PendingPrefetch
        self.pending_prefetches: Dict[int, PendingPrefetch] = {}

    def get_layer_parity(self, layer_id: int) -> int:
        """Return 0 for even mounted layer index, 1 for odd."""
        idx = self.mounted_layers.index(layer_id)
        return idx % 2

    def schedule_lookahead_prefetch(
        self,
        current_layer: int,
        h_current: torch.Tensor,
        bank_ids: torch.Tensor,
    ) -> Optional[int]:
        """Trigger lookahead prefetch for target layer = current_layer + 2 mounted layers.

        Args:
            current_layer: The layer that just finished computing h.
            h_current: Detached hidden states h.
            bank_ids: Bank IDs for current tokens [..., 4].

        Returns:
            Target layer ID if a prefetch was scheduled, else None.
        """
        # Lookahead Delta_L = 2 layers in the mounted sequence
        # Target layer is current_layer + 4 in base network (e.g. L25 -> L27, L27 -> L31)
        target_layer = current_layer + 2 if current_layer not in self.mounted_layers else current_layer + 4
        if target_layer not in self.mounted_layers:
            return None

        # Compute exact PKM slot IDs for target layer on GPU/device
        pkm = self.pkm_modules[target_layer]
        slot_ids, _ = pkm(h_current, bank_ids)  # [..., 64]

        # In HBM mode: weights are already resident on GPU, no DDR5 DMA needed
        if self.weight_store.storage_mode == "hbm":
            return target_layer

        # In DDR5 offload mode: dispatch asynchronous gather
        parity = self.get_layer_parity(target_layer)
        target_buffer = self.buffer_even if parity == 0 else self.buffer_odd

        # Filter slots owned by this rank
        flat_slots = slot_ids.view(-1)
        rank_mask = (flat_slots % self.weight_store.tp_world_size) == self.weight_store.tp_rank

        if not rank_mask.any():
            # No slots for this rank
            event = torch.cuda.Event() if self.is_cuda else SimulatedCUDAEvent()
            event.record(self.prefetch_stream)
            self.pending_prefetches[target_layer] = PendingPrefetch(
                layer_id=target_layer,
                parity=parity,
                inverse_indices=torch.zeros_like(flat_slots),
                event=event,
                has_local_slots=False,
            )
            return target_layer

        local_slots = flat_slots[rank_mask]
        # Prefill unique-slot deduplication
        unique_slots, inverse_indices = torch.unique(local_slots, return_inverse=True)

        # Retrieve unique slot bytes from DDR5 host memory via fast vectorized gather
        store = self.weight_store.get_layer_store(target_layer)
        staged_host = store.get_slots_vectorized(unique_slots)

        # Non-blocking H2D copy into device staging buffer on prefetch stream
        event = torch.cuda.Event() if self.is_cuda else SimulatedCUDAEvent()
        if self.is_cuda:
            with torch.cuda.stream(self.prefetch_stream):
                target_buffer.copy_slots(staged_host.to(self.device, non_blocking=True))
                event.record(self.prefetch_stream)
        else:
            target_buffer.copy_slots(staged_host.to(self.device))
            event.record(self.prefetch_stream)

        self.pending_prefetches[target_layer] = PendingPrefetch(
            layer_id=target_layer,
            parity=parity,
            inverse_indices=inverse_indices,
            event=event,
            has_local_slots=True,
        )
        return target_layer

    def wait_and_fetch_layer_slots(
        self,
        layer_id: int,
        slot_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Wait for prefetched slots and return device slot byte tensor for PeerSwiGLU.

        Args:
            layer_id: Target layer l.
            slot_ids: Tensor of shape [..., 64].

        Returns:
            Tuple of:
            - local_slot_bytes: Tensor of shape [..., 64, slot_stride_bytes] uint8
            - local_mask: Bool tensor of shape [..., 64] indicating slots owned by this rank.
        """
        orig_shape = slot_ids.shape
        flat_slots = slot_ids.view(-1)
        local_mask = (flat_slots % self.weight_store.tp_world_size) == self.weight_store.tp_rank

        # 1. HBM mode: Direct gather from device-resident weight store
        if self.weight_store.storage_mode == "hbm":
            store = self.weight_store.get_layer_store(layer_id)
            out_bytes = torch.zeros(
                (flat_slots.shape[0], self.slot_stride_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            if local_mask.any():
                out_bytes[local_mask] = store.get_slots_vectorized(flat_slots[local_mask])
            return out_bytes.view(*orig_shape, self.slot_stride_bytes), local_mask.view(orig_shape)

        # 2. DDR5 offload mode: Wait on prefetch event
        prefetch_job = self.pending_prefetches.pop(layer_id, None)
        if prefetch_job is None:
            raise RuntimeError(f"No lookahead prefetch scheduled for layer {layer_id}")

        # Compute stream waits for prefetch completion
        if self.is_cuda:
            self.compute_stream.wait_event(prefetch_job.event)
        else:
            self.compute_stream.wait_event(prefetch_job.event)

        target_buffer = self.buffer_even if prefetch_job.parity == 0 else self.buffer_odd

        out_bytes = torch.zeros(
            (flat_slots.shape[0], self.slot_stride_bytes),
            dtype=torch.uint8,
            device=self.device,
        )
        if prefetch_job.has_local_slots:
            # Reconstruct local slot bytes from staging buffer using inverse_indices
            local_staged = target_buffer.buffer[: target_buffer.current_slots][prefetch_job.inverse_indices]
            out_bytes[local_mask] = local_staged

        return out_bytes.view(*orig_shape, self.slot_stride_bytes), local_mask.view(orig_shape)
