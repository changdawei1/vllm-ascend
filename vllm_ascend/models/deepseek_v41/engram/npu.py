# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU-side Engram storage, routing and lookup.

Tables are BF16, INT8/FP32 or native MXFP8/E8M0, sharded into contiguous hash
head buckets.  With ``EngramConfig.cpu_offload`` the shard stays in host memory:
``aclrtHostRegisterV2`` pins it and ``aclrtHostGetDevicePointer`` publishes the
address the NPU gather kernel reads, so an offloaded table needs neither an H2D
copy nor a host-side gather.
"""

import ctypes
import logging
import mmap
import os
import secrets
from functools import cache
from time import monotonic
from typing import cast

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.device.device_op import DeviceOperator

SCALE_GROUP = 32
# A 384M row table overflows the 32 bit offset arithmetic a single Triton tile
# can express, so the device address of every group of rows is published
# separately.
CHUNK_ROWS = 1 << 22


def _madvise_hugepage_mmap(m: mmap.mmap, size: int) -> None:
    """Ask the kernel to back a file-backed shared Engram mapping with THPs."""
    try:
        m.madvise(mmap.MADV_HUGEPAGE, 0, size)
    except (AttributeError, OSError) as exc:
        logger.warning("madvise(MADV_HUGEPAGE) failed for shared Engram: %s", exc)


def _open_shared_file(directory: str, size: int) -> tuple[int, str]:
    """Create a backing file of ``size`` bytes for a MAP_SHARED Engram table.

    The file is placed under ``directory`` (an uncapped tmpfs by default) rather
    than ``/dev/shm`` because the latter is frequently mounted with a ``size=``
    cap below an Engram table, which faults or is rejected by CANN at host
    registration (rc=107017). A regular file on a large tmpfs registers cleanly
    and is shareable across DP peer processes by path.
    """
    os.makedirs(directory, exist_ok=True)
    name = f"engram_shared_{secrets.token_hex(8)}"
    path = os.path.join(directory, name)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
    fd = os.open(path, flags, 0o600)
    try:
        os.ftruncate(fd, size)
    except OSError:
        os.close(fd)
        os.unlink(path)
        raise
    return fd, path


def engram_cpu_offload(vllm_config) -> bool:
    """Whether the Engram table is offloaded to host memory (UVA lookup).

    ``--engram-config`` turns on host offload. Without it, the tables stay on
    the device, exactly like upstream.
    """

    engram_config = getattr(vllm_config, "engram_config", None)
    return bool(engram_config is not None and engram_config.cpu_offload)


def quantize_engram_rows(rows):
    """Group32 symmetric INT8 with FP32 power-of-two scales and ties-to-even."""
    grouped = rows.float().unflatten(-1, (-1, SCALE_GROUP))
    maximum = grouped.abs().amax(-1, keepdim=True)
    scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum / 127)
    # NPU exp2 can return one ULP below an exact power of two, changing
    # ties-to-even codes. ldexp constructs the binary scale exactly.
    exponent = torch.ceil(torch.log2(scale))
    scale = torch.where(torch.isfinite(exponent), torch.ldexp(torch.ones_like(scale), exponent.int()), scale)
    codes = torch.round(grouped / scale).clamp(-127, 127).to(torch.int8).flatten(-2)
    return codes, scale.squeeze(-1)


def dequantize_engram_rows(codes, scale):
    # Keep one FP32 work buffer: in-place scaling avoids the extra FP32 result
    # allocation created by the broadcast multiply expression.
    decoded = codes.float().unflatten(-1, (-1, SCALE_GROUP))
    decoded.mul_(scale.unsqueeze(-1))
    return decoded.flatten(-2).bfloat16()


def gather_dequantize_engram_int8(
    weight: torch.Tensor,
    scales: torch.Tensor | None,
    ids: torch.Tensor,
    width: int,
    *,
    head_start: int = 0,
    local_heads: int = 1,
    pad_heads: int | None = None,
    output: torch.Tensor | None = None,
    vocab_start: int = 0,
    vocab_end: int | None = None,
) -> torch.Tensor:
    """Gather device rows, dequantizing INT8 or MXFP8 when scales are supplied.

    Returns ``[tokens * pad_heads, width]``; the head path views it as
    ``[tokens, pad_heads, width]``.
    """

    # Importing the ops package initializes the active Triton backend, so keep
    # it out of CPU-only routing and test workers.
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    pad_heads = local_heads if pad_heads is None else pad_heads
    vocab_end = weight.shape[0] if vocab_end is None else vocab_end
    tokens = ids.shape[0]
    rows = tokens * local_heads
    if output is None:
        output = torch.empty((tokens * pad_heads, width), dtype=torch.bfloat16, device=weight.device)
    if rows == 0:
        return output
    init_device_properties_triton()
    from vllm_ascend.ops.triton.engram_lookup import _engram_int8_gather_dequant_kernel

    _engram_int8_gather_dequant_kernel[(rows,)](
        weight,
        scales,
        ids,
        output,
        rows,
        vocab_start,
        vocab_end,
        ids.stride(0),
        WIDTH=width,
        GROUP=SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=pad_heads,
        QUANTIZED=scales is not None,
        MXFP8=weight.dtype == torch.float8_e4m3fn,
        num_warps=4,
    )
    return output


@cache
def _host_library() -> ctypes.CDLL:
    """The CANN runtime entry points that publish host memory to the device."""

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
    lib.aclrtMallocHost.restype = ctypes.c_int
    lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]
    lib.aclrtFreeHost.restype = ctypes.c_int
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostGetDevicePointer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.aclrtHostGetDevicePointer.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    return lib


class HostUvaBufferCleanupError(RuntimeError):
    """Keep a partially constructed host buffer available for cleanup retry."""

    def __init__(self, host_buffer, initialization_error, cleanup_error):
        super().__init__(
            f"Host buffer initialization failed: {initialization_error}; "
            f"cleanup failed: {cleanup_error}. Retry host_buffer.close()."
        )
        self.host_buffer = host_buffer


class HostUvaBuffer:
    """Host memory the device gathers from directly."""

    def __init__(self, shape, dtype, device, buffer_name, module):
        self.lib = _host_library()
        self._registered = False
        self.ptrs = None
        self.tensor = None
        self.buffer = None
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        # Align the payload to avoid incorrect device reads observed on A3/CANN 9.2;
        # retain the original allocation for free.
        alignment = 64 * 1024
        self._allocation_pointer = ctypes.c_void_p()
        rc = self.lib.aclrtMallocHost(ctypes.byref(self._allocation_pointer), size + alignment - 1, 0)
        if rc:
            raise RuntimeError(f"aclrtMallocHost failed: rc={rc} size={size}")
        allocation_address = self._allocation_pointer.value
        if allocation_address is None:
            raise RuntimeError("aclrtMallocHost returned a NULL pointer")
        self.pointer = ctypes.c_void_p((allocation_address + alignment - 1) // alignment * alignment)
        try:
            self.buffer = (ctypes.c_char * size).from_address(self.pointer.value)
            self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            rc = self.lib.aclrtHostRegisterV2(self.pointer, size, DeviceOperator.host_register_flags())
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}")
            self._registered = True
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Own the address table on the owning module: it is a device tensor
            # built while the sleep-mode weights mem-pool is active, and
            # level-2 sleep backs up nothing while restoring only
            # ``named_buffers()``, so an unregistered table comes back empty and
            # the gather kernel then dereferences garbage.  Registering here
            # rather than at the call site keeps every construction covered.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Assignment to the caller's owner has not completed. Retain
                # this allocation on the exception rather than lose the only
                # handle capable of retrying unregister/free.
                raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error
            raise
            raise

    def close(self):
        """Unregister and release the host range; safe to call more than once.

        The NPU gathers out of this range through the device address the
        registration published, so the mapping must not go away while work that
        reads it is still in flight.
        """
        if self.pointer is None or not self.pointer.value:
            return
        if self.ptrs is not None and self.ptrs.device.type == "npu":
            torch.npu.synchronize()
        if self._registered:
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed: rc={rc}")
            self._registered = False
        # A failed free must remain retryable without unregistering twice.
        rc = self.lib.aclrtFreeHost(self._allocation_pointer)
        if rc:
            raise RuntimeError(f"aclrtFreeHost failed: rc={rc}")
        self.tensor = None
        self.buffer = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()


def gather_dequantize_host_uva(
    codes: HostUvaBuffer,
    scales: HostUvaBuffer | None,
    ids: torch.Tensor,
    *,
    head_start: int = 0,
    local_heads: int = 1,
    pad_heads: int | None = None,
    output: torch.Tensor | None = None,
    vocab_start: int = 0,
    vocab_end: int | None = None,
) -> torch.Tensor:
    """Gather registered host rows, preserving BF16 when scales are absent.

    Returns ``[tokens * pad_heads, width]``; the head path views it as
    ``[tokens, pad_heads, width]``.
    """

    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    pad_heads = local_heads if pad_heads is None else pad_heads
    assert codes.tensor is not None
    width = codes.tensor.shape[-1]
    vocab_end = codes.tensor.shape[0] if vocab_end is None else vocab_end
    tokens = ids.shape[0]
    rows = tokens * local_heads
    if output is None:
        output = torch.empty((tokens * pad_heads, width), dtype=torch.bfloat16, device=ids.device)
    if rows == 0:
        return output
    init_device_properties_triton()
    # The kernel widens loaded IDs to int64; no extra cast/copy is needed here.
    from vllm_ascend.ops.triton.engram_lookup import _engram_host_uva_gather_dequant_kernel

    _engram_host_uva_gather_dequant_kernel[(rows,)](
        codes.ptrs,
        scales.ptrs if scales is not None else None,
        ids,
        output,
        rows,
        vocab_start,
        vocab_end,
        ids.stride(0),
        CHUNK=CHUNK_ROWS,
        WIDTH=width,
        GROUP=SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=pad_heads,
        QUANTIZED=scales is not None,
        MXFP8=codes.tensor.dtype == torch.float8_e4m3fn,
        num_warps=4,
    )
    return output


class SharedUvaBuffer:
    """One host range mapped and registered by every rank of a local group.

    The leader creates the SharedMemory segment; every rank registers its own
    mapping with CANN. The leader unlinks it after all ranks have attached.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module, *, checkpoint_layer_id: int | None = None):
        self.lib = _host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.tensor = None
        self.ptrs = None
        self.buffer = None
        self.mmap = None
        self.fileobj = None
        self.path = None
        self.pointer = ctypes.c_void_p()

        # Backing store: a regular file on a tmpfs that ``aclrtHostRegisterV2``
        # accepts, mapped MAP_SHARED so every DP peer sees the same pages.
        # ``multiprocessing.shared_memory.SharedMemory`` opens POSIX shm under
        # ``/dev/shm``, which on many Ascend containers is mounted with a
        # ``size=`` cap smaller than an Engram table (observed: /dev/shm
        # capped at 10.24 GiB while V4.1-Flash's shared table needs 11.44 GiB).
        # The over-large ftruncate then faults SIGBUS / CANN rejects the
        # mapping with rc=107017 (ACL_ERROR_RT_INVALID_HANDLE). A memfd or a
        # file on an uncapped tmpfs (/tmp here has ~1 TiB) registers cleanly at
        # the same address and size -- verified on A3/CANN 9.2. The default dir
        # is overridable via XLITE_ENGRAM_SHM_DIR for nodes whose /tmp is not
        # tmpfs or large enough; /dev/shm is used only when it is capacious.
        shm_dir = os.environ.get("XLITE_ENGRAM_SHM_DIR", "/tmp")
        alignment = 64 * 1024
        alloc_size = size + alignment - 1

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                fd, path = _open_shared_file(shm_dir, alloc_size)
                os.close(fd)
                payload = [path]
            except Exception as exc:  # noqa: BLE001 - reported to the group
                payload = [f"ERROR: {type(exc).__name__}: {exc}"]
        dist.broadcast_object_list(payload, src=leader, group=cpu_group)
        path = payload[0]
        if path is None or path.startswith("ERROR:"):
            raise RuntimeError(f"Engram shared backing creation failed: {path}")

        error = None
        try:
            # Every rank opens its own fd to the same path and maps it
            # MAP_SHARED: the kernel then provides a single backing for all
            # peers, the same semantics POSIX shm gave.
            self.fileobj = open(path, "r+b")
            self.mmap = mmap.mmap(
                self.fileobj.fileno(), alloc_size, mmap.MAP_SHARED
            )
            base = ctypes.addressof(ctypes.c_char.from_buffer(self.mmap))
            aligned = (base + alignment - 1) // alignment * alignment
            aligned_pointer = ctypes.c_void_p(aligned)
            self.path = path
            _madvise_hugepage_mmap(self.mmap, alloc_size)
            flags = DeviceOperator.host_register_flags()
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={size} backing={path}"
                logger.info("Shared Engram registration start %s", registration)
                started = monotonic()
            rc = self.lib.aclrtHostRegisterV2(aligned_pointer, size, flags)
            if not rc:
                # Let close() unregister the range even if the end clock or logger raises.
                self.pointer = aligned_pointer
            if log_registration:
                try:
                    elapsed = monotonic() - started
                    logger.info("Shared Engram registration end %s elapsed=%.6fs rc=%d", registration, elapsed, rc)
                except Exception as exc:
                    if not rc:
                        raise
                    reporting_error = f"; completion reporting failed: {type(exc).__name__}: {exc}"
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}{reporting_error}")
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.buffer = (ctypes.c_char * size).from_address(aligned)
            self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Registered here for the same reason as in HostUvaBuffer.__init__:
            # a level-2 wake restores ``named_buffers()`` only.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as exc:  # noqa: BLE001 - aggregated below
            error = f"{type(exc).__name__}: {exc}"

        errors: list[str | None] = [None] * group.world_size
        dist.all_gather_object(errors, error, group=cpu_group)
        failures = "; ".join(
            f"rank {dist.get_global_rank(cpu_group, index)}: {failure}"
            for index, failure in enumerate(errors)
            if failure is not None
        )
        # Fence every mapping (or every failure) before the leader unlinks.
        dist.barrier(group=cpu_group)
        # Unlink while the leader still owns the SharedMemory handle: close()
        # clears it. Existing mappings remain valid until each rank closes them.
        if group.rank_in_group == 0:
            self._unlink()
        if failures:
            initialization_error = RuntimeError(f"Engram shared-memory initialization failed: {failures}")
            try:
                self.close()
            except Exception as cleanup_error:
                # Construction has not returned an owner to the caller yet.
                # Keep the mapping alive until unregister/close can be retried.
                raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error
            raise initialization_error

    def _unlink(self) -> None:
        # The leader removes the backing file once every peer has mapped it;
        # an open mmap keeps the inode alive until close(), as with POSIX shm.
        if self.path is not None:
            try:
                os.unlink(self.path)
            except OSError as exc:
                logger.warning("Engram shared backing unlink failed: %s", exc)
            self.path = None

    def close(self) -> None:
        """Unregister and close the mapping; the backing is never aclrtFreeHost.

        Safe to call more than once.  A failed unregister raises and keeps the
        pointer, the CPU views and the device address table, so the caller can
        retry: the backing stays owned until CANN has really let go of it, the
        same contract as the private ``HostUvaBuffer``.  The
        mapping is only closed after the unregister succeeded -- or when
        there is nothing registered to begin with, e.g. after a failed
        ``aclrtHostRegisterV2``.
        """
        if self.pointer is not None and self.pointer.value:
            if self.ptrs is not None and self.ptrs.device.type == "npu":
                torch.npu.synchronize()
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed for shared Engram: rc={rc}")
        self.pointer = ctypes.c_void_p()
        self.tensor = None
        self.buffer = None
        self.ptrs = None
        if self.mmap is not None:
            self.mmap.close()
            self.mmap = None
        if self.fileobj is not None:
            self.fileobj.close()
            self.fileobj = None
