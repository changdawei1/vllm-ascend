#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Xlite integration module for vLLM-Ascend."""

from __future__ import annotations

import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import regex as re
import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config
from xlite._C import (
    AttnCxA,
    AttnDSA,
    AttnHybridGdn,
    AttnHybridKda,
    AttnMetaV2,
    AttnMHA,
    AttnMLA,
    Runtime,
    ScoringFuncSigmoid,
    ScoringFuncSoftmax,
    ScoringFuncSqrtsoftplus,
    V41LayerRole,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX

# Per-step routing diagnostics: set XLITE_STEP_DEBUG=1 in a worker to log each
# XliteWrapper.__call__ token-budget decision (which path the rank took and why).
_XLITE_STEP_DEBUG = os.environ.get("XLITE_STEP_DEBUG") == "1"
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, get_kv_cache_compression_ratio
from vllm_ascend.models.layer.attention.layer import dsv4_block_sizes
from vllm_ascend.ops.rotary_embedding import AscendRotaryEmbedding
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.xlite.utils import (
    DeqReplay,
    MatmulSlot,
    WeightGetterConfig,
    WeightUtils,
    XModel,
    XModelConfig,
    _TensorRepr,
    as_str_tuple,
    get_dotted_attr,
    get_layer_attrs,
    get_layer_weights,
    get_sliced_weights,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionBackend

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.xlite.xlite_model_runner import XliteModelRunner


KVCacheInput: TypeAlias = list[torch.Tensor] | dict[str, Any]
XliteForwardResult: TypeAlias = torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]
XliteLayerCaches: TypeAlias = Mapping[int, Mapping[str, Any]]
"""Per-layer runner cache views, keyed by layer index then cache name (see
:meth:`XliteModelRunner._xlite_kv_caches` for how the runner builds it)."""


# ----- Safe NPU event destruction under the forward-thread deep pipeline -----
#
# ``torch.npu.Stream.wait_stream()`` records a fresh temporary event, and the
# event object dies as soon as the statement returns. With XLITE_FORWARD_THREAD
# the caller stream runs hundreds of tasks deep (the ~1k-task per-unit launch
# bursts), so the record can still be device-pending when the interpreter
# finalizes the object and aclrtDestroyEvent lands. Destroying a pending event
# corrupts CANN's event state machine: the record completes with nowhere to
# land and the queued wait polls a dead RECORDING state forever — the engram
# offload stream wedged at EVENT_WAIT while its record had already completed
# on the caller stream (runs 9c/9d/9g), and every rank then froze behind the
# engram join. Without the forward thread (the aclgraph regime) the enqueueing
# thread and the device stay in near lockstep, records complete within the
# statement's lifetime, and the destroy is harmless — which is why the plain
# upstream glue never wedges there. CUDA's cudaEventDestroy defers destruction
# until the record completes; this driver does not, so destruction is gated
# from our side.
#
# Patching ``torch.npu.Event.__del__`` makes destruction safe process-wide in
# the xlite worker: an event that dies while its record is pending (or whose
# status cannot be confirmed) is resurrected into a graveyard and released by
# ``_sweep_deferred_events()`` only after the device reports it complete for
# ``_EVENT_GRACE_SWEEPS`` consecutive sweeps. The grace window also keeps a
# destroy from landing inside a graph capture/replay window shortly after an
# event died (run-9e broke subsequent kernel launches that way). Steady-state
# retention is a handful of small handles per step; events that never complete
# (a wedged stream) live to process exit. The graveyard is only touched by
# finalizers (whichever thread drops the last reference — the forward thread
# or the main thread) and by the per-step sweep; all operations are single
# GIL-atomic list mutations.
#
# TODO(CANN): aclrtDestroyEvent on a device-pending event corrupts the event
# state machine instead of deferring destruction like CUDA does. Remove this
# patch once the driver defers the free or returns an error instead.
_EVENT_GRAVEYARD: list[list] = []
_EVENT_GRACE_SWEEPS = 8
_safe_event_destruction_armed = False


def _sweep_deferred_events() -> None:
    """Release deferred NPU events the device has fully completed.

    Called once per forward step from ``DeepseekV4XliteModel._before_forward``.
    An entry is ``[event, consecutive_complete_sweeps]`` and is dropped (letting
    the event finally die) only when the record is complete and the grace
    window elapsed, so no destroy can land on a pending record or inside a
    capture window that used the event one step ago.
    """
    if not _EVENT_GRAVEYARD:
        return
    alive: list[list] = []
    for entry in _EVENT_GRAVEYARD:
        try:
            done = entry[0].query() is True
        except Exception:  # query may fail late in teardown; keep deferred
            done = False
        entry[1] = entry[1] + 1 if done else 0
        if entry[1] < _EVENT_GRACE_SWEEPS:
            alive.append(entry)
        # else: grace elapsed — drop the reference; the event is destroyed now.
    _EVENT_GRAVEYARD[:] = alive


def _safe_event_del(self) -> None:
    """``torch.npu.Event`` destructor that defers unsafe destroys."""
    try:
        done = self.query() is True
    except Exception:  # unrecorded or teardown-time events: stay deferred
        done = False
    if not done:
        try:
            _EVENT_GRAVEYARD.append([self, 0])  # resurrect: defer destruction
        except Exception:
            pass  # interpreter teardown — nothing left to defer into
    # done: complete at death — destroy immediately (upstream semantics).


def _install_safe_event_destruction() -> None:
    global _safe_event_destruction_armed
    if _safe_event_destruction_armed:
        return
    _safe_event_destruction_armed = True
    torch.npu.Event.__del__ = _safe_event_del  # type: ignore[method-assign]
    logger.info_once("xlite: safe NPU event destruction armed (defer destroy while record device-pending)")


_architecture_strategy_map: dict[str, type[XliteModelBase]] = {}
"""Mapping from model architecture names in `config.json` to their corresponding xlite adapter classes."""


def _v4_compress_ratios(hf_config: PretrainedConfig, n_layers: int) -> list[int]:
    """Per-layer compressor ratios for the V4/V4.1 CXA adapters.

    transformers migrates the legacy ``compress_ratios`` into ``layer_types`` +
    ``compress_rates`` (``sliding_attention`` = no compressor, ratio 0); vLLM's
    flat ``DeepseekV41Config`` keeps the legacy list as a plain attribute. Both
    paths trim to ``n_layers`` (a trailing MTP-draft entry is dropped).
    """
    layer_types = getattr(hf_config, "layer_types", None)
    if layer_types:
        rates = getattr(hf_config, "compress_rates", None) or {}
        return [int(rates.get(t, 0)) for t in layer_types][:n_layers]
    return [int(r) for r in getattr(hf_config, "compress_ratios", None) or []][:n_layers]


def _v4_n_hash_layers(hf_config: PretrainedConfig, default: int) -> int:
    """Hash-MoE layer count for the V4/V4.1 adapters (drives ``gate_bias``/``tid2eid``).

    transformers migrates ``num_hash_layers`` into ``mlp_layer_types`` (first-n
    ``hash_moe``); V4.1's flat config keeps the plain attribute. ``default``
    applies when neither is present (3 for V4, 0 for V4.1 — topk everywhere).
    """
    mlp_layer_types = getattr(hf_config, "mlp_layer_types", None)
    if mlp_layer_types:
        return sum(1 for t in mlp_layer_types if t == "hash_moe")
    return int(getattr(hf_config, "num_hash_layers", default))


@triton.jit
def _flatten_swa_slots_kernel(sm_ptr, out_ptr, sm_stride, n, bs, BLOCK: tl.constexpr):
    """swa slot flattening: ``out[i] = bidx >= 0 ? bidx*bs + boff : bidx``.

    ``sm`` is the [n, 2] (block, offset) slot-mapping buffer with ``sm_stride``
    its row stride (columns unit-strided; contiguity checked by the caller).
    One launch replaces the per-buffer aclnn GeScalar/Muls/Add/SWhere chain.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    bidx = tl.load(sm_ptr + offs * sm_stride, mask=mask, other=0)
    boff = tl.load(sm_ptr + offs * sm_stride + 1, mask=mask, other=0)
    slot = tl.where(bidx >= 0, bidx * bs + boff, bidx)
    tl.store(out_ptr + offs, slot.to(out_ptr.dtype.element_ty), mask=mask)


_SWA_FLAT_CAP = 16
"""Max swa slot buffers per batched flatten launch; beyond the cap the batcher
takes the per-buffer path."""

_SWA_FLAT_ARENA_RING = 3
"""Flattened-slot arena generations. With the host pipeline building ahead of
the device, generation ``g`` is read by forward ``g`` and only rewritten by
build ``g + ring``; that build's host turn cannot start before forward ``g``
completed (its gate waits on the next unit's enqueue, which waits on the
post-forward chain). ``ring`` must stay >= the engine's async_scheduling_depth
(batches in flight) + 1; raise it together with that depth."""

_SWA_FLAT_BLOCK = 1024
"""Rows per program in the batched swa flatten kernel."""


@triton.jit
def _flatten_swa_slots_batched_kernel(
    dst_ptr, meta_ptr,
    src0, src1, src2, src3, src4, src5, src6, src7,
    src8, src9, src10, src11, src12, src13, src14, src15,
    N_CAP: tl.constexpr, BLOCK: tl.constexpr,
):
    """One launch flattens every registered [n, 2] swa slot buffer into the arena.

    ``meta`` rows are (dst_offset, n, swa_bs) per buffer; slots beyond the live
    count carry n == 0 so their iteration is fully masked (their ``src_i`` is a
    valid dummy the masked loads never touch). grid = (cdiv(max_n, BLOCK),);
    per buffer the semantics match :func:`_flatten_swa_slots_kernel` on a
    contiguous [n, 2] input.
    """
    # ``i`` is a constexpr inside static_range, so the tuple index below is
    # resolved at trace time and binds the pointer exactly like an unrolled
    # if-chain would, without spelling one out.
    _srcs = (src0, src1, src2, src3, src4, src5, src6, src7,
             src8, src9, src10, src11, src12, src13, src14, src15)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    for i in tl.static_range(N_CAP):
        off = tl.load(meta_ptr + i * 3 + 0)
        n = tl.load(meta_ptr + i * 3 + 1)
        bs = tl.load(meta_ptr + i * 3 + 2)
        mask = offs < n
        src_ptr = _srcs[i]
        bidx = tl.load(src_ptr + offs * 2, mask=mask, other=0)
        boff = tl.load(src_ptr + offs * 2 + 1, mask=mask, other=0)
        slot = tl.where(bidx >= 0, bidx * bs + boff, bidx)
        tl.store(dst_ptr + off + offs, slot.to(dst_ptr.dtype.element_ty), mask=mask)


class _SwaSlotBatcher:
    """Per-step swa slot flattener issuing ONE batched launch in ``flush`` (12-28).

    Replaces the former per-buffer closure of :meth:`_make_swa_sm_flattener`:
    the row walk registers each first-touch swa slot buffer and hands out an
    arena view immediately; ``flush`` (run once the row expansion is complete)
    issues a single kernel flattening every registered buffer into the
    generation-ringed arena. The per-step memo semantics are unchanged — keyed
    on buffer identity ``(data_ptr, numel, block_size)`` and rebuilt every
    step, because vllm rewrites the slot-mapping inputs in place.

    The arena ring is the correctness anchor for the leading host pipeline:
    generation ``g`` is read by forward ``g`` on the device and only rewritten
    by build ``g + ring``; that build's host turn cannot start before forward
    ``g`` completed (its gate waits on the next unit's enqueue, which waits on
    the post-forward chain). ``ring`` must stay >= the engine's
    ``async_scheduling_depth`` (batches in flight) + 1; raise it together with
    that depth.

    Buffers missing the batched path's preconditions (int32, contiguous,
    non-empty, under the cap, arena capacity) flatten per-buffer exactly as
    before, so any unexpected surface degrades to the per-buffer behavior
    instead of failing the build. Instance lifetime is one build (created and
    dropped per step); the arena ring and its size bookkeeping live on the
    model for the process lifetime.
    """

    def __init__(self, model: "DeepseekV4XliteModel", num_actual_tokens: int) -> None:
        self._model = model
        self._num_actual_tokens = num_actual_tokens
        self._fallback = model._cxa_sm_fallback(num_actual_tokens)
        self._default_bs = model._cxa_block_sizes[4]
        self._cache: dict[Any, torch.Tensor] = {}
        # (src buffer, swa_bs, arena offset, rows) per registered buffer
        self._pending: list[tuple[torch.Tensor, int, int, int]] = []
        self._total = 0
        gen = (getattr(model, "_cxa_swa_flat_gen", -1) + 1) % _SWA_FLAT_ARENA_RING
        model._cxa_swa_flat_gen = gen
        self._gen = gen
        arenas = getattr(model, "_cxa_swa_arenas", None)
        if arenas is None:
            arenas = model._cxa_swa_arenas = [None] * _SWA_FLAT_ARENA_RING
        need = getattr(model, "_cxa_swa_arena_need", 0)
        cur = arenas[gen]
        if need and (cur is None or cur.numel() < need):
            arenas[gen] = torch.empty(need, dtype=torch.int32, device=model.device)
        self._arena: torch.Tensor | None = arenas[gen]

    def __call__(self, req: Any) -> torch.Tensor:
        sm = req.slot_mapping
        if sm is None:
            return self._fallback
        swa_bs = self._default_bs
        if sm.ndim == 2:
            swa_bs = int(getattr(req, "storage_block_size", 0) or self._default_bs)
        key = (sm.data_ptr(), sm.numel(), swa_bs)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if sm.ndim != 2:
            out = sm.reshape(-1)[: self._num_actual_tokens]
            self._cache[key] = out
            return out
        if (
            sm.numel() == 0
            or sm.dtype is not torch.int32
            or not sm.is_contiguous()
            or len(self._pending) >= _SWA_FLAT_CAP
        ):
            # Off the batched path: per-buffer launch, unchanged from 12-17.
            out = self._model._flatten_swa_slots(sm, swa_bs)[: self._num_actual_tokens]
            self._cache[key] = out
            return out
        n = sm.shape[0]
        if self._arena is None:
            # First batched buffer this generation: size for the steady buffer
            # set (rows are near-uniform across buffers); a real overflow takes
            # the per-buffer path and records the requirement so the next build
            # reusing this generation allocates it.
            guess = max(n * _SWA_FLAT_CAP, 65536)
            self._arena = self._model._cxa_swa_arenas[self._gen] = torch.empty(
                guess, dtype=torch.int32, device=self._model.device
            )
        if self._total + n > self._arena.numel():
            # Cannot grow mid-step: handed-out views pin this generation's
            # tensor. Per-buffer path now, bigger arena next generation.
            need = max(getattr(self._model, "_cxa_swa_arena_need", 0), self._total + n)
            self._model._cxa_swa_arena_need = need
            out = self._model._flatten_swa_slots(sm, swa_bs)[: self._num_actual_tokens]
            self._cache[key] = out
            return out
        dst_off = self._total
        self._total += n
        self._pending.append((sm, swa_bs, dst_off, n))
        out = self._arena[dst_off:dst_off + n][: self._num_actual_tokens]
        self._cache[key] = out
        return out

    def flush(self) -> None:
        """Issue the single batched flatten launch for everything registered."""
        pending = self._pending
        if not pending or self._arena is None:
            return
        self._pending = []
        model = self._model
        cnt = len(pending)
        max_n = max(entry[3] for entry in pending)
        table_cpu = torch.zeros((_SWA_FLAT_CAP, 3), dtype=torch.int32)
        for i, (sm, swa_bs, off, n) in enumerate(pending):
            table_cpu[i, 0] = off
            table_cpu[i, 1] = n
            table_cpu[i, 2] = swa_bs
        table = async_tensor_h2d(table_cpu.numpy(), device=model.device, dtype=torch.int32)
        srcs = [entry[0] for entry in pending]
        srcs += [self._arena] * (_SWA_FLAT_CAP - cnt)
        _flatten_swa_slots_batched_kernel[(triton.cdiv(max_n, _SWA_FLAT_BLOCK),)](
            self._arena, table, *srcs, N_CAP=_SWA_FLAT_CAP, BLOCK=_SWA_FLAT_BLOCK,
        )


@triton.jit
def _cxa_step_meta_kernel(
    lens_ptr, seq_ptr, pos_ptr,
    out_cached_ptr, out_cu_ptr, out_pos_ptr,
    num_reqs, n_pos,
    BLOCK: tl.constexpr,
):
    """One launch for the per-step small-tensor chains of the CXA metadata build.

    Program 0 (req domain): ``cached_lens[i] = max(seq_lens[i] - lens[i], 0)``
    (the first query token's absolute position — the pos kernel writes
    ``positions[qsl[b]] = num_computed[b]`` and ``seq_lens[b] = computed + lens[b]``
    from the same source, so the subtraction is exact; the unified native path
    uses the same formula) and the 0-prefixed ``cu_seqlens = cumsum(lens)``
    (slot [0] stays 0 — the persistent buffer is never written there).
    Programs 1..N (token domain): ``positions_i32 = int32(positions[:n_pos])``.
    Replaces the clamp+cast+gather / cumsum / flat-cast aclnn chains (~8 launches).
    """
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK)
        rmask = offs < num_reqs
        lens = tl.load(lens_ptr + offs, mask=rmask, other=0)
        cu = tl.cumsum(lens, 0)
        tl.store(out_cu_ptr + 1 + offs, cu.to(out_cu_ptr.dtype.element_ty), mask=rmask)
        seq = tl.load(seq_ptr + offs, mask=rmask, other=0)
        cached = tl.maximum(seq - lens, 0)
        tl.store(out_cached_ptr + offs, cached.to(out_cached_ptr.dtype.element_ty), mask=rmask)
    else:
        offs = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pos
        p = tl.load(pos_ptr + offs, mask=mask, other=0)
        tl.store(out_pos_ptr + offs, p.to(out_pos_ptr.dtype.element_ty), mask=mask)


class XliteModelBase(ABC):
    """Base adapter for converting vLLM models into xlite runtime models.

    Subclasses are responsible for mapping architecture-specific configuration and weights into the `xlite._C.Model`
    interface.

    Attributes:
        npu_runner (XliteModelRunner): The NPU model runner instance.
        npu_runnable (nn.Module): The original runnable model used by vLLM-ascend. Used as the source of truth for
            weight extraction for xlite model construction.
        vllm_config (VllmConfig): The configuration object provided by vLLM. Used to build xlite configuration at
            runtime.
        device (torch.device): The device on which the model is loaded. Typically an Ascend NPU device.
        dtype (torch.dtype): The data type used for model weights and computations. Derived from `vllm_config`.
        rotary_embed (AscendRotaryEmbedding | None): The rotary embedding module extracted from the NPU runnable model.
        xlite_config (XModelConfig): Native xlite configuration object populated by subclasses.
        xlite_model (XModel): Native xlite model container populated by subclasses.
        rope_cossin_cache (torch.Tensor): Precomputed RoPE frequency cache tensor for rotary positional embeddings.
    """

    _supported_architectures: Sequence[str] | str
    """The list of model architecture names (from HuggingFace `config.json` "architectures" field) supported by this
    adapter. Used for automatic adapter selection and registration."""
    _nope_architectures: Sequence[str] | str = ()
    """Architectures (subset of :attr:`_supported_architectures`) that legitimately lack a rotary embedding
    (NoPE, e.g. Glm5Next): :meth:`_get_rope` warns instead of raising for them when ``raises`` is left unset."""
    _decoder_layer_mlp_module: str = "mlp"
    """The module name used to identify MLP modules (including MoE) in the decoder layers (nn.Module) of the runnable
    model: e.g., in `Glm4MoeForCausalLM`, the MLP modules need to be accessed via `.model.layers[i].mlp`, thus `mlp`."""
    _structured_kv_cache: bool = False
    """Whether this adapter consumes structured per-layer KV cache views."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Automatically register subclasses in the architecture strategy map."""
        arcs = getattr(cls, "_supported_architectures", None)
        if arcs is None:
            raise ValueError(f"XliteModel subclass {cls.__name__} must define _supported_architectures attribute.")
        for arc in as_str_tuple(arcs):
            if arc in _architecture_strategy_map:
                raise ValueError(f"Duplicate xlite adapter for architecture {arc}: {_architecture_strategy_map[arc]}")
            _architecture_strategy_map[arc] = cls
        super().__init_subclass__(**kwargs)

    def __init__(self, npu_runner: XliteModelRunner, vllm_config: VllmConfig) -> None:
        """Initialize the xlite model adapter.

        Args:
            npu_runner (XliteModelRunner): The NPU model runner instance.
            vllm_config (VllmConfig): Runtime configuration used for model setup.

        Notes:
            The constructor stores the runnable model and vLLM config, and prepares empty xlite configuration and model
            containers for subclass-specific population.
        """
        self.npu_runner: XliteModelRunner = npu_runner
        self.npu_runnable: nn.Module = npu_runner.fallback_model
        self.vllm_config = vllm_config
        self.device = self.npu_runner.device
        self.dtype = vllm_config.model_config.dtype
        # full mode: xlite handle all mixed and decode batches; otherwise, xlite only handle decode batches (roughly)
        self.full_mode: bool = get_ascend_config().xlite_graph_config.full_mode
        self.rotary_embed: AscendRotaryEmbedding | None = self._get_rope()

        self.xlite_config = XModelConfig()
        self.xlite_model = XModel()
        self._deq_replay: dict[int | Literal[""], list[DeqReplay]] = {}
        self._build_model_config()
        self._build_model()
        self.xlite_model.init(self.xlite_config, torch.distributed.get_rank())
        self.rope_cossin_cache = self._precompute_rope_cache()

        if torch.distributed.get_rank() == 0:
            logger.info_once("xlite: built model config: %s", self.xlite_config)
            logger.info_once("xlite: built model weights: %s", self.xlite_model)

    def __del__(self) -> None:
        self.npu_runner = None  # type: ignore[assignment]
        self.npu_runnable = None  # type: ignore[assignment]

    def _before_forward(
        self, rt: Runtime, num_tokens: int
    ) -> tuple[list[torch.Tensor], torch.Tensor] | None:  # noqa: B027 (intentional no-op default)
        """Adapter hook run just before ``forward_v2``; default no-op.

        Adapters with per-request device inputs (V4.1 engram gate) override it and
        return ``(engram_rows, engram_mask)`` for the caller to pass into
        ``forward_v2``; ``None`` submits the task without those inputs.
        """

    def _build_attn_meta(
        self, attn_metadata: Any, positions: torch.Tensor, num_tokens: int, common: Any,
        is_dummy: bool = False,
    ) -> AttnMetaV2 | None:
        """Build this adapter's attention metadata for the device-tensor forward.

        The default returns ``None``: the wrapper then falls through to its unified
        common-based assembly. Adapters whose per-layer geometry lives beyond that
        assembly (CXA: per-layer per-plane block tables in the DSA metadata dict)
        override this. ``num_tokens`` is the DP-padded token budget.

        ``attn_metadata`` is vllm's DSA metadata, which may be a list under some
        DP/graph configurations; overrides unwrap it inline. ``is_dummy`` marks a
        DP dummy batch: overrides that support it build real-scale metadata and
        then truncate the token accounting to 1 request / 1 token (see the
        DeepSeek-V4 family skeleton); unsupported overrides return ``None`` so the
        wrapper falls through to its unified dummy assembly.
        """
        return None

    @abstractmethod
    def extract_kv_cache(self, kv_caches: XliteLayerCaches, /) -> list[tuple[torch.Tensor, ...]]:
        """Extract xlite-compatible KV cache from the runner's per-layer cache groups.

        The runner hands every adapter the same ``layer -> name -> view`` groups with draft,
        hidden-state, and shared-alias entries already dropped, so each layer binds exactly its
        own views - never by list position.

        Args:
            kv_caches: Per-layer cache views keyed by layer index, then cache name.

        Returns:
            list[tuple[torch.Tensor, ...]]: The KV cache in the format expected by xlite model implementations.
        """

    @abstractmethod
    def _build_model_config(self) -> None:
        """Build architecture-specific xlite model configuration.

        This method extracts necessary configuration attributes from the vLLM config (e.g., HuggingFace metadata) and
        populates an xlite :class:`ModelConfig` object.

        Returns:
            None: `self` attribute :attr:`xlite_config` is updated in-place.
        """

    @abstractmethod
    def _build_model(self) -> None:
        """Build architecture-specific xlite model weights.

        This method traverses the runnable model's parameters and maps them into the xlite :class:`Model` interface
        according to the architecture's specific structure.

        Returns:
            None: `self` attribute :attr:`xlite_model` is updated in-place.

        Notes:
            :meth:`_build_model_config` should be called prior to this method to ensure the xlite configuration is
            populated before weight mapping.
        """

    def _get_layers_and_model_prefix(self) -> tuple[Sequence[nn.Module], str]:
        """Extract transformer layers and parameter prefix from runnable.

        Returns:
            tuple[Sequence[nn.Module], str]: A pair of `(layers, model_prefix)` for model traversal.
        """
        if hasattr(self.npu_runnable, "language_model"):
            layers = cast(
                Sequence[nn.Module], get_dotted_attr(self.npu_runnable.language_model, "model.layers", default=[])
            )
            prefix = "language_model."
        else:
            layers = cast(Sequence[nn.Module], get_dotted_attr(self.npu_runnable, "model.layers", default=[]))
            prefix = ""
        return layers, prefix

    def _get_rope(
        self,
        start: int | None = None,
        stop: int | None = None,
        /,
        *,
        raises: bool | None = None,
    ) -> AscendRotaryEmbedding | None:
        """Find the rotary embedding module, screening ``layers[start:stop]`` in order (slice semantics, no step).

        Args:
            start (int | None, positional-only, default=None): First layer to screen; negative counts from the end.
            stop (int | None, positional-only, default=None): One past the last layer to screen; negative counts
                from the end.
            raises (bool | None, keyword-only, default=None): Whether to raise when no screened layer carries a
                rotary embedding; ``None`` (default) raises unless the served architecture is declared in
                :attr:`_nope_architectures` (NoPE), in which case it warns.

        Returns:
            AscendRotaryEmbedding | None: The first rotary embedding module found in screening order, or None when
                no raise is requested and nothing was found.
        """
        if raises is None:
            raises = self.vllm_config.model_config.architectures[0] not in as_str_tuple(self._nope_architectures)
        layers, _ = self._get_layers_and_model_prefix()
        screened = range(len(layers))[start:stop]
        for layer_idx in screened:
            if (rotary_embed := get_dotted_attr(layers[layer_idx], "self_attn.rotary_emb")) is not None:
                _rope_repr = re.sub(r"\s+", " ", repr(rotary_embed).replace("\n", "").strip())
                logger.info_once("xlite: found RoPE module `%s` in layer %d.", _rope_repr, layer_idx)
                return rotary_embed
        if raises:
            raise ValueError(f"xlite: no RoPE module found in layers {screened.start}:{screened.stop}.")
        logger.warning_once("xlite: NoPE enabled: no RoPE module found in layers %d:%d.", screened.start, screened.stop)
        return None

    def _precompute_rope_cache(self) -> torch.Tensor:
        """Precomputes frequency-based complex exponential values for rotary positional embeddings (RoPE).

        This method generates the RoPE frequency cache (cosine and sine values) required by the xlite attention
        implementation. The cache should be precomputed on the NPU device to avoid unnecessary host-device transfers
        during inference.

        Returns:
            torch.Tensor: The precomputed RoPE frequency cache tensor ready for use in xlite attention computations.

        Notes:
            :meth:`_build_model_config` should be called prior to this method.
        """
        if not self.rotary_embed:
            return torch.empty(2, dtype=torch.float32, device=self.device)
        cossin_cache: torch.Tensor | None = getattr(self.rotary_embed, "cossin_cache", None)
        if not isinstance(cossin_cache, torch.Tensor):
            cossin_cache = self.rotary_embed._compute_cos_sin_cache()
        return cossin_cache.to(dtype=torch.float32, device=self.device)

    def _xlite_eplb_refresh(self, layer_idx: int | Literal[""] | None = None) -> None:
        """Replay recorded deq packs after EPLB migrated their sources; ``None`` replays all layers."""
        WeightUtils.replay(self._deq_replay, layer=layer_idx)

    @property
    def hf_text_config(self) -> PretrainedConfig:
        """Convenience property to access HuggingFace text configuration from vLLM config.

        Returns:
            PretrainedConfig: The HuggingFace text configuration object extracted from vLLM config.
        """
        hf_config = self.vllm_config.model_config.hf_text_config
        return cast(PretrainedConfig, getattr(hf_config, "text_config", hf_config))

    @property
    def hf_vision_config(self) -> PretrainedConfig | None:
        """Convenience property to access HuggingFace vision configuration from vLLM config, if exists.

        Returns:
            PretrainedConfig | None: The HuggingFace vision configuration object extracted from vLLM config, or None if
                not present.
        """
        return getattr(self.vllm_config.model_config.hf_config, "vision_config", None)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        """Resolve the main full-attention group id and extra family group ids (default: group 0)."""
        return 0, []


class StandardXliteModel(XliteModelBase):
    """xlite adapter base for standard architectures.

    This is the *de facto* base adapter for all xlite-supported architectures. Configurations for various model types,
    dense and MoE, are included.

    Subclasses of :class:`XliteModelBase`, i.e., xlite model adapters, should inherit from :class:`StandardXliteModel`,
    unless there is a major divergence.

    **Developer Guide**: The :class:`StandardXliteModel` class is the library base for xlite adapters: weight binding
    is split into per-slot-family methods (``_bind_embed_norm_head``/``_bind_layer_norms``/``_bind_mha_attn``/
    ``_bind_dense_mlp``/``_bind_moe_common``/``_bind_quant_scales``), and :meth:`_build_model` is the template that
    calls them. Adapters with a different layer mix (e.g. hybrid KDA) pair :class:`HybridXliteBase` with the closest
    regular base and override only the per-family hooks. For :meth:`_build_model_config`, override it in the subclass
    only if the architecture has unique configuration needs.
    """

    _supported_architectures: Sequence[str] | str = [
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3VLForConditionalGeneration",
    ]

    _shared_experts_module: str = "shared_experts"
    """Module name of the shared-expert MLP inside the decoder-layer MLP."""
    _quant_attn_probe_slot: str = "mha_qkv"
    """Slot probed for the quantized full-attention weight layout (MLA adapters probe mla_qkv_a)."""
    _re_name_tails: Sequence[str] | str = ("_fp32_list", "_list", "")
    """Routed-expert name tails in first-hit order (the migrated ``*_list`` clones win); a bare ``str`` is one tail."""

    def _re_names(self, attr: str, tails: Sequence[str] | str | None = None) -> tuple[str, ...]:
        """Routed-expert weight-name candidates: ``attr`` under the routed-experts prefix, one per tail."""
        if tails is None:
            tails = self._re_name_tails
        if isinstance(tails, str):
            tails = (tails,)
        re_prefix = f"{self._decoder_layer_mlp_module}.experts.routed_experts"
        return tuple(f"{re_prefix}.{attr}{tail}" for tail in tails)

    def _build_model_config(self) -> None:
        xlite_config, vllm_config, hf_config = self.xlite_config, self.vllm_config, self.hf_text_config

        xlite_config.vocab_size = hf_config.vocab_size
        xlite_config.hidden_size = hf_config.hidden_size
        xlite_config.n_layers = hf_config.num_hidden_layers
        xlite_config.n_heads = hf_config.num_attention_heads
        xlite_config.n_kv_heads = hf_config.num_key_value_heads
        if hasattr(hf_config, "head_dim"):
            xlite_config.head_dim = hf_config.head_dim
        else:
            xlite_config.head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        xlite_config.rope_head_dim = self.rotary_embed.rotary_dim if self.rotary_embed else xlite_config.head_dim
        xlite_config.norm_eps = hf_config.rms_norm_eps
        if hasattr(hf_config, "rope_theta"):
            xlite_config.rope_theta = hf_config.rope_theta
        else:
            xlite_config.rope_theta = getattr(hf_config, "rope_parameters", {}).get("rope_theta", 10000.0)
        # head_dim is meaningless for latent-attention configs (the adapter declares None);
        # those adapters set head_dim/softmax_scale themselves.
        if xlite_config.head_dim:
            xlite_config.softmax_scale = xlite_config.head_dim**-0.5
        xlite_config.n_dense_layers = hf_config.num_hidden_layers
        xlite_config.intermediate_size = hf_config.intermediate_size
        xlite_config.def_tp_size = tp_size = get_tensor_model_parallel_world_size()
        xlite_config.def_dp_size = vllm_config.parallel_config.data_parallel_size
        try:
            ep_word_size = get_ep_group().world_size
            xlite_config.moe_ep_size = ep_word_size if vllm_config.parallel_config.enable_expert_parallel else 1
            xlite_config.moe_tp_size = 1 if vllm_config.parallel_config.enable_expert_parallel else ep_word_size
        except AssertionError:
            xlite_config.moe_ep_size, xlite_config.moe_tp_size = 1, 1
        xlite_config.experts_weight_transpose = True

        xlite_config.attn_type = AttnMHA
        xlite_config.scoring_func = ScoringFuncSoftmax
        xlite_config.weight_nz = get_ascend_config().weight_nz_mode == 2
        xlite_config.max_seq_len = vllm_config.model_config.max_model_len
        xlite_config.block_size = vllm_config.cache_config.block_size

        # configure runtime token budgets between xlite full/decode-only modes with respect to speculative decoding
        # NOTE: for profiling runs (e.g., graph capturing), the following configurations might need further adjustments
        scheduler_config, spec_config = vllm_config.scheduler_config, vllm_config.speculative_config
        max_num_active_seqs = getattr(scheduler_config, "max_num_active_seqs", None) or scheduler_config.max_num_seqs
        xlite_config.max_batch_size = vllm_config.scheduler_config.max_num_seqs
        xlite_config.num_spec_tokens = num_spec_tokens = spec_config.num_speculative_tokens if spec_config else 0
        draft_slots = spec_config.max_num_new_slots_for_drafting if spec_config else 0
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        max_num_scheduled_tokens = scheduler_config.max_num_scheduled_tokens or max_num_batched_tokens
        max_num_scheduled_tokens = min(max_num_scheduled_tokens, max_num_batched_tokens)
        if get_ascend_config().xlite_graph_config.full_mode:
            max_m = max_num_batched_tokens  # all request must confine to this budget per forward pass
        else:
            # xlite only handles decode batches - drafter's additional slots consume the same scheduler input budget
            max_m = max(
                min(n * (num_spec_tokens + 1), max_num_scheduled_tokens, max_num_batched_tokens - n * draft_slots)
                for n in range(1, max_num_active_seqs + 1)
            )
        xlite_config.max_m = (max_m + tp_size - 1) // tp_size * tp_size  # round up to nearest multiple of tp_size

        rope_parameters = getattr(hf_config, "rope_parameters", {})
        xlite_config.deepstack_num_level = len(getattr(self.hf_vision_config, "deepstack_visual_indexes", []))
        xlite_config.mrope_section = rope_parameters.get("mrope_section", [])
        xlite_config.mrope_interleaved = rope_parameters.get("mrope_interleaved", False)
        xlite_config.aux_layer_ids = self._resolve_aux_layer_ids()
        self.quantization = vllm_config.quant_config is not None

    def _build_model(self) -> None:
        layers, model_prefix = self._get_layers_and_model_prefix()
        self._bind_embed_norm_head(model_prefix)
        self._bind_layer_norms(layers)
        self._bind_mha_attn(layers)
        self._bind_dense_mlp(layers)
        self._bind_moe_common(layers)
        # Norm bias terms stay inline: only Standard-family architectures carry optional
        # layernorm biases, and the raises=True probe must not run for hybrid adapters.
        with self.xlite_model.condition(lambda tensors: not WeightUtils.all_tensors_zero(tensors)):
            xlite_model = self.xlite_model
            xlite_model.norm_bias = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.norm.bias", raises=True)
            xlite_model.attn_norm_bias = get_layer_weights(layers, "input_layernorm.bias")
            xlite_model.mlp_norm_bias = get_layer_weights(layers, "post_attention_layernorm.bias")
        if self.quantization:
            self._bind_quant_scales(layers)

    def _norm_fn(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Layer-norm transform hook (Gemma-style adapters return :meth:`_gemma_norm`)."""
        return None

    def _apply_norm(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply the adapter's layer-norm transform to one weight tensor."""
        norm_fn = self._norm_fn()
        return norm_fn(weight) if norm_fn is not None else weight

    def _bind_embed_norm_head(self, model_prefix: str) -> None:
        """Bind the token embedding, final RMSNorm and (tied or separate) lm_head."""
        xlite_model = self.xlite_model
        xlite_model.embed = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.embed_tokens.weight", raises=True)
        norm = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.norm.weight", raises=True)
        xlite_model.norm = self._apply_norm(norm)
        if self.vllm_config.model_config.hf_config.tie_word_embeddings:
            xlite_model.head = xlite_model.embed
        else:
            xlite_model.head = get_dotted_attr(self.npu_runnable, f"{model_prefix}lm_head.weight", raises=True)

    def _bind_layer_norms(self, layers: Sequence[nn.Module]) -> None:
        """Bind per-layer input/post-attention norms."""
        weight_cfg: WeightGetterConfig = {"post_fn": self._apply_norm}
        self.xlite_model.attn_norm = get_layer_weights(layers, "input_layernorm.weight", **weight_cfg)
        self.xlite_model.mlp_norm = get_layer_weights(layers, "post_attention_layernorm.weight", **weight_cfg)

    def _bind_dense_mlp(self, layers: Sequence[nn.Module]) -> None:
        """Bind the dense MLP slots (MoE layers carry no gate_up_proj and are skipped)."""
        mlp_prefix = self._decoder_layer_mlp_module
        self.init_matmul_weights(layers, "mlp_up_gate", f"{mlp_prefix}.gate_up_proj")
        self.init_matmul_weights(layers, "mlp_down", f"{mlp_prefix}.down_proj")

    def _bind_moe_common(self, layers: Sequence[nn.Module]) -> None:
        """Router gate and routed/shared expert slots shared by all MoE adapters."""
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        mlp_prefix = self._decoder_layer_mlp_module
        xlite_model.gate = get_layer_weights(layers, f"{mlp_prefix}.gate.weight")
        xlite_config.gate_captured = WeightUtils.probe_nz(xlite_model.gate)
        xlite_model.gate_bias = get_layer_weights(
            layers,
            f"{mlp_prefix}.gate.e_score_correction_bias",
            f"{mlp_prefix}.e_score_correction_bias",  # for MiniMax-2.x compatibility
            post_fn=lambda b: b.to(torch.float32),  # numerical stability in the xlite backend
        )
        se = f"{mlp_prefix}.{self._shared_experts_module}"
        self.init_matmul_weights(layers, "se_up_gate", f"{se}.gate_up_proj")
        self.init_matmul_weights(layers, "se_down", f"{se}.down_proj")
        # Shared-expert gating is a per-model module (absent in most Standard-family architectures);
        # missing modules filter out to an empty list.
        xlite_model.se_gate = get_layer_weights(layers, f"{mlp_prefix}.shared_expert_gate.weight")
        re_prefix = f"{mlp_prefix}.experts.routed_experts"
        re_kwargs: WeightGetterConfig = {"secondary_flattening": f"{re_prefix}.local_num_experts"}
        # EPLB migrates the per-expert `*_list` clones in place; int4 scales re-view int32 zero-copy.
        xlite_model.re_up_gate_scale_bias = get_layer_weights(layers, *self._re_names("w13_scale_bias"), **re_kwargs)
        xlite_model.re_down_scale_bias = get_layer_weights(layers, *self._re_names("w2_scale_bias"), **re_kwargs)
        is_int4_packed = bool(xlite_model.re_up_gate_scale_bias)
        re_kwargs["post_fn"] = lambda w: w.view(torch.int32) if is_int4_packed and w.dtype == torch.int8 else w
        xlite_model.re_up_gate = get_layer_weights(layers, *self._re_names("w13_weight"), **re_kwargs)
        xlite_model.re_down = get_layer_weights(layers, *self._re_names("w2_weight"), **re_kwargs)
        xlite_config.experts_weight_nz = WeightUtils.probe_nz(xlite_model.re_up_gate)
        self._bind_eplb(layers, re_prefix)

    def _bind_eplb(self, layers: Sequence[nn.Module], re_prefix: str) -> None:
        """Bind the upstream EPLB state (MRV2, ``--enable-eplb``) zero-copy across rebalances."""
        xlite_config, xlite_model = self.xlite_config, self.xlite_model
        # Dense-prefix archs (e.g. GLM) pad non-MoE layers with None; the sub-walks skip them.
        routed_layers = get_layer_attrs(layers, re_prefix, return_list=True, default=None)
        if not (moe_configs := get_layer_attrs(routed_layers, "moe_config")):
            return
        xlite_config.num_redundant_experts = (
            next(iter(moe_configs.values())).num_experts - next(iter(moe_configs.values())).num_logical_experts
        )
        states = get_layer_attrs(routed_layers, "router.eplb_state", return_list=True, default=None)
        tables = [t for s in states if s is not None and (t := s.expert_replica_routing_table) is not None]
        loads = [v for s in states if s is not None and (v := s.expert_load_view) is not None]
        flags = get_layer_attrs(states, "should_record_tensor")
        if not tables and not loads:
            return
        _contract = ("expert_replica_routing_table", "expert_load", "record_expert_load")
        if not all(hasattr(xlite_model, attr) for attr in _contract):
            raise ValueError("xlite: the linked xlite backend predates the EPLB binding contract")
        xlite_model.expert_replica_routing_table = tables
        xlite_model.expert_load = loads
        if flags:  # vLLM #37234: int8 re-views the shared bool byte storage zero-copy
            flag = flag.view(torch.int8) if (flag := next(iter(flags.values()))).dtype == torch.bool else flag
            xlite_model.record_expert_load = flag.reshape(1)
        logger.info_once("xlite: EPLB active (%d redundant experts)", xlite_config.num_redundant_experts)

    def _bind_expert_scales(self, layers: Sequence[nn.Module]) -> None:
        """Deq-scale tables for the routed experts, recorded per MoE layer for scoped replay."""
        re_prefix = f"{self._decoder_layer_mlp_module}.experts.routed_experts"
        # EPLB's commit path indexes model.moe_layers (MoE layers only); map walk positions onto it.
        moe_index = {
            global_layer_idx: moe_layer_idx
            for moe_layer_idx, global_layer_idx in enumerate(
                layer_idx for layer_idx, layer in enumerate(layers) if get_dotted_attr(layer, re_prefix) is not None
            )
        }

        def deq(scale: torch.Tensor, pos: int) -> torch.Tensor:
            return WeightUtils.deq_scale(scale, registry=self._deq_replay, layer=moe_index[pos])

        re_kwargs: WeightGetterConfig = {"secondary_flattening": f"{re_prefix}.local_num_experts", "post_layer_fn": deq}
        xlite_model = self.xlite_model
        xlite_model.re_up_gate_scale = get_layer_weights(layers, *self._re_names("w13_weight_scale"), **re_kwargs)
        xlite_model.re_down_scale = get_layer_weights(layers, *self._re_names("w2_weight_scale"), **re_kwargs)

    def _bind_quant_scales(self, layers: Sequence[nn.Module]) -> None:
        """Quant flags plus routed-expert deq-scale tables (quantized adapters)."""
        xlite_config = self.xlite_config
        xlite_config.quant_attn_weight_nz = WeightUtils.probe_nz(getattr(self.xlite_model, self._quant_attn_probe_slot))
        xlite_config.quant_attn_weight_transpose = True
        self._bind_expert_scales(layers)

    def _bind_mha_attn(
        self,
        layers: Sequence[nn.Module],
        /,
        *,
        mask: Sequence[bool] | None = None,
        row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Bind MHA/GQA attention slots: qkv(+bias), o_proj, and optional q/k norm.

        ``mask`` keeps every slot list index-aligned with the (hybrid) layer list; ``row_repack``
        repacks fused qkv rows to the C++ layout and is applied to the bias side tensors alike.
        """
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        self.init_matmul_weights(layers, "mha_qkv", "self_attn.qkv_proj", mask=mask, row_repack=row_repack)
        self.init_matmul_weights(layers, "attn_out", "self_attn.o_proj", mask=mask)
        # With a mask, list length no longer means "exists" — probe for real tensors.
        norm_kwargs: WeightGetterConfig = {"mask": mask, "post_fn": self._apply_norm}
        with xlite_model.condition(WeightUtils.has_real):
            xlite_model.mha_q_norm = get_layer_weights(layers, "self_attn.q_norm.weight", **norm_kwargs)
            xlite_model.mha_k_norm = get_layer_weights(layers, "self_attn.k_norm.weight", **norm_kwargs)
            xlite_config.qk_norm = WeightUtils.has_real(xlite_model.mha_q_norm, xlite_model.mha_k_norm)
        with xlite_model.condition(lambda tensors: not WeightUtils.all_tensors_zero(tensors)):
            xlite_model.mha_qkv_bias = get_layer_weights(
                layers, "self_attn.qkv_proj.bias", mask=mask, post_fn=row_repack
            )
            xlite_config.qkv_bias = WeightUtils.has_real(xlite_model.mha_qkv_bias)
            if xlite_config.qk_norm:
                xlite_model.mha_q_norm_bias = get_layer_weights(layers, "self_attn.q_norm.bias", mask=mask)
                xlite_model.mha_k_norm_bias = get_layer_weights(layers, "self_attn.k_norm.bias", mask=mask)

    def init_matmul_weights(
        self,
        layers: Sequence[nn.Module],
        xlite_prefix: str,
        model_prefix: str,
        *,
        mask: Sequence[bool] | None = None,
        row_window: tuple[int, int] | None = None,
        row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None,
        weight_dtype: torch.dtype | None = None,
        allow_quant: bool = True,
        quantized: bool | None = None,
    ) -> None:
        """Bind one matmul slot: main weight plus quant side tensors when the model is quantized."""
        quantized = self.quantization if quantized is None else quantized
        slot = MatmulSlot(
            xlite_prefix,
            model_prefix,
            row_window=row_window,
            row_repack=row_repack,
            weight_dtype=weight_dtype,
            allow_quant=allow_quant,
        )
        source = slot.source
        # Dense slots never migrate under EPLB — no replay registration.
        row_contract = partial(WeightUtils.slot_contract, slot)
        deq_contract = partial(WeightUtils.slot_contract, slot, deq=True)
        weights = get_layer_weights(layers, f"{source}.weight", mask=mask, post_fn=row_contract)
        setattr(self.xlite_model, slot.xlite, weights)
        if not quantized:
            return

        # Shared indexer layers hold dummies; static quant is `aclnn_input_scale_reciprocal` with a real entry.
        input_scale = get_layer_weights(layers, f"{source}.aclnn_input_scale_reciprocal", mask=mask)
        if not slot.allow_quant:
            scale_path = f"{source}.weight_scale"
            scales = (
                input_scale if WeightUtils.has_real(input_scale) else get_layer_weights(layers, scale_path, mask=mask)
            )
            if WeightUtils.has_real(scales):
                raise ValueError(
                    f"xlite: {source} is quantized in this checkpoint, but only native-dtype weights are supported"
                )
        static = WeightUtils.has_real(input_scale)
        if static:
            setattr(self.xlite_model, f"{slot.xlite}_input_scale", input_scale)
            weights = get_layer_weights(layers, f"{source}.aclnn_input_offset", mask=mask)
            setattr(self.xlite_model, f"{slot.xlite}_input_offset", weights)
            weights = get_layer_weights(layers, f"{source}.quant_bias", mask=mask, post_fn=row_contract)
            setattr(self.xlite_model, f"{slot.xlite}_quant_bias", weights)
        deq_source = f"{source}.deq_scale" if static else f"{source}.weight_scale"
        weights = get_layer_weights(layers, deq_source, mask=mask, post_fn=deq_contract)
        setattr(self.xlite_model, f"{slot.xlite}_deq_scale", weights)

    def _precompute_rope_cache(self) -> torch.Tensor:
        # TODO: remove the type conversion once `xlite` accepts and defaults the cache in FP32 format
        return super()._precompute_rope_cache().to(dtype=self.dtype, device=self.device)

    def extract_kv_cache(self, kv_caches: XliteLayerCaches, /) -> list[tuple[torch.Tensor, ...]]:
        result: list[tuple[torch.Tensor, ...]] = []
        for layer in range(self.xlite_config.n_layers):
            entries = kv_caches.get(layer, {})
            if len(entries) != 1:
                raise ValueError(
                    f"xlite: layer {layer} has {len(entries)} cache entries ({', '.join(entries)}), instead of one."
                )
            result.append(WeightUtils.as_tuple(*entries.values()))  # exactly one, checked above
        return result

    def _resolve_aux_layer_ids(self) -> list[int]:
        """EAGLE3 aux capture layers from the spec config (or the loaded model's default)."""
        spec_config = self.vllm_config.speculative_config
        if spec_config is None or not getattr(self.npu_runner, "use_aux_hidden_state_outputs", False):
            return []
        layers = get_eagle3_aux_layers_from_config(spec_config)
        if not layers:
            model = self.npu_runner.model
            get_default_layers = getattr(model, "get_eagle3_default_aux_hidden_state_layers", None)
            if not callable(get_default_layers) or not (layers := cast("Iterable[int]", get_default_layers())):
                raise RuntimeError(
                    f"{type(model).__name__} provides no aux hidden-state layers; set "
                    "eagle_aux_hidden_state_layer_ids in the speculative config."
                )
        return sorted(set(layers))  # must be ascending, deduplicated layer ids


class QwenMoeXliteModel(StandardXliteModel):
    """xlite adapter for Qwen MoE architectures."""

    _supported_architectures: Sequence[str] | str = ["Qwen3MoeForCausalLM", "Qwen3VLMoeForConditionalGeneration"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.n_dense_layers = 0
        xlite_config.n_routed_experts = hf_config.num_experts
        xlite_config.n_shared_experts = 0
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.norm_topk_prob = hf_config.norm_topk_prob


class Glm4MoeXliteModel(StandardXliteModel):
    """xlite adapter for GLM4 MoE architectures."""

    _supported_architectures: Sequence[str] | str = ["Glm4MoeForCausalLM"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
        xlite_config.n_routed_experts = hf_config.n_routed_experts
        xlite_config.n_shared_experts = hf_config.n_shared_experts
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.norm_topk_prob = hf_config.norm_topk_prob
        xlite_config.scoring_func = ScoringFuncSigmoid
        xlite_config.route_scale = hf_config.routed_scaling_factor


class HybridXliteBase(StandardXliteModel):
    """Base for hybrid KDA (linear attention) + full-attention adapters (Qwen3.5 / GLM5).

    Owns only the hybrid-attention differences: the KDA-vs-full layer split and the two
    per-family binding hooks, the KDA config, and the metadata/cache plumbing (AttnMetaV2
    family tables built from the runner's raw persistent block tables, plus the structured
    per-layer KV cache mapping). Common weight binding (embed/norm/head, layer norms, dense
    MLP, MoE, quant scales) comes from :class:`StandardXliteModel`.
    """

    _supported_architectures: Sequence[str] | str = []  # abstract base: not a concrete adapter
    _structured_kv_cache = True
    _kda_attn_module: str = "self_attn"
    """Module name of the KDA (linear-attention) module inside the decoder layer (`linear_attn` in Qwen3.5)."""
    _kda_layer_type: str = "linear_attention"
    """Decoder-layer marker classifying the KDA (linear-attention) family."""

    def _pin_cache_geometry(self, backends: list[type[AttentionBackend]]) -> int:
        """Pin kernel page geometry before Model.init() copies the config.

        ``cache_config.block_size`` is only final after the platform's
        update_block_size_for_backend(); executor init runs it, but its
        hybrid/dtype alignment phases may still move it past any earlier
        snapshot, so re-run it here and pick the kernel page every backend
        in ``backends`` supports as a factor of the manager page. Rounding
        max_seq_len up to whole manager pages keeps the native block-table
        rows page-complete; the planner then budgets the final page's unused
        columns while vLLM keeps its requested model-length limit.

        Returns:
            int: the kernel block size, so subclasses can assemble family
            ``block_sizes`` vectors with per-family entries.
        """
        from vllm.platforms import current_platform
        from vllm.utils.math_utils import cdiv
        from vllm.v1.worker.utils import select_common_block_size

        current_platform.update_block_size_for_backend(self.vllm_config)
        manager_block_size = self.vllm_config.cache_config.block_size
        kernel_block_size = select_common_block_size(manager_block_size, backends)
        self.xlite_config.block_size = kernel_block_size
        self.xlite_config.max_seq_len = cdiv(self.xlite_config.max_seq_len, manager_block_size) * manager_block_size
        return kernel_block_size

    # ---- model loading ---------------------------------------------------------------------

    def _init_hybrid_layers(self, layers: Sequence[nn.Module]) -> list[int]:
        """KDA layer indices: the runnable modules' ``layer_type`` when present on every layer,
        else the HF config's ``layer_types`` padded (e.g. the MTP tail layer) as full attention."""
        module_types = [getattr(layer, "layer_type", None) for layer in layers]
        if all(t is not None for t in module_types):
            types: Sequence[Any] = module_types
        else:
            # HF layer_types may carry extra MTP-tail entries; drop them.
            types = list(getattr(self.hf_text_config, "layer_types", []) or [])[: len(layers)]
            types += ["full_attention"] * (len(layers) - len(types))
        return [i for i, t in enumerate(types) if t == self._kda_layer_type]

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """Bind the KDA/linear-attention slots (``mask`` marks KDA layers)."""
        raise NotImplementedError

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """Bind the full-attention slots (``mask`` marks full-attention layers)."""
        raise NotImplementedError

    def _bind_shared_weights(self, layers: Sequence[nn.Module]) -> None:
        """Dense MLP, MoE common slots, then quant scales when quantized; extras via override."""
        self._bind_dense_mlp(layers)
        self._bind_moe_common(layers)
        if self.quantization:
            self._bind_quant_scales(layers)

    def _build_model(self) -> None:
        layers, model_prefix = self._get_layers_and_model_prefix()
        self._bind_embed_norm_head(model_prefix)
        self._bind_layer_norms(layers)
        self.kda_layers = self._init_hybrid_layers(layers)
        kda_set = set(self.kda_layers)
        self.full_attn_layers = [i for i in range(self.xlite_config.n_layers) if i not in kda_set]
        # C++ DeriveLayerTypes/_kv cache slots key off these per-layer lists.
        self.xlite_config.kda_layers = list(self.kda_layers)
        self.xlite_config.full_attn_layers = list(self.full_attn_layers)
        kda_mask = [i in kda_set for i in range(len(layers))]
        self._bind_kda_layer_weights(layers, mask=kda_mask)
        self._bind_full_layer_weights(layers, mask=[not m for m in kda_mask])
        self._bind_shared_weights(layers)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        """Resolve the main full-attention group id and extra Mamba/kpool family group ids."""
        groups = list(enumerate(kv_cache_groups))

        def is_mamba(group: Any) -> bool:
            specs = group.kv_cache_specs.values()
            return any(isinstance(spec, MambaSpec) for spec in specs)

        main_gid = next(
            (gid for gid, group in groups if not is_mamba(group)),
            groups[0][0] if groups else 0,
        )
        extra_gids = [gid for gid, group in groups if is_mamba(group)]
        return main_gid, extra_gids

    # ---- KV cache -----------------------------------------------------------------------

    @staticmethod
    def _expect_cache_shape(cache: torch.Tensor, tail: Sequence[int], name: str, layer: int) -> torch.Tensor:
        """Validate a runner cache view of shape ``[slots, *tail]``."""
        if cache.dim() != len(tail) + 1 or tuple(cache.shape[1:]) != tuple(tail):
            raise ValueError(
                f"xlite hybrid: layer {layer} {name} {tuple(cache.shape)} does not match [slots, {tuple(tail)}]"
            )
        return cache

    def _make_full_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """One full-attention layer's cache tuple; Glm5Next overrides for its sparse-MLA family."""
        return WeightUtils.as_tuple(entries[0])

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build the linear-attention (KDA/GDN) state tuple for one layer (adapter-specific)."""
        raise NotImplementedError

    def _validate_kda_pool(
        self, conv: torch.Tensor, ssm: torch.Tensor, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate the KDA pool pair against the native layer's declared state contract.

        The native layer (patched into Qwen3.5's GDN, native in GLM5's KDA) is the sole shape and
        dtype authority; its declared shapes already include the speculative lookahead (`num_spec`).
        GLM5's RecoverSSM keeps its correction/record buffers inside the layer (not in the KV
        cache), so the cache contract is exactly 2 states.
        """
        layers, _ = self._get_layers_and_model_prefix()
        attn = getattr(layers[layer], self._kda_attn_module)
        state_shapes = attn.get_state_shape()
        if len(state_shapes) != 2:
            raise ValueError(
                f"xlite hybrid: layer {layer} native KDA declares {len(state_shapes)} states "
                "(expected 2; RecoverSSM records must stay out of the KV cache)"
            )
        conv_shape, ssm_shape = state_shapes
        conv = self._expect_cache_shape(conv, tuple(conv_shape), "conv pool", layer)
        ssm = self._expect_cache_shape(ssm, tuple(ssm_shape), "ssm pool", layer)
        if conv.shape[0] != ssm.shape[0] or conv.shape[0] == 0:
            raise ValueError(f"xlite hybrid: layer {layer} conv/ssm slot counts differ or are empty")
        state_dtypes = attn.get_state_dtype()
        conv_dtype, ssm_dtype = state_dtypes[0], state_dtypes[1]
        if conv.dtype != conv_dtype:
            raise ValueError(f"xlite hybrid: layer {layer} conv pool must be {conv_dtype}, got {conv.dtype}")
        if ssm.dtype != ssm_dtype:
            raise ValueError(f"xlite hybrid: layer {layer} ssm pool must be {ssm_dtype}, got {ssm.dtype}")
        return conv, ssm

    def extract_kv_cache(self, kv_caches: XliteLayerCaches, /) -> list[tuple[torch.Tensor, ...]]:
        """Map the per-layer cache groups to per-layer family tuples.

        The runner's per-layer grouping keeps registration from swapping hybrid states across
        layer families.
        """
        result: list[tuple[torch.Tensor, ...]] = []
        for layer in range(self.xlite_config.n_layers):
            entries = list(kv_caches.get(layer, {}).values())
            if not entries:
                raise ValueError(f"xlite hybrid: no KV cache registered for layer {layer}")
            make = self._make_full_layer_cache if layer in self.full_attn_layers else self._make_kda_layer_cache
            result.append(make(layer, entries))
        return result


class Qwen35XliteModel(HybridXliteBase):
    """xlite adapter for Qwen3.5: hybrid GatedDeltaNet (KDA) linear attention + GQA full attention.

    Binds the vLLM-sharded weights to the xlite layouts: Gemma-style RMSNorm ``x * (1 + w)`` is
    converted to the standard ``x * w`` (:meth:`_gemma_norm`); the full-attention ``qkv_proj``
    rows ``[q|gate interleaved, k, v]`` are repacked to ``[Q|K|V|Gate]`` (``attn_output_gate``);
    the fused GDN ``in_proj_qkvz``/``in_proj_ba`` rows ``[q|k|v|z]``/``[b|a]`` are split into the
    C++ ``linear_in_proj_qkv/z/b/a`` slots.

    Metadata is assembled into :class:`AttnMetaV2` with ``block_tables = [main paged KV, mamba
    state indices]`` and a single main ``slot_mapping``.
    """

    # "Qwen3_5*ForConditionalGeneration": the open-weight checkpoints are the VLM-wrapped
    # architectures (text_config + vision tower); text layers resolve via the shared
    # language_model.* prefix path and the ViT stays on the native inputs_embeds route.
    _supported_architectures: Sequence[str] | str = [
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ]
    _shared_experts_module: str = "shared_expert"
    _kda_attn_module: str = "linear_attn"

    def _build_model_config(self) -> None:
        # Qwen3.5 MoE text configs carry only moe_intermediate_size (no dense FFN field); fill
        # the slot before the base builder reads it -- unused when first_k_dense_replace == 0,
        # i.e. every layer routes through the experts.
        if not hasattr(self.hf_text_config, "intermediate_size"):
            self.hf_text_config.intermediate_size = self.hf_text_config.moe_intermediate_size
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        if getattr(self.vllm_config.parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError("xlite qwen3.5: prefill context parallelism is not supported.")

        layers, _ = self._get_layers_and_model_prefix()
        if any(getattr(layer, "layer_scale", False) for layer in layers):
            raise NotImplementedError("xlite qwen3.5: layer_scale checkpoints are not supported.")
        full_attn = next(
            (layer.self_attn for layer in layers if getattr(layer, "layer_type", "") == "full_attention"), None
        )
        if full_attn is None:
            raise ValueError("xlite qwen3.5: no full-attention layer found in the runnable model.")

        # Hybrid dispatch (KDA linear attention + GQA full attention).
        xlite_config.attn_type = AttnHybridGdn
        xlite_config.full_attention_interval = getattr(hf_config, "full_attention_interval", 4)
        xlite_config.linear_num_k_heads = hf_config.linear_num_key_heads
        xlite_config.linear_num_v_heads = hf_config.linear_num_value_heads
        xlite_config.linear_key_head_dim = hf_config.linear_key_head_dim
        xlite_config.linear_value_head_dim = hf_config.linear_value_head_dim
        xlite_config.linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim
        # Derive from the native attention module instead of assuming every Qwen3.5 is gated.
        xlite_config.attn_output_gate = bool(getattr(full_attn, "attn_output_gate", True))
        # qk_norm / qkv_bias follow the actual weights, probed by _bind_mha_attn
        # (the vllm Qwen3Next qkv_proj is built with bias=False).
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

        xlite_config.block_sizes = [self._pin_cache_geometry([AscendAttentionBackend])]

        # MoE (Qwen3_5MoeForCausalLM only; the dense model keeps the Standard all-dense defaults).
        if getattr(hf_config, "num_experts", 0):
            xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
            xlite_config.n_routed_experts = hf_config.num_experts
            xlite_config.n_act_experts = hf_config.num_experts_per_tok
            xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
            xlite_config.norm_topk_prob = getattr(hf_config, "norm_topk_prob", True)
            xlite_config.scoring_func = ScoringFuncSoftmax
            xlite_config.route_scale = 1.0
            xlite_config.n_shared_experts = 1

    @staticmethod
    def _gemma_norm(weight: torch.Tensor) -> torch.Tensor:
        """Gemma RMSNorm ``x * (1 + w)`` -> standard RMSNorm ``x * w`` for the xlite kernels."""
        return (weight.float() + 1.0).to(weight.dtype).contiguous()

    def _norm_fn(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        # All Qwen3.5 RMSNorms are Gemma-style: convert x*(1+w) -> x*w.
        return self._gemma_norm

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """GQA weights: repack qkv_proj ``[q|gate interleaved, k, v]`` to ``[Q|K|V|Gate]``."""
        xlite_config = self.xlite_config
        full_attn = layers[self.full_attn_layers[0]].self_attn
        head_dim = getattr(full_attn, "head_dim", None) or xlite_config.head_dim
        assert head_dim is not None
        head_dim = int(head_dim)
        # Prefer the native module's TP-local kv size over re-deriving it from the HF config.
        kv_size = (
            int(getattr(full_attn, "kv_size", 0))
            or max(1, self.hf_text_config.num_key_value_heads // xlite_config.def_tp_size) * head_dim
        )

        def _repack_qkv(w: torch.Tensor) -> torch.Tensor:
            """Repack ``[q|gate interleaved, k, v]`` rows; also used for 1-D quant side tensors."""
            if w.numel() == 0 or not xlite_config.attn_output_gate:
                return w  # native [Q|K|V] is already the C++ layout.
            w = WeightUtils.ensure_nd(w)  # split/reshape/cat need the ND row-major view
            rows = w.shape[0]
            # Derive the local q rows from the tensor itself so a global/local q_size mismatch
            # cannot silently skip the repack.
            local_q_rows = (rows - 2 * kv_size) // 2
            local_heads = local_q_rows // head_dim
            if local_q_rows <= 0 or local_heads * head_dim != local_q_rows:
                raise ValueError(f"xlite qwen3.5: invalid qkv rows={rows} (kv_size={kv_size}, head_dim={head_dim})")
            tail = w.shape[1:]
            q_gate, k_w, v_w = w.split([2 * local_q_rows, kv_size, kv_size], dim=0)
            qg = q_gate.reshape(local_heads, 2, head_dim, *tail)
            # C++ mha_qkv layout: [Q|K|V|Gate].
            return torch.cat(
                [qg[:, 0].reshape(local_q_rows, *tail), k_w, v_w, qg[:, 1].reshape(local_q_rows, *tail)], dim=0
            ).contiguous()

        self._bind_mha_attn(layers, mask=mask, row_repack=_repack_qkv)

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """KDA weights: in_proj_qkvz -> [q|k|v] + z, in_proj_ba -> b + a, plus conv/gate/out."""
        xlite_model = self.xlite_model
        hf_config = self.hf_text_config
        tp_size = self.xlite_config.def_tp_size
        k_dim = hf_config.linear_key_head_dim
        v_dim = hf_config.linear_value_head_dim
        n_k_local = max(1, hf_config.linear_num_key_heads // tp_size)
        n_v_local = max(1, hf_config.linear_num_value_heads // tp_size)
        kdl, vdl = n_k_local * k_dim, n_v_local * v_dim

        # Fused rows [q|k|v|z] and [b|a]; the row slice also cuts their quant side tensors.
        kda_slots = [
            ("linear_in_proj_qkv", "linear_attn.in_proj_qkvz", (0, 2 * kdl + vdl)),
            ("linear_in_proj_z", "linear_attn.in_proj_qkvz", (2 * kdl + vdl, vdl)),
            ("linear_in_proj_b", "linear_attn.in_proj_ba", (0, n_v_local)),
            ("linear_in_proj_a", "linear_attn.in_proj_ba", (n_v_local, n_v_local)),
            ("linear_out_proj", "linear_attn.out_proj", None),
        ]
        for xlite_prefix, source, row_window in kda_slots:
            self.init_matmul_weights(layers, xlite_prefix, source, mask=mask, row_window=row_window)
        xlite_model.linear_conv1d = get_layer_weights(layers, "linear_attn.conv1d.weight", mask=mask)
        xlite_model.linear_a_log = get_layer_weights(layers, "linear_attn.A_log", mask=mask)
        xlite_model.linear_dt_bias = get_layer_weights(layers, "linear_attn.dt_bias", mask=mask)
        # KDA gated RMSNorm is standard x*w already.
        xlite_model.linear_norm = get_layer_weights(layers, "linear_attn.norm.weight", mask=mask)

    # ---- KV cache -----------------------------------------------------------------------

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one GDN layer's (conv, ssm) state tuple from the runner's single mamba entry."""
        if len(entries) != 1:
            raise ValueError(f"xlite qwen35: layer {layer} expected one (conv, ssm) mamba entry, got {len(entries)}")
        conv, ssm = entries[0]
        return self._validate_kda_pool(conv, ssm, layer)


class DeepseekV3XliteModel(Glm4MoeXliteModel):
    """xlite adapter for DeepseekV3 MoE architectures with MLA attention."""

    _supported_architectures: Sequence[str] | str = ["DeepseekV3ForCausalLM", "Glm4MoeLiteForCausalLM"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        # MLA attention type
        xlite_config.attn_type = AttnMLA
        xlite_config.n_kv_heads = 1  # MLA uses latent cache
        xlite_config.head_dim = 0  # Ignored by MLA

        # MLA dimensions (override Llama's head_dim-based rope_head_dim)
        xlite_config.rope_head_dim = hf_config.qk_rope_head_dim
        xlite_config.nope_head_dim = hf_config.qk_nope_head_dim
        xlite_config.q_lora_rank = hf_config.q_lora_rank
        xlite_config.kv_lora_rank = hf_config.kv_lora_rank
        xlite_config.v_head_dim = hf_config.v_head_dim
        xlite_config.softmax_scale = (hf_config.qk_rope_head_dim + hf_config.qk_nope_head_dim) ** -0.5
        # correct softmax_scale for yarn-style RoPE if max_seq_len > original_max_position_embeddings
        rope_params: dict[str, int | float | str] = getattr(hf_config, "rope_parameters", {})
        original_max_len: int = rope_params.get("original_max_position_embeddings", hf_config.max_position_embeddings)  # type: ignore[assignment]
        if xlite_config.max_seq_len > original_max_len and "mscale" in rope_params and "factor" in rope_params:
            mscale: float = 1.0 + 0.1 * rope_params["mscale"] * math.log(rope_params["factor"])  # type: ignore[operator,arg-type]
            xlite_config.softmax_scale *= mscale**2

        # MoE configuration (from Glm4MoeXliteModel, adapted for DeepseekV3)
        xlite_config.n_expert_groups = getattr(hf_config, "n_group", 1)
        xlite_config.n_limited_groups = getattr(hf_config, "topk_group", 1)

    def _build_model(self) -> None:
        super()._build_model()
        xlite_model = self.xlite_model
        layers, _ = self._get_layers_and_model_prefix()

        self._bind_mla_weights(layers)

        if not self.quantization:
            return

        self.xlite_config.quant_attn_weight_nz = WeightUtils.probe_nz(xlite_model.mla_qkv_a)
        self.xlite_config.quant_attn_weight_transpose = True
        with xlite_model.condition(lambda tensors: not WeightUtils.all_tensors_zero(tensors)):
            xlite_model.mla_q_norm_bias = get_layer_weights(layers, "self_attn.q_a_layernorm.bias")
            xlite_model.mla_kv_norm_bias = get_layer_weights(layers, "self_attn.kv_a_layernorm.bias")

    def _bind_mla_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool] | None = None) -> None:
        """Bind the MLA latent projections, q/kv norms and per-head W_UV / W_UK_T slots.

        Shared with the hybrid sparse-MLA adapters, which pass ``mask`` to keep every slot
        list index-aligned with the (hybrid) layer list.
        """
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        self.init_matmul_weights(layers, "mla_qkv_a", "self_attn.fused_qkv_a_proj", mask=mask)
        self.init_matmul_weights(layers, "mla_q_b", "self_attn.q_b_proj", mask=mask)
        xlite_model.mla_q_norm = get_layer_weights(layers, "self_attn.q_a_layernorm.weight", mask=mask)
        xlite_model.mla_kv_norm = get_layer_weights(layers, "self_attn.kv_a_layernorm.weight", mask=mask)
        xlite_model.mla_wuv = get_layer_weights(layers, "self_attn.mla_attn.mla_attn.impl.W_UV", mask=mask)
        xlite_model.mla_wuk_t = get_layer_weights(layers, "self_attn.mla_attn.mla_attn.impl.W_UK_T", mask=mask)
        xlite_config.mla_wuv_weight_nz = WeightUtils.probe_nz(xlite_model.mla_wuv)
        xlite_config.mla_wukt_weight_nz = WeightUtils.probe_nz(xlite_model.mla_wuk_t)

    def _precompute_rope_cache(self) -> torch.Tensor:
        # TODO: remove this method once `xlite` no longer requires complex64 format
        cossin_cache = super(StandardXliteModel, self)._precompute_rope_cache()
        if not self.rotary_embed:
            return cossin_cache.to(dtype=torch.complex64, device=self.device)
        # For MLA attention, we need to return the cache as a complex instead of separate cos/sin tensors
        if not (isinstance(cossin_cache, torch.Tensor) and cossin_cache.ndim == 2 and cossin_cache.shape[1] % 2 == 0):
            raise ValueError("RoPE cache must be a 2D tensor with even second dimension for MLA attention.")
        sep = cossin_cache.shape[-1] // 2
        return torch.complex(cossin_cache[:, :sep], cossin_cache[:, sep:]).to(dtype=torch.complex64, device=self.device)

    def extract_kv_cache(self, kv_caches: XliteLayerCaches, /) -> list[tuple[torch.Tensor, ...]]:
        if self.xlite_config.kv_lora_rank == self.xlite_config.rope_head_dim:
            raise RuntimeError("xlite does not support `kv_lora_rank == rope_head_dim` for MLA attention.")
        return super().extract_kv_cache(kv_caches)


class DeepseekV32XliteModel(DeepseekV3XliteModel):
    """xlite adapter for Deepseek-V3.2/GLM-5.x architectures with Deepseek sparse attention (DSA)."""

    _supported_architectures: Sequence[str] | str = ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"]
    _indexer_cache_tag: str = ".indexer."
    """Family tag of DSA indexer cache names; the model registers them as ``self_attn.indexer.k_cache``."""

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.attn_type = AttnDSA
        xlite_config.index_head_dim = hf_config.index_head_dim
        xlite_config.index_n_heads = hf_config.index_n_heads
        xlite_config.index_topk = hf_config.index_topk
        xlite_config.index_rope_interleaved = getattr(hf_config, "indexer_rope_interleave", False)
        # Tensor pool sizing reads these masks; XModelConfig silently drops fields missing on older xlite builds.
        layers, _ = self._get_layers_and_model_prefix()
        impls = get_layer_attrs(layers, "self_attn.mla_attn.mla_attn.impl", return_list=True)[: xlite_config.n_layers]
        xlite_config.index_full_mask = full_mask = [impl.runtime_has_indexer for impl in impls]
        xlite_config.index_c8_mask = [ind and impl.indexer.enable_sparse_li_c8 for ind, impl in zip(full_mask, impls)]
        xlite_config.sfa_c8_mask = [impl.enable_sparse_sfa_c8 for impl in impls]

    def _build_model(self) -> None:
        super()._build_model()
        xlite_model = self.xlite_model
        layers, _ = self._get_layers_and_model_prefix()

        mask: list[bool] | None = getattr(self.xlite_config, "index_full_mask", None) or None
        self.init_matmul_weights(layers, "index_q_b", "self_attn.indexer.wq_b", mask=mask)
        xlite_model.index_k_weights_proj = get_layer_weights(
            layers, "self_attn.indexer.wk_weights_proj.weight", mask=mask
        )
        # xlite backend expects index_k_norm and index_k_norm_bias to have dtype=torch.float32 or the model dtype
        xlite_model.index_k_norm = get_layer_weights(layers, "self_attn.indexer.k_norm.weight", mask=mask)
        xlite_model.index_k_norm_bias = get_layer_weights(layers, "self_attn.indexer.k_norm.bias", mask=mask)

    def extract_kv_cache(self, kv_caches: XliteLayerCaches, /) -> list[tuple[torch.Tensor, ...]]:
        # Full-indexer layers own an attention entry plus their indexer entry; masked layers carry none.
        xcfg = self.xlite_config
        if xcfg.index_head_dim in (xcfg.kv_lora_rank, xcfg.rope_head_dim):
            raise RuntimeError("xlite does not support `index_head_dim == kv_lora_rank or rope_head_dim` for DSA.")
        index_mask: list[bool] = (getattr(xcfg, "index_full_mask", None) or [True] * xcfg.n_layers)[: xcfg.n_layers]
        li_c8_mask: list[bool] = (getattr(xcfg, "index_c8_mask", None) or [False] * xcfg.n_layers)[: xcfg.n_layers]
        sfa_c8_mask: list[bool] = (getattr(xcfg, "sfa_c8_mask", None) or [False] * xcfg.n_layers)[: xcfg.n_layers]
        result: list[tuple[torch.Tensor, ...]] = []
        for layer in range(xcfg.n_layers):
            entries = kv_caches.get(layer, {})
            attn = next((c for name, c in entries.items() if self._indexer_cache_tag not in name), None)
            if attn is None:
                raise ValueError(f"xlite: no attention cache registered for layer {layer}")
            index: tuple[torch.Tensor, ...] = (WeightUtils.dummy,)
            if index_mask[layer]:
                indexer = next((c for name, c in entries.items() if self._indexer_cache_tag in name), None)
                if indexer is None:
                    raise ValueError(f"xlite: no index_k_cache registered for full-indexer layer {layer}")
                components = WeightUtils.as_tuple(indexer)
                if li_c8_mask[layer] and len(components) != 2:
                    raise ValueError(f"xlite: missing indexer K scale at layer {layer}")
                index = components if li_c8_mask[layer] else components[:1]
            main = WeightUtils.as_tuple(attn)
            # RoPE and scales are inside the packed row; the empty PE slot marks them absent.
            main = (main[0], main[0].new_empty((0,), dtype=self.dtype)) if sfa_c8_mask[layer] else main
            result.append((*main, *index))
        return result


class Glm5NextXliteModel(HybridXliteBase, DeepseekV32XliteModel):
    """xlite adapter for GLM-5.3-Flash (glm5_next): hybrid KDA linear attention + NoPE sparse MLA + MHC + MoE.

    Reuses the DeepseekV32 DSA plumbing (SFA metadata, indexer cache slots) but rebuilds the
    config/weight binding for the two attention families (KDA ``linear_attention`` with fused
    ``in_proj_qkvbfg_a``, sparse MLA with per-layer kpool indexer) and the MHC residual streams.

    Metadata is assembled into :class:`AttnMetaV2` from the runner's raw per-family block tables;
    KV caches are consumed structurally: a sparse-MLA layer owns ``(main, indexer, tail)`` runner
    entries and a KDA layer owns one ``(conv, ssm)`` entry.
    """

    _supported_architectures: Sequence[str] | str = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
    # Glm5NextTextConfig is NoPE-only: Glm5NextMLAAttention leaves rotary_emb None (NoPE sparse MLA).
    _nope_architectures: Sequence[str] | str = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
    # Attention quant applies to the sparse-MLA latent projections (KDA stays BF16).
    _quant_attn_probe_slot: str = "mla_qkv_a"

    def _build_model_config(self) -> None:
        # Walk the full DeepseekV3/V32 chain via super(); GLM5 overrides the attention type
        # (AttnHybridKda) and folds the indexer fields its own way below. Glm5NextConfig
        # declares head_dim=None (MLA latent layout); the Standard base leaves softmax_scale
        # unset for it.
        if getattr(self.vllm_config.parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError("xlite: prefill context parallelism is not supported.")
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        # Attention type & MLA latent dims (NoPE sparse MLA: rope only on the K tail).
        # AttnHybridKda: dedicated C++ dispatch (per-layer KDA-linear vs sparse-MLA via kda_layers).
        xlite_config.attn_type = AttnHybridKda
        xlite_config.n_kv_heads = 1
        xlite_config.head_dim = 0
        xlite_config.rope_head_dim = hf_config.qk_rope_head_dim
        xlite_config.nope_head_dim = hf_config.qk_nope_head_dim
        xlite_config.v_head_dim = hf_config.v_head_dim
        xlite_config.q_lora_rank = hf_config.q_lora_rank
        xlite_config.kv_lora_rank = hf_config.kv_lora_rank
        xlite_config.softmax_scale = (hf_config.qk_nope_head_dim + hf_config.qk_rope_head_dim) ** -0.5
        # GLM5 YaRN uses mscale_all_dim; replace super()'s DeepseekV3 legacy mscale result.
        rope_params = getattr(hf_config, "rope_parameters", None) or {}
        if not getattr(hf_config, "mla_use_nope", False):
            rope_type = rope_params.get("rope_type")
            if rope_type is None:
                raise ValueError("xlite glm5next: non-NoPE checkpoint requires rope_parameters['rope_type']")
            if rope_type != "default" and rope_params.get("apply_yarn_scaling", True):
                from vllm.model_executor.models.deepseek_v2 import yarn_get_mscale

                mscale = yarn_get_mscale(
                    float(rope_params["factor"]),
                    float(rope_params.get("mscale_all_dim", False)),
                )
                xlite_config.softmax_scale *= mscale * mscale

        # MHC residual mixing (hc_mult / hc_sinkhorn_iters, same names as in config.json).
        xlite_config.hc_mult = hf_config.hc_mult
        xlite_config.hc_sinkhorn_iters = hf_config.hc_sinkhorn_iters
        xlite_config.hc_eps = hf_config.hc_eps

        # KDA linear-attention dims (q/k/v share the same head layout).
        xlite_config.linear_num_k_heads = hf_config.linear_num_heads
        xlite_config.linear_num_v_heads = hf_config.linear_num_heads
        xlite_config.linear_key_head_dim = hf_config.linear_head_dim
        xlite_config.linear_value_head_dim = hf_config.linear_head_dim
        xlite_config.linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim
        # KDA safe_gate lower bound (C++ gateLowerBound; native: kda.py kda_lower_bound).
        xlite_config.gate_lower_bound = float(hf_config.linear_lower_bound)

        # kpool indexer (sparse MLA layers): kpool>1 enables the compress+spill path.
        compress_ratio = int(hf_config.index_kpool)
        xlite_config.index_kpool = compress_ratio
        xlite_config.index_kpool_compress = compress_ratio > 1
        xlite_config.index_head_dim = hf_config.index_head_dim
        xlite_config.index_n_heads = hf_config.index_n_heads
        xlite_config.index_topk = hf_config.index_topk
        xlite_config.index_softmax_scale = hf_config.index_head_dim**-0.5
        xlite_config.index_rope_interleaved = getattr(hf_config, "indexer_rope_interleave", False)
        # All GLM5 sparse layers use the full (non-sliding) indexer mask; per-layer KDA-vs-MLA
        # attention dispatch is carried by the C++ model init (the masks below stay python-side
        # for weight mapping only).
        xlite_config.index_full_mask = [True] * xlite_config.n_layers

        # block_sizes is the family vector [main kernel page, pooled entries per main page, tail
        # ring capacity] and compress_ratios is per-layer (the C++ derives the indexer pool/tail
        # slots from these). XModel copies this config at construction, so the values must be
        # pinned here — patching after C++ init has no effect. The shared hook also pins
        # block_size and rounds max_seq_len up to whole manager pages.
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend
        from vllm_ascend.models.glm5next.kv_cache import get_kpool_tail_ring_capacity

        main_block = self._pin_cache_geometry([AscendSFABackend])
        if main_block % compress_ratio != 0:
            # Same invariant as the C++ side op.cpp kpool ops.
            raise ValueError(
                f"xlite glm5next: block_size {main_block} is not divisible by index_kpool {compress_ratio}"
            )
        xlite_config.block_sizes = [
            main_block,
            main_block // compress_ratio,
            get_kpool_tail_ring_capacity(self.vllm_config, compress_ratio),
        ]
        xlite_config.compress_ratios = [compress_ratio] * xlite_config.n_layers

        # MoE (W8A8 routed/shared experts, BF16 gate; dense layers use standard MLP slots).
        xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
        xlite_config.n_routed_experts = hf_config.n_routed_experts
        xlite_config.n_shared_experts = hf_config.n_shared_experts
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.n_expert_groups = getattr(hf_config, "n_group", 1)
        xlite_config.n_limited_groups = getattr(hf_config, "topk_group", 1)
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.intermediate_size = hf_config.intermediate_size
        xlite_config.norm_topk_prob = True
        xlite_config.scoring_func = ScoringFuncSigmoid
        xlite_config.route_scale = getattr(hf_config, "routed_scaling_factor", 1.0)
        xlite_config.swiglu_limit = getattr(hf_config, "swiglu_limit", 0.0) or 0.0

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """Sparse-MLA + kpool indexer slots (non-KDA layers, i.e. ``mask``)."""
        self._bind_mla_weights(layers, mask=mask)
        self.init_matmul_weights(layers, "attn_out", "self_attn.o_proj", mask=mask)
        self._bind_indexer_weights(layers, mask=mask)

    def _bind_plain_slots(
        self,
        layers: Sequence[nn.Module],
        /,
        *,
        mask: Sequence[bool] | None,
        slots: Mapping[str, str],
        post_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Bind plain (non-matmul) per-layer slots in one pass: ``{xlite_slot: dotted source path}``."""
        for slot, path in slots.items():
            setattr(self.xlite_model, slot, get_layer_weights(layers, path, mask=mask, post_fn=post_fn))

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """KDA (BF16) fused projection shards, conv/gate params and output projection."""
        xlite_model = self.xlite_model
        hf_config = self.hf_text_config
        tp_size = self.xlite_config.def_tp_size
        # in_proj_qkvbfg_a rows: [q|k|v (proj each), b (heads), f_a, g_a (head_dim, replicated)].
        # Row slicing must no-op on the 1-D dummy of masked layers.
        proj = hf_config.linear_head_dim * hf_config.linear_num_heads
        lp = proj // tp_size  # local projection (q/k/v per rank)
        lh = hf_config.linear_num_heads // tp_size  # local heads (b per rank)
        hd = hf_config.linear_head_dim
        slices = {
            "linear_in_proj_q": (0, lp),
            "linear_in_proj_k": (lp, lp),
            "linear_in_proj_v": (2 * lp, lp),
            "linear_in_proj_b": (3 * lp, lh),
            "linear_in_proj_f_a": (3 * lp + lh, hd),
            "linear_in_proj_g_a": (3 * lp + lh + hd, hd),
        }
        for slot, weights in get_sliced_weights(
            layers, "self_attn.in_proj_qkvbfg_a.weight", slices=slices, mask=mask
        ).items():
            setattr(xlite_model, slot, weights)
        for xlite_prefix, source in (
            ("linear_f_b_proj", "self_attn.f_b_proj"),
            ("linear_g_b_proj", "self_attn.g_b_proj"),
            ("linear_out_proj", "self_attn.o_proj"),
        ):
            # KDA matmul is non-quantized in xlite; the checkpoint weight_scale has no consumer.
            self.init_matmul_weights(layers, xlite_prefix, source, mask=mask, quantized=False)
        # KDA conv is a fused [q|k|v] TP-sharded weight in the current model. Split it
        # into the three xlite slots and cast to the activation dtype the kernel requires.
        conv_slices = {"linear_q_conv1d": (0, lp), "linear_k_conv1d": (lp, lp), "linear_v_conv1d": (2 * lp, lp)}
        fused_conv = get_sliced_weights(
            layers,
            "self_attn.conv1d.weight",
            slices=conv_slices,
            mask=mask,
            post_fn=lambda w: w.to(self.dtype).contiguous(),
        )
        for slot, weights in fused_conv.items():
            setattr(xlite_model, slot, weights)
        # rc2 stores A_log as [1, 1, local_heads, 1]; the C++ reference consumes 1-D [local_heads].
        self._bind_plain_slots(
            layers,
            mask=mask,
            slots={"linear_a_log": "self_attn.A_log"},
            post_fn=lambda w: w.reshape(-1) if w.ndim > 1 else w,
        )
        self._bind_plain_slots(
            layers,
            mask=mask,
            slots={"linear_dt_bias": "self_attn.dt_bias", "linear_norm": "self_attn.o_norm.weight"},
        )

    def _bind_indexer_weights(self, layers: Sequence[nn.Module], /, *, mask: Sequence[bool]) -> None:
        """kpool indexer weights (MLA layers), cast to fp32 as native does after loading."""
        xlite_model = self.xlite_model
        idx_hd = self.hf_text_config.index_head_dim
        # wq_b is fp32-cast (native-dtype only); allow_quant fail-closes quantized indexer checkpoints.
        self.init_matmul_weights(
            layers,
            "index_q_b",
            "self_attn.indexer.wq_b",
            mask=mask,
            weight_dtype=torch.float32,
            allow_quant=False,
        )
        # wk_weights_proj is fused [idx_hd, hidden] wk + [n_head, hidden] weights_proj; keep [N, K].
        index_slices = {
            "index_wk": (0, idx_hd),
            "index_weights_proj": (idx_hd, self.hf_text_config.index_n_heads),
        }
        for slot, weights in get_sliced_weights(
            layers,
            "self_attn.indexer.wk_weights_proj.weight",
            slices=index_slices,
            mask=mask,
            post_fn=lambda w: w.to(torch.float32),
        ).items():
            setattr(xlite_model, slot, weights)
        # native validates the APE as fp32 [kpool, head_dim]; all indexer params cast to fp32.
        self._bind_plain_slots(
            layers,
            mask=mask,
            slots={
                "index_k_norm": "self_attn.indexer.k_norm.weight",
                "index_k_norm_bias": "self_attn.indexer.k_norm.bias",
                "index_kpool_gate": "self_attn.indexer.index_kpool_compress_gate",
                "index_kpool_ape": "self_attn.indexer.index_kpool_compress_ape",
            },
            post_fn=lambda w: w.to(torch.float32),
        )

    def _bind_mhc_weights(self, layers: Sequence[nn.Module]) -> None:
        """MHC residual-mixing params (fp32, every layer)."""
        for slot in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            weights = get_layer_weights(layers, slot, post_fn=lambda w: w.to(torch.float32))
            setattr(self.xlite_model, slot, weights)

    def _bind_shared_weights(self, layers: Sequence[nn.Module]) -> None:
        """MHC residual mixing, then the common dense MLP/MoE/quant binding."""
        self._bind_mhc_weights(layers)
        super()._bind_shared_weights(layers)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        mamba_gids: list[int] = []
        full_gid: int | None = None
        tail_gid: int | None = None

        for gid, group in enumerate(kv_cache_groups):
            specs = group.kv_cache_specs.values()
            if any(isinstance(spec, MambaSpec) for spec in specs):
                mamba_gids.append(gid)
            elif any(
                isinstance(spec, AscendIndexerKPoolTailSpec) and getattr(spec, "model_version", None) == "glm5_next"
                for spec in specs
            ):
                tail_gid = gid
            elif any(
                isinstance(spec, MLAAttentionSpec)
                and getattr(spec, "model_version", None) == "glm5_next"
                and get_kv_cache_compression_ratio(spec) == 1
                for spec in specs
            ):
                full_gid = gid

        if full_gid is None:
            raise ValueError("xlite glm5next: full-attention KV cache group not found")

        extra_gids = list(mamba_gids)
        # The tail-ring family exists only for kpool compression (indexKpool > 1).
        if self.xlite_config.index_kpool > 1:
            if tail_gid is None:
                raise ValueError("xlite glm5next: compressor tail KV cache group not found")
            extra_gids.append(tail_gid)
        return full_gid, extra_gids

    # ---- KV cache -----------------------------------------------------------------------

    @classmethod
    def _cache_components(cls, entry: Any) -> list[torch.Tensor]:
        """Extract the tensors carried by one runner cache entry (single tensor or a view group)."""
        while isinstance(entry, (list, tuple)) and len(entry) == 1:  # unwrap runner view wrappers
            entry = entry[0]
        if isinstance(entry, torch.Tensor):
            return [entry]
        return [c for c in entry if isinstance(c, torch.Tensor)] if isinstance(entry, (list, tuple)) else []

    def _make_full_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one sparse-MLA layer's family tuple: (main latent k, optional pe plane, indexer kpool, tail ring).

        The tail entry is the runner's paged tail-ring pool, passed through as the
        ``[blocks, >= index_kpool, 2*index_head_dim]`` fp32 view (each row is one
        pool slot's ``[k | gate]`` pair); compress/spill is its sole consumer.
        """
        xcfg = self.xlite_config
        main, indexer_entry, *tail_entries = entries
        k_cache = next((c for c in self._cache_components(main) if c.shape[-1] == xcfg.kv_lora_rank), None)
        if k_cache is None:
            raise ValueError(f"xlite: layer {layer} main cache has no {xcfg.kv_lora_rank}-wide view.")
        indexers = [c for c in self._cache_components(indexer_entry) if c.shape[-1] == xcfg.index_head_dim]
        if len(indexers) != 1:
            raise ValueError(f"xlite: layer {layer} has {len(indexers)} indexer kpool views, expected 1")
        family = [k_cache, k_cache[..., :0], indexers[0]]  # NoPE: no rope plane, pe slot stays an empty view
        if tail_entries:
            (tail,) = self._cache_components(tail_entries[0])
            if tail.dim() != 3 or tail.shape[1] < xcfg.index_kpool or tail.shape[2] != 2 * xcfg.index_head_dim:
                raise ValueError(
                    f"xlite: layer {layer} tail ring pool {tuple(tail.shape)} does not match "
                    f"[blocks, >= {xcfg.index_kpool}, {2 * xcfg.index_head_dim}]"
                )
            family.append(tail)
        return tuple(family)

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one KDA layer's (conv, ssm) state tuple from the runner's single mamba entry."""
        if len(entries) != 1:
            raise ValueError(f"xlite: layer {layer} expected one (conv, ssm) mamba entry, got {len(entries)}")
        conv, ssm = entries[0]
        return self._validate_kda_pool(conv, ssm, layer)


class DeepseekV4XliteModel(Glm4MoeXliteModel):
    """xlite adapter for DeepSeek-V4 (CXA attention, 5-tuple KV cache).

    Also the V4-family template: V4.1 overrides the config/build deltas
    (roles instead of ratios, no hash routing) instead of duplicating the build.
    """

    _supported_architectures = ["DeepseekV4ForCausalLM"]

    # V4 hash-routes the early layers; V4.1 is topk-routed everywhere.
    _n_hash_layers_default = 3

    def __init__(self, npu_runner: XliteModelRunner, vllm_config: VllmConfig) -> None:
        # Plane sizes mirror the native table (A5/BF16-KV differs); a mismatch mis-sizes
        # every CXA pool downstream.
        _planes = dsv4_block_sizes(vllm_config)[vllm_config.cache_config.block_size][
            0
        ]  # [mla, swa, c4_state, c128_state]
        self._cxa_block_sizes = [
            _planes[2],  # indexer_state = c4_state
            _planes[0],  # indexer_k    = mla
            _planes[0],  # compress_kv  = mla
            _planes[3],  # state        = c128_state
            _planes[1],  # swa_kv       = swa
        ]
        super().__init__(npu_runner, vllm_config)

    def _norm_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """The xlite norm kernels are ``_bfloat16_t`` instantiations that read the raw
        weight pointer as bf16, so every norm weight is cast regardless of model dtype
        (unlike native, which casts to the model dtype)."""
        return lambda w: w.to(torch.bfloat16).contiguous()

    def _build_model_config(self) -> None:
        hf_config = self.hf_text_config
        if getattr(hf_config, "intermediate_size", None) is None:
            hf_config.intermediate_size = hf_config.moe_intermediate_size
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.attn_type = AttnCxA
        xlite_config.n_kv_heads = 1
        xlite_config.head_dim = hf_config.head_dim
        xlite_config.rope_head_dim = hf_config.qk_rope_head_dim
        xlite_config.nope_head_dim = hf_config.head_dim - hf_config.qk_rope_head_dim
        xlite_config.v_head_dim = hf_config.head_dim  # v4: v_head_dim == head_dim
        xlite_config.q_lora_rank = hf_config.q_lora_rank
        xlite_config.kv_lora_rank = hf_config.head_dim  # v4: wkv projects dim -> head_dim
        xlite_config.softmax_scale = hf_config.head_dim**-0.5

        xlite_config.scoring_func = ScoringFuncSqrtsoftplus
        xlite_config.norm_topk_prob = True
        xlite_config.n_hash_layers = _v4_n_hash_layers(hf_config, default=self._n_hash_layers_default)

        xlite_config.block_sizes = list(self._cxa_block_sizes)
        compress_ratios = _v4_compress_ratios(hf_config, xlite_config.n_layers)
        xlite_config.compress_ratios = compress_ratios
        # The indexer (C8) rides the ratio==4 layers.
        xlite_config.index_c8_mask = [r == 4 for r in compress_ratios]

        xlite_config.o_groups = hf_config.o_groups
        xlite_config.o_lora_rank = hf_config.o_lora_rank
        xlite_config.window_size = hf_config.sliding_window
        xlite_config.index_head_dim = hf_config.index_head_dim
        xlite_config.index_n_heads = hf_config.index_n_heads
        xlite_config.index_topk = hf_config.index_topk
        _cand_topk_blocks = int(getattr(hf_config, "candidate_topk_blocks", 0))
        _cand_src = int(getattr(hf_config, "candidate_source_layer_id", -1))
        xlite_config.candidate_topk_blocks = _cand_topk_blocks
        xlite_config.candidate_block_size = int(getattr(hf_config, "candidate_block_size", 0))
        # A disabled pre-filter's out-of-range sentinel (e.g. 9999) fails C++ validation;
        # pass -1 (roles read the raw value).
        xlite_config.candidate_source_layer = _cand_src if _cand_topk_blocks > 0 else -1
        xlite_config.hc_mult = hf_config.hc_mult
        xlite_config.hc_sinkhorn_iters = hf_config.hc_sinkhorn_iters
        xlite_config.hc_eps = hf_config.hc_eps
        xlite_config.swiglu_limit = hf_config.swiglu_limit

    def _build_model(self) -> None:
        # The Glm4Moe template covers embed/norm/head, layer norms and the MoE common
        # slots (gate, gate_bias, shared/routed experts, quant scales); this build adds
        # the CXA attention set and the family deltas.
        super()._build_model()
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        layers, model_prefix = self._get_layers_and_model_prefix()

        # gate_bias must stay n_layers-long: hash layers carry none and the C++ indexes
        # by absolute layer id, so the base's None-filtered binding would be too short.
        mlp_prefix = self._decoder_layer_mlp_module
        xlite_model.gate_bias = get_layer_weights(
            layers,
            f"{mlp_prefix}.gate.e_score_correction_bias",
            mask=[True] * len(layers),
            post_fn=lambda b: b.to(torch.float32),
        )

        # CXA attention projections. wq_a/wkv/wq_b are W8A8_DYNAMIC; wo_a/wo_b are FLOAT.
        indexer_mask = list(xlite_config.index_c8_mask)[: len(layers)]
        self.init_matmul_weights(layers, "attn_wq_a", "self_attn.wq_a")
        self.init_matmul_weights(layers, "attn_wkv", "self_attn.wkv")
        self.init_matmul_weights(layers, "mla_q_b", "self_attn.wq_b")
        self.init_matmul_weights(layers, "idx_wq_b", "self_attn.indexer.wq_b", mask=indexer_mask)

        # vllm's wo_a is grouped [n_local_groups, hidden, o_lora_rank] (its batched
        # o-proj); xlite wants 2-D [n_local_groups*o_lora_rank, hidden] (see _C.pyi
        # attn_wo_a). Transpose each group then concatenate over groups.
        def _wo_a_view(w: torch.Tensor) -> torch.Tensor:
            if w.ndim == 3:
                # [g, hidden, o_lora_rank] -> [g, o_lora_rank, hidden] -> [g*o_lora_rank, hidden]
                return w.transpose(1, 2).reshape(-1, w.shape[1]).contiguous()
            # 2-D [in, out] -> [out, in] = [o_lora_rank, hidden]
            return w.t().contiguous() if w.shape[0] != self.xlite_config.o_lora_rank else w

        xlite_model.attn_wo_a = get_layer_weights(layers, "self_attn.wo_a.weight", post_fn=_wo_a_view)
        xlite_model.attn_wo_b = get_layer_weights(layers, "self_attn.wo_b.weight")
        xlite_model.attn_sink = get_layer_weights(layers, "self_attn.attn_sink")
        xlite_model.mla_q_norm = get_layer_weights(layers, "self_attn.q_norm.weight", post_fn=self._apply_norm)
        xlite_model.mla_kv_norm = get_layer_weights(layers, "self_attn.kv_norm.weight", post_fn=self._apply_norm)

        # Compressor/indexer weights: the family binding delta.
        self._bind_compressor_and_indexer(layers, indexer_mask)

        # Multi-stage Hyper-Connections (per-layer direct params on the decoder layer).
        for attr in ("hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale"):
            setattr(xlite_model, attr, get_layer_weights(layers, attr))
        self._bind_hc_head(model_prefix)

        # vllm sets tid2eid None on topk layers; the filter keeps only the hash-routed ones.
        xlite_model.tid2eid = [t for t in get_layer_weights(layers, f"{mlp_prefix}.gate.tid2eid") if t.numel() > 0]

        if self.quantization:
            # The base probed the (empty) MHA slot before the CXA projections were bound.
            xlite_config.quant_attn_weight_nz = WeightUtils.probe_nz(xlite_model.attn_wkv)
            xlite_config.quant_attn_weight_transpose = True

        self._bind_engram(layers, model_prefix)

    # ----- V4-family binding deltas (V4.1 overrides) -----

    def _bind_compressor_and_indexer(self, layers: Sequence[nn.Module], indexer_mask: list[bool]) -> None:
        """Bind compressor + indexer weights (V4: ratio-driven, incl. the indexer compressor)."""
        xlite_model = self.xlite_model
        compress_ratios = list(self.xlite_config.compress_ratios)[: len(layers)]
        compress_mask = [r > 0 for r in compress_ratios]  # layers with a compressor

        # Compressor (ratio>0): wkv/wgate MUST be fp32 (the GEMM output is fp32), norm bf16
        # (the kernel reads bf16), ape an fp32 param.
        xlite_model.comp_ape = get_layer_weights(layers, "self_attn.compressor.ape", mask=compress_mask)
        xlite_model.comp_w_kv = get_layer_weights(
            layers,
            "self_attn.compressor.wkv.weight",
            mask=compress_mask,
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        xlite_model.comp_w_gate = get_layer_weights(
            layers,
            "self_attn.compressor.wgate.weight",
            mask=compress_mask,
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        xlite_model.comp_norm = get_layer_weights(
            layers,
            "self_attn.compressor.norm.weight",
            mask=compress_mask,
            post_fn=lambda w: w.to(torch.bfloat16).contiguous(),
        )

        # Indexer (exists iff compress_ratio == 4).
        xlite_model.idx_weights_proj = get_layer_weights(
            layers, "self_attn.indexer.weights_proj.weight", mask=indexer_mask
        )
        xlite_model.idx_comp_ape = get_layer_weights(layers, "self_attn.indexer.compressor.ape", mask=indexer_mask)
        # Same fp32 requirement: the indexer GEMM output is fp32.
        xlite_model.idx_comp_w_kv = get_layer_weights(
            layers,
            "self_attn.indexer.compressor.wkv.weight",
            mask=indexer_mask,
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        xlite_model.idx_comp_w_gate = get_layer_weights(
            layers,
            "self_attn.indexer.compressor.wgate.weight",
            mask=indexer_mask,
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        xlite_model.idx_comp_norm = get_layer_weights(
            layers,
            "self_attn.indexer.compressor.norm.weight",
            mask=indexer_mask,
            post_fn=lambda w: w.to(torch.bfloat16).contiguous(),
        )

    def _bind_hc_head(self, model_prefix: str) -> None:
        """Bind the transformer-level MHC head (direct params on the model); V4.1 has none."""
        xlite_model = self.xlite_model
        xlite_model.hc_head_fn = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.hc_head_fn", raises=True)
        xlite_model.hc_head_base = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.hc_head_base", raises=True)
        xlite_model.hc_head_scale = get_dotted_attr(
            self.npu_runnable, f"{model_prefix}model.hc_head_scale", raises=True
        )

    def _bind_engram(self, layers: Sequence[nn.Module], model_prefix: str) -> None:
        """Family-specific tail weights; V4.1 binds its engram layers here."""

    # ----- RoPE: per-layer complex64, read from the native per-layer tables -----

    def _precompute_rope_cache(self) -> list[torch.Tensor]:
        """Per-layer complex64 freqs_cis, read from the native per-layer rope tables.

        Each attention layer's ``ComplexExpRotaryEmbedding`` owns its (YaRN-scaled)
        cos/sin table — the only source of truth for rope values. The tables are
        interleaved (``repeat_interleave(2)``), so the even lanes carry one complex
        entry per frequency: ``cos[..., ::2] + i*sin[..., ::2]``.
        """
        layers, _ = self._get_layers_and_model_prefix()
        max_seq_len = self.xlite_config.max_seq_len
        freqs: list[torch.Tensor] = []
        for layer in layers[: self.xlite_config.n_layers]:
            rope = layer.self_attn.rotary_emb
            cos = rope.full_rope_cos[:max_seq_len, 0, 0, ::2].to(torch.float32)
            sin = rope.full_rope_sin[:max_seq_len, 0, 0, ::2].to(torch.float32)
            freqs.append(torch.complex(cos, sin).to(device=self.device))
        return freqs

    # ----- KV cache: vllm per-plane pools -> xlite CXA tuple -----

    @staticmethod
    def _unwrap_cache(kv_cache: Any) -> Any:
        """Strip single-element list/tuple wrappers."""
        while isinstance(kv_cache, (list, tuple)) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        return kv_cache

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        """Build the per-layer CXA tuple
        ``(indexer_state, indexer_k, compress_kv, state, swa_kv[, indexer_k_scale])``.
        """
        layers, _ = self._get_layers_and_model_prefix()
        compress_ratios = list(self.xlite_config.compress_ratios)
        n_layers = self.xlite_config.n_layers
        out: list[tuple[torch.Tensor, ...]] = []
        for i, layer in enumerate(layers[:n_layers]):
            ratio = compress_ratios[i] if i < len(compress_ratios) else 0
            swa = self._unwrap_cache(layer.self_attn.dsa_attn.swa_cache_layer.kv_cache)
            if ratio > 1:
                compress = self._unwrap_cache(layer.self_attn.dsa_attn.dsa_attn.kv_cache)
                state = self._unwrap_cache(layer.self_attn.compressor.state_cache.kv_cache)
            else:
                compress = torch.empty(0, dtype=torch.bfloat16, device=self.device)
                state = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            indexer_scale: torch.Tensor | None = None
            if ratio == 4:
                indexer_state = self._unwrap_cache(layer.self_attn.indexer.compressor.state_cache.kv_cache)
                indexer_k, indexer_scale = self._unwrap_cache(layer.self_attn.indexer.k_cache.kv_cache)
            else:
                indexer_state = torch.empty(0, dtype=torch.bfloat16, device=self.device)
                indexer_k = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            if indexer_scale is not None:
                out.append((indexer_state, indexer_k, compress, state, swa, indexer_scale))
            else:
                out.append((indexer_state, indexer_k, compress, state, swa))
        return out

    # ----- AttnMetaV2: translate vllm DSA metadata -> xlite device-tensor metadata -----

    def _request_meta(self, common: Any, qsl_len: int) -> tuple[AttnMetaV2, int]:
        """Fresh :class:`AttnMetaV2` with lens/query_start_loc from ``common``'s buffers.

        ``lens``/``query_start_loc`` are device arithmetic on (views of) the device
        buffers, the host ``lens_cpu`` list comes from the CPU twin — no H2D/D2H in
        between, mirroring the wrapper's unified builder. ``cached_lens`` stays
        unset: the caller derives it (gather of each request's first query-token
        position). The twins must cover the SWA plane's ``qsl_len`` rows (a shorter
        twin fails loudly).
        """
        if common.query_start_loc_cpu.numel() < qsl_len:
            raise RuntimeError(
                f"xlite: common query_start_loc_cpu has {common.query_start_loc_cpu.numel()} rows, "
                f"fewer than the SWA plane's {qsl_len}"
            )
        qsl = common.query_start_loc[:qsl_len]  # [num_reqs+1], 0-prefixed
        num_reqs = max(1, qsl.shape[0] - 1)
        meta = AttnMetaV2()
        meta.query_start_loc = qsl[:num_reqs]
        meta.lens = (qsl[1:] - qsl[:-1])[:num_reqs]
        meta.lens_cpu = torch.diff(common.query_start_loc_cpu[:qsl_len])[:num_reqs].tolist()
        return meta, num_reqs

    def _make_swa_sm_flattener(self, num_actual_tokens: int) -> _SwaSlotBatcher:
        """Flatten vllm's swa 2-D [block, offset] slot mapping to 1-D physical slots.

        Returns the per-step batcher (see :class:`_SwaSlotBatcher`). 12-17
        collapsed each buffer's 4-dispatch aclnn chain (GeScalar/Muls/Add/
        SWhere — 10 unique buffers/step) into one triton launch per buffer;
        12-28 collects those per-buffer launches and issues ONE batched kernel
        in ``flush``. With the host pipeline building ahead of the device,
        every launch the caller no longer issues is launch-path contention the
        fwd thread no longer sees. Outputs are views of a generation-ringed
        arena; the batcher (and its memo) are rebuilt every step — vllm
        rewrites the buffers in place across steps, so a cache that outlived
        the step would return stale slots.
        """
        return _SwaSlotBatcher(self, num_actual_tokens)

    def _cxa_sm_fallback(self, num_actual_tokens: int) -> torch.Tensor:
        """Persistent all-zero slot fallback, sliced per step (never written)."""
        fb = getattr(self, "_cxa_sm_fallback_buf", None)
        if fb is None or fb.shape[0] < num_actual_tokens:
            fb = torch.zeros(max(num_actual_tokens, 1024), dtype=torch.int32, device=self.device)
            self._cxa_sm_fallback_buf = fb
        return fb[:num_actual_tokens]

    def _cxa_fused_step_meta(self, meta, common, positions, num_reqs, num_actual_tokens, is_dummy):
        """One-launch build of cached_lens / cu_seqlens / positions_i32 (12-17).

        Fuses the three per-step chains of :meth:`_build_cxa_attn_meta` into a
        single triton launch (see ``_cxa_step_meta_kernel``): cached_lens from
        ``seq_lens - lens`` (the first query token's absolute position — the
        pos kernel writes both tensors from the same source, so the
        subtraction is exact; matches the unified native path's
        ``clamp(seq_lens - lens)``), the 0-prefixed lens cumsum, and the flat
        positions cast. Returns ``(cached_lens, cu_seqlens, positions_i32)``
        or ``None`` when the inputs miss the kernel's preconditions (caller
        runs the reference chains). ``meta.positions`` is published here as
        the int64 flat view (no-op when positions is already int64 on device).
        """
        pos_flat = positions.reshape(-1)
        n_pos = 1 if is_dummy else num_actual_tokens
        seq_lens = common.seq_lens
        if (
            num_reqs > 1024
            or seq_lens is None
            or seq_lens.numel() < num_reqs
            or seq_lens.device != self.device
            or not seq_lens.is_contiguous()
            or seq_lens.dtype is not torch.int32
            or pos_flat.device != self.device
            or not pos_flat.is_contiguous()
            or pos_flat.dtype is not torch.int64
            or not meta.lens.is_contiguous()
            or meta.lens.dtype is not torch.int32
            or meta.lens.numel() < num_reqs
            or pos_flat.numel() < n_pos
        ):
            return None
        meta.positions = pos_flat[:n_pos]
        cs_buf = getattr(self, "_cxa_cu_seqlens_buf", None)
        if cs_buf is None or cs_buf.shape[0] < num_reqs + 1:
            cs_buf = torch.zeros(max(num_reqs + 1, 1024), dtype=torch.int32, device=self.device)
            self._cxa_cu_seqlens_buf = cs_buf
        cu = cs_buf[: num_reqs + 1]
        cached_buf = getattr(self, "_cxa_cached_lens_buf", None)
        if cached_buf is None or cached_buf.shape[0] < num_reqs:
            cached_buf = torch.empty(max(num_reqs, 1024), dtype=torch.int32, device=self.device)
            self._cxa_cached_lens_buf = cached_buf
        pos32_buf = getattr(self, "_cxa_positions32_buf", None)
        if pos32_buf is None or pos32_buf.shape[0] < n_pos:
            pos32_buf = torch.empty(max(n_pos, 4096), dtype=torch.int32, device=self.device)
            self._cxa_positions32_buf = pos32_buf
        _cxa_step_meta_kernel[(1 + triton.cdiv(n_pos, 1024),)](
            meta.lens,
            seq_lens[:num_reqs],
            pos_flat,
            cached_buf[:num_reqs],
            cu,
            pos32_buf[:n_pos],
            num_reqs,
            n_pos,
            BLOCK=1024,
        )
        return cached_buf[:num_reqs], cu, pos32_buf[:n_pos]

    def _flatten_swa_slots(self, sm: torch.Tensor, swa_bs: int) -> torch.Tensor:
        """One-launch flattening of a 2-D [n, 2] (block, offset) slot buffer.

        Semantics identical to ``torch.where(bidx >= 0, bidx*bs + boff, bidx)``;
        non-contiguous buffers keep the reference torch path.
        """
        n = sm.shape[0]
        if n == 0 or not sm.is_contiguous():
            _bidx, _boff = sm[:, 0], sm[:, 1]
            return torch.where(_bidx >= 0, _bidx * swa_bs + _boff, _bidx)
        out = torch.empty(n, dtype=sm.dtype, device=sm.device)
        _flatten_swa_slots_kernel[(triton.cdiv(n, 1024),)](
            sm, out, sm.stride(0), n, swa_bs, BLOCK=1024,
        )
        return out

    def _plane_block_table(self, raw: Any) -> torch.Tensor:
        """A plane's block table as a 2-D ``[num_reqs, cols]`` device tensor.

        None/empty tables read as the empty table; a 1-D single-request table is
        promoted to ``[1, cols]``.
        """
        if not torch.is_tensor(raw) or raw.numel() == 0:
            return torch.zeros(0, dtype=torch.int32, device=self.device)
        bt = raw if raw.device == self.device else raw.to(self.device)
        if bt.ndim == 1:
            bt = bt.unsqueeze(0)
        if bt.ndim != 2:
            raise RuntimeError(f"xlite: plane block table must be 1-D or 2-D, got shape {tuple(bt.shape)}")
        return bt

    # ----- CXA 5-plane attention metadata: shared skeleton + model hooks -----

    # Plane order matches the CXA cache index: INDEXER_STATE=0, INDEXER_K=1,
    # COMPRESS_KV=2, STATE=3, SWA_KV=4.
    _CXA_PLANE_ORDER = ("indexer_state", "indexer", "compress", "state", "swa")
    # DSA surface key suffixes, appended to "{prefix}model.layers.{i}.self_attn"
    # by the plane resolver (the runner's registered attention-module names).
    _CXA_PLANE_SUFFIXES = {
        "compress": ".attn",
        "swa": ".swa_cache",
        "state": ".compressor.state_cache",
        "indexer": ".indexer.k_cache",
        "indexer_state": ".indexer.compressor.state_cache",
    }

    def _build_attn_meta(
        self, attn_metadata: Any, positions: torch.Tensor, num_tokens: int, common: Any,
        is_dummy: bool = False,
    ) -> AttnMetaV2:
        """Build an :class:`AttnMetaV2` from vllm's flat DSA metadata dict (V4 flavor)."""
        return self._build_cxa_attn_meta(attn_metadata, positions, num_tokens, common, is_dummy)

    def _build_cxa_attn_meta(
        self, attn_metadata: Any, positions: torch.Tensor, num_tokens: int, common: Any,
        is_dummy: bool = False,
    ) -> AttnMetaV2:
        """Shared CXA builder for the DeepSeek-V4 family; per-model deltas live in hooks.

        Sources the 5 planes from a source layer (``_cxa_source_layer``; its row doubles
        as the flat default): indexer_state/state use per-token positions,
        indexer_k/compress_kv per-block slots, swa_kv vllm's per-token slot mapping.
        Every layer's row aliases its source row (``_cxa_layer_source``), with plane 4
        swapped for the layer's own SWA where the pools are per-layer (``_cxa_swa_own``).

        Hooks (see the V4.1 subclass for the role-driven flavor):
          * ``_cxa_make_plane_resolver`` / ``_cxa_entry_req_view`` — exact-key surface
            lookup and the per-family entry -> request-view unwrap.
          * ``_cxa_source_layer`` / ``_cxa_layer_source`` — flat-default source and the
            per-layer aliasing source.
          * ``_cxa_swa_own`` — whether consumers replace plane 4 with their own SWA.
          * ``_cxa_plane_slot_args`` / ``_cxa_indexer_gated``
            — per-block (ratio, storage block_size) mappings and the indexer gate.
          * ``_cxa_required_planes`` — source-plane completeness.

        ``cached_lens`` is derived inline for the whole family: the first query token's
        absolute position per request (device gather + 310P positions twin on host).

        ``is_dummy`` truncates the token accounting to 1 request / 1 token BEFORE any
        per-block row is computed; block-table planes stay real-scale (C++ slices them
        to maxTotalLens and only request 0's prefix rows are read).
        """
        attn_metadata = attn_metadata[0] if isinstance(attn_metadata, list) else attn_metadata
        compress_ratios = self._cxa_ratios_list()
        _order = self._CXA_PLANE_ORDER
        # Per-step memo scope: vllm rewrites the slot-mapping inputs in place
        # across steps, so nothing computed here may outlive this build.
        self._cxa_slot_memo = {}
        # 12-17: persistent zero-size plane placeholder — was a fresh torch.zeros(0)
        # dispatch per step (InplaceZero in the between-steps profile span).
        _empty = getattr(self, "_cxa_empty_plane", None)
        if _empty is None:
            _empty = self._cxa_empty_plane = torch.zeros(0, dtype=torch.int32, device=self.device)
        resolve = self._cxa_make_plane_resolver(attn_metadata)

        src = self._cxa_source_layer()
        if missing := [pn for pn in self._cxa_required_planes() if resolve(src, pn) is None]:
            raise RuntimeError(
                f"xlite CXA: source layer {src} is missing DSA plane metadata for {missing}; "
                f"surface keys: {sorted(attn_metadata)[:30]}"
            )
        swa_req = resolve(src, "swa")
        # The DSA req metadata carries the per-rank request count; its real token
        # count is query_start_loc's cumulative value at that boundary (main's
        # class no longer carries the dynamic num_actual_tokens attribute the
        # base's builder used to attach). The light-prepare alias entries are the
        # mirror image: they pin num_actual_tokens (from the common metadata)
        # but not num_actual_reqs, so accept whichever surface the entry has —
        # both values equal the group's real (non-padded) token count.
        if getattr(swa_req, "num_actual_reqs", None) is not None:
            # 12-28: read the boundary from the CPU twin, not the device tensor.
            # The device read is a stream-ordered D2H sitting behind the previous
            # step's post-forward chain (sampler -> post_update -> pos kernel),
            # so it pinned the whole wrapper build (including the
            # _cxa_step_meta_kernel dispatch) to the forward's device completion
            # and stretched every decode step by the wrapper's host build time.
            # The twin is built from the same host numpy the device buffer's H2D
            # came from (_request_meta below already relies on it).
            num_actual_tokens = int(common.query_start_loc_cpu[swa_req.num_actual_reqs])
        else:
            num_actual_tokens = int(swa_req.num_actual_tokens)
        # num_tokens is DP-padded (max across ranks); the DSA metadata counts this rank's
        # real tokens. Never larger — slicing below relies on it.
        if num_actual_tokens > num_tokens:
            raise RuntimeError(
                f"xlite CXA: DSA metadata token count ({num_actual_tokens}) exceeds the "
                f"forward's token budget ({num_tokens})"
            )
        qsl_len = swa_req.query_start_loc.numel()
        meta, num_reqs = self._request_meta(common, qsl_len)
        if is_dummy:
            # DP dummy batch: shrink the token accounting to 1 request / 1 token
            # BEFORE any per-block plane row is computed. The C++ compressor derives
            # nTotalBlocks from lens_cpu/cached_lens_cpu alone
            # (nB = ((cl+lens)/r) - (cl/r), integer division) and requires the
            # compress/indexer slot mappings to match exactly — a 1-token dummy has
            # nB == 0 for r >= 2, i.e. empty per-block rows, which the
            # compressor_metadata op reproduces from this meta by the same
            # formula (ratio == 1 layers yield 1 row).
            # Block-table planes stay real-scale: C++ slices them to maxTotalLens
            # (1 block) and only request 0's prefix rows are read.
            num_reqs = 1
            meta.lens_cpu = [1]
            meta.cached_lens_cpu = [0]
            meta.lens = torch.ones(1, dtype=torch.int32, device=self.device)
            meta.query_start_loc = torch.zeros(1, dtype=torch.int32, device=self.device)
        # cached_lens is the first query token's absolute position per request:
        # the compressor write path needs the cumulative length. 12-17: derived
        # as ``seq_lens - lens`` (the pos kernel writes positions[qsl[b]] =
        # num_computed[b] and seq_lens[b] = computed + lens[b] from one source,
        # so the subtraction is exact; common.seq_lens is original-token
        # coordinates — only the per-plane SWA view is window-rebased) instead
        # of gathering positions; the host list is CPU arithmetic on the numpy
        # seq_lens twin (no D2H — the former ``cached_lens.tolist()`` fallback
        # cost a per-step blocking synchronize when no 310P twin exists).
        # cu_seqlens for the compressor_metadata op: 0-prefixed cumulative lens
        # from meta.lens (not qsl, so the dummy sentinel stays well-formed).
        seq_lens_dev = common.seq_lens
        fused = self._cxa_fused_step_meta(meta, common, positions, num_reqs, num_actual_tokens, is_dummy)
        if fused is not None:
            meta.cached_lens, _cu_seqlens, positions_i32 = fused
        else:
            if seq_lens_dev is not None and seq_lens_dev.numel() >= num_reqs:
                meta.cached_lens = (seq_lens_dev[:num_reqs] - meta.lens[:num_reqs]).clamp(min=0).to(torch.int32)
            else:
                _first_pos_idx = meta.query_start_loc[:num_reqs].clamp(max=num_actual_tokens - 1).to(torch.int64)
                meta.cached_lens = positions.reshape(-1)[_first_pos_idx].to(torch.int32)
            _cs_buf = getattr(self, "_cxa_cu_seqlens_buf", None)
            if _cs_buf is None or _cs_buf.shape[0] < num_reqs + 1:
                _cs_buf = torch.zeros(max(num_reqs + 1, 1024), dtype=torch.int32, device=self.device)
                self._cxa_cu_seqlens_buf = _cs_buf
            _cu_seqlens = _cs_buf[: num_reqs + 1]
            torch.cumsum(meta.lens[:num_reqs], dim=0, dtype=torch.int32, out=_cu_seqlens[1:])
            meta.positions = positions.reshape(-1)[:1 if is_dummy else num_actual_tokens].to(
                self.device, dtype=torch.int64
            )
            positions_i32 = meta.positions.to(torch.int32)
        positions_cpu = common.positions_cpu
        seq_lens_cpu = common.seq_lens_cpu
        if positions_cpu is not None:
            _first_pos_idx_cpu = common.query_start_loc_cpu[:num_reqs].clamp(max=num_actual_tokens - 1).to(torch.int64)
            meta.cached_lens_cpu = positions_cpu.reshape(-1)[_first_pos_idx_cpu].to(torch.int32).tolist()
        elif seq_lens_cpu is not None and seq_lens_cpu.numel() >= num_reqs:
            # CPU arithmetic on the numpy-backed twin — zero device sync.
            meta.cached_lens_cpu = [
                max(int(s) - int(q), 0) for s, q in zip(seq_lens_cpu[:num_reqs].tolist(), meta.lens_cpu)
            ]
        else:
            meta.cached_lens_cpu = meta.cached_lens.tolist()
        flatten_swa = self._make_swa_sm_flattener(num_actual_tokens)
        cxx_planes = self._cxa_cxx_derive_planes()

        def _row(i: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            """Layer i's 5-plane (block_table, slot_mapping) row; absent planes stay _empty."""
            bt_row, sm_row = [], []
            ratio = compress_ratios[i]
            for pn in _order:
                req = resolve(i, pn)
                if req is None:
                    bt_row.append(_empty)
                    sm_row.append(_empty)
                    continue
                bt_row.append(self._plane_block_table(req.block_table))
                if pn in ("indexer_state", "state"):
                    sm_row.append(positions_i32)
                elif pn == "compress":
                    if pn in cxx_planes:
                        # C++ PrepareAttn derives the FLAT slots (compressor_slot
                        # kernel, 12-18) — leave the row empty for its data-driven
                        # gate (bt present + slot entry empty).
                        sm_row.append(_empty)
                    else:
                        sm_row.append(
                            self._cxa_op_slot_mapping(
                                "compress", i, bt_row[-1], *self._cxa_plane_slot_args(pn, ratio),
                                _cu_seqlens, meta, num_reqs, num_actual_tokens,
                            )
                        )
                elif pn == "swa":
                    sm_row.append(flatten_swa(req))
                else:  # indexer: per-block, gated per model (V4: ratio==4; V4.1: index_source role)
                    sm_row.append(
                        _empty
                        if pn in cxx_planes
                        else (
                            self._cxa_op_slot_mapping(
                                "indexer", i, bt_row[-1], *self._cxa_plane_slot_args(pn, ratio),
                                _cu_seqlens, meta, num_reqs, num_actual_tokens,
                            )
                            if not self._cxa_indexer_gated(i)
                            else _empty
                        )
                    )
            return bt_row, sm_row

        def _swa_row(i: int) -> tuple[torch.Tensor, torch.Tensor]:
            """Layer i's own SWA plane row (per-layer pools replace the source's)."""
            req = resolve(i, "swa")
            if req is None:
                return _empty, _empty
            return self._plane_block_table(req.block_table), flatten_swa(req)

        # Expansion: every layer reuses its source row; plane 4 is swapped for the
        # layer's own SWA where the pools are per-layer. ratio==0 layers own the whole
        # row (independent pool) via their source == self.
        rows: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        _expanded = []
        for i in range(len(compress_ratios)):
            layer_src = self._cxa_layer_source(i)
            if layer_src not in rows:
                rows[layer_src] = _row(layer_src)
            bt, sm = rows[layer_src]
            if layer_src != i and self._cxa_swa_own(i):
                bt = list(bt)
                sm = list(sm)
                bt[4], sm[4] = _swa_row(i)
            _expanded.append((bt, sm))
        # Flat default = the source layer's row. One batched launch now
        # flattens every swa slot buffer registered during the walk.
        flatten_swa.flush()
        meta.block_tables, meta.slot_mapping = rows[src]
        meta.block_tables_per_layer = [bt for bt, _ in _expanded]
        meta.slot_mapping_per_layer = [sm for _, sm in _expanded]

        return meta

    def _cxa_make_plane_resolver(self, attn_metadata: dict) -> Callable[[int, str], Any]:
        """Resolve a plane's request view per (layer, plane) via exact surface keys.

        The runner registers attention modules under
        ``{prefix}model.layers.{i}.self_attn{suffix}`` (``mtp.*`` draft layers never
        collide with the exact names), so the lookup is O(1) with no per-step
        surface scan. Drift on the source layer fails loudly through the
        skeleton's required-planes check; the returned view's shape is the
        ``_cxa_entry_req_view`` hook's business.
        """
        _, model_prefix = self._get_layers_and_model_prefix()
        suffixes = self._CXA_PLANE_SUFFIXES

        def resolve(i: int, pn: str) -> Any | None:
            return self._cxa_entry_req_view(
                attn_metadata.get(f"{model_prefix}model.layers.{i}.self_attn{suffixes[pn]}")
            )

        return resolve

    @staticmethod
    def _cxa_entry_req_view(entry: Any) -> Any | None:
        """V4 surface entries nest the request view under ``.req_metadata``."""
        return None if entry is None or entry.req_metadata is None else entry.req_metadata

    def _cxa_ratios_list(self) -> list[int]:
        """Per-step python ratios for the metadata loop (base reads the config
        ScriptObject; V4.1 overrides with a first-use snapshot — see
        ``DeepseekV41XliteModel._cxa_static_tables``)."""
        return list(self.xlite_config.compress_ratios)

    def _cxa_source_layer(self) -> int:
        """Flat-default source: the first ratio==4 layer."""
        compress_ratios = self._cxa_ratios_list()
        c4 = next((i for i, r in enumerate(compress_ratios) if r == 4), None)
        if c4 is None:
            raise RuntimeError("xlite V4: no compress_ratio==4 layer to source CXA metadata from")
        return c4

    def _cxa_layer_source(self, i: int) -> int:
        """Layer i's row source: template per distinct ratio>0; ratio==0 layers own their row."""
        compress_ratios = list(self.xlite_config.compress_ratios)
        if compress_ratios[i] == 0:
            return i  # independent swa pool: the whole row is the layer's own
        return next(j for j, r in enumerate(compress_ratios) if r == compress_ratios[i])

    def _cxa_swa_own(self, i: int) -> bool:
        """V4: same-ratio layers share one attention group, so the source's SWA is correct."""
        return False

    def _cxa_required_planes(self) -> tuple[str, ...]:
        """Planes that must exist on the source layer."""
        return self._CXA_PLANE_ORDER

    def _cxa_plane_slot_args(self, pn: str, ratio: int) -> tuple[int, int]:
        """(mapping ratio, storage block_size) for a per-block plane.

        V4 maps at the plane's own storage granularity: the compress_kv plane at
        the layer's ratio, the indexer_k plane at fixed ratio 4; storage block
        sizes come from the plane's pool un-scaled.
        """
        if pn == "compress":
            return ratio, self._cxa_block_sizes[2]
        return 4, self._cxa_block_sizes[1]  # indexer

    def _cxa_indexer_gated(self, i: int) -> bool:
        """True when layer i's indexer plane must stay empty."""
        return list(self.xlite_config.compress_ratios)[i] != 4

    # compressor_metadata op slot format: FLAT = 1-D "blockId*blockSize + offset"
    # rows — the only layout the CXA C++ compressor reads.
    _CXA_COMPRESSOR_SLOT_FORMAT_FLAT = 1

    def _cxa_rope_table_view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The source layer's full rope cache pair, viewed ``[rows, rope_dim]``.

        Sole input contract of the ``compressor_metadata`` op: it gathers
        compressed-row rope values from this table. The C++ compressor derives its
        rope from the layer's ``freqsCis`` directly, so the gathered outputs are
        unused here — the table only supplies shape/dtype/addressing (any layer's
        registered full cache qualifies; the source layer's is the same object the
        native path passes for its ratio).
        """
        cached = getattr(self, "_cxa_rope_tables", None)
        if cached is None:
            layers, _ = self._get_layers_and_model_prefix()
            rope = layers[self._cxa_source_layer()].self_attn.rotary_emb
            cached = (
                rope.full_rope_cos.view(rope.full_rope_cos.shape[0], rope.full_rope_cos.shape[-1]),
                rope.full_rope_sin.view(rope.full_rope_sin.shape[0], rope.full_rope_sin.shape[-1]),
            )
            self._cxa_rope_tables = cached
        return cached

    def _cxa_op_rope_scratch(
        self, rows: int, rope_dim: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared cos/sin scratch pair for the compressor_metadata op's unused outputs.

        Overwritten by every op call on the forward stream; nothing reads them
        (the C++ compressor ropes from ``freqsCis``), so one pair serves all calls.
        Sized to the largest ``rows`` seen so far; callers pass ``[:rows]`` views.
        """
        cached = getattr(self, "_cxa_op_rope_scratch_pair", None)
        if cached is None or cached[0].shape[0] < rows:
            cached = (
                torch.zeros(rows, rope_dim, dtype=dtype, device=self.device),
                torch.zeros(rows, rope_dim, dtype=dtype, device=self.device),
            )
            self._cxa_op_rope_scratch_pair = cached
        return cached


    def _cxa_op_slot_mapping(
        self,
        plane_key: str,
        layer_idx: int,
        block_table: torch.Tensor,
        ratio: int,
        block_size: int,
        cu_seqlens: torch.Tensor,
        meta: AttnMetaV2,
        num_reqs: int,
        rows_cap: int,
    ) -> torch.Tensor:
        """Per-block slot mapping of a compressed cache via the native op.

        One kernel replaces the former python searchsorted chain: the op runs the same
        ``((startPos+seqLen)/r) - (startPos/r)`` block-count arithmetic per
        request on device and scatters FLAT ``blockId*bs + offset`` slots, reading
        ``cu_seqlens``/``cached_lens`` — the same values the C++ derives
        nTotalBlocks from on host. The op writes exactly ``total`` valid rows
        (numRows = valid = Σ block-count, no -1 padding: the op's internal count
        matches this host count), and the C++ reads ``shape[0]`` of the indexer
        row as nTotalBlocks, so the row is cut to the exact host-computed count.

        The op's tiling derives ``numRows`` from the output tensors' shape[0]
        and asserts the three out shapes agree, so all three are passed as
        ``[:total]`` views (shape[0] == total). The persistent buffers stay
        max-sized; the views are stream-ordered — each step's op launch
        overwrites them before the C++ forward consumes them.

        12-17: results are memoized within the step on
        ``(block_table ptr, ratio, block_size)`` — every other input
        (cu_seqlens/cached_lens/num_reqs) is per-step constant, so sources
        aliasing one pool's block table share one op launch instead of
        re-dispatching an identical aclnnCompressorMetadata per plane row.
        The memo dict is reset by :meth:`_build_cxa_attn_meta` each step
        (the underlying vllm buffers are rewritten in place across steps).
        """
        memo = getattr(self, "_cxa_slot_memo", None)
        if memo is None:
            memo = self._cxa_slot_memo = {}
        key = (block_table.data_ptr(), ratio, block_size)
        hit = memo.get(key)
        if hit is not None:
            return hit
        total = sum(((cl + q) // ratio) - (cl // ratio) for cl, q in zip(meta.cached_lens_cpu, meta.lens_cpu))
        if total <= 0:
            return self._cxa_empty_plane
        # PROBED (12-17, benchmark_work/probes/probe_aclnn_zero_bt.py): the
        # shared aclnnCompressorMetadata kernel emits the -1 sentinel for every
        # slot whose physical block id is 0 (all four probe shapes mismatched
        # the reference). The guard that routed dummy/fresh shapes to the
        # python reference was removed after the 94.28 verification showed the
        # dummy-path writes are benign regardless of the slot value (the guard
        # mapped them to block-0 rows — the pool head — with no degradation;
        # the op's -1 maps them to the pool tail). Full op coverage: the guard
        # only ever shielded shapes that empirically never corrupt.
        slot_buffers = getattr(self, "_cxa_slot_buffers", None)
        if slot_buffers is None:
            slot_buffers = self._cxa_slot_buffers = {}
        key = (plane_key, layer_idx)
        slot_buf = slot_buffers.get(key)
        if slot_buf is None or slot_buf.shape[0] < total:
            slot_buf = torch.zeros(max(total, rows_cap), dtype=torch.int32, device=self.device)
            slot_buffers[key] = slot_buf
        cos_in, sin_in = self._cxa_rope_table_view()
        cos_out, sin_out = self._cxa_op_rope_scratch(max(total, rows_cap), cos_in.shape[-1], cos_in.dtype)
        torch.ops._C_ascend.compressor_metadata_out(
            cos_in,
            sin_in,
            cu_seqlens.to(torch.int32),
            meta.cached_lens[:num_reqs].to(torch.int32),
            block_table.to(torch.int32),
            block_size,
            self._CXA_COMPRESSOR_SLOT_FORMAT_FLAT,
            ratio,
            num_reqs,
            cos_out[:total],
            sin_out[:total],
            slot_buf[:total],
        )
        result = slot_buf[:total]
        memo[key] = result
        return result

    def _cxa_cxx_derive_planes(self) -> tuple[str, ...]:
        """Planes whose FLAT slots the C++ PrepareAttn derives on device.

        V4 keeps the python aclnnCompressorMetadata feed; the V4.1 override
        hands compress/indexer to the compressor_slot kernel instead.
        """
        return ()


class DeepseekV41XliteModel(DeepseekV4XliteModel):
    """xlite adapter for DeepSeek-V4.1-Flash (CXA + engram).

    V4.1 overrides the V4-family deltas:
      * ratios {0,1,2} only (no ratio==4) — the indexer is role-driven; index-K is
        derived from the shared compressor latent via ``wk`` + ``k_norm``.
      * ratio-1 compressor bypass — bf16 ``wkv``/``norm`` only (no gate/state/ape).
      * engram layers run an engram gate on the residual (per-task ``engram_rows``/
        ``engram_mask`` inputs on ``forward_v2``).
      * role-driven KV planes — source layers own ``long_kv_cache``/``indexer.k_cache``/
        ``state_cache``; consumers alias them. ``indexer_state`` is always empty.
      * ``hc_collapse`` instead of an hc_head (done in C++).
    """

    _supported_architectures = ["DeepseekV41ForCausalLM"]

    _n_hash_layers_default = 0

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        # Topk-routed everywhere: no dense layers, no hash routing.
        xlite_config.n_dense_layers = 0

        # Role semantics: kv_source owns the compressor + long_kv write; index_source the
        # indexer; kv_source ∧ index_source the index-K (wk/k_norm).
        kv_sources = list(getattr(hf_config, "kv_source_layer_ids", []) or [])
        index_sources = list(getattr(hf_config, "index_source_layer_ids", []) or [])
        candidate_source = int(getattr(hf_config, "candidate_source_layer_id", -1))
        engram_layers = list(getattr(hf_config, "engram_layer_ids", []) or [])
        n_layers = xlite_config.n_layers

        def _latest_source(layer_idx: int, sources: list[int]) -> int:
            s = -1
            for src in sources:
                if src <= layer_idx:
                    s = src
                else:
                    break
            return s

        roles: list[V41LayerRole] = []
        for i in range(n_layers):
            kv_src = _latest_source(i, kv_sources)
            idx_src = _latest_source(i, index_sources)
            is_kv = i in kv_sources
            is_idx = i in index_sources
            engram_slot = engram_layers.index(i) if i in engram_layers else -1
            r = V41LayerRole()
            r.kv_source_layer = kv_src
            r.index_source_layer = idx_src
            r.is_kv_source = is_kv
            r.is_index_source = is_idx
            r.is_candidate_source = i == candidate_source
            r.uses_candidate_filter = idx_src > candidate_source if candidate_source >= 0 else False
            r.engram_slot = engram_slot
            roles.append(r)
        xlite_config.v41_roles = roles
        xlite_config.engram_layer_ids = engram_layers
        # The engram glue joins producer streams with wait_stream(); under the
        # forward thread those temporary events can die while their records are
        # still device-pending, which corrupts the driver's event state machine
        # (see _install_safe_event_destruction). Armed once, process-wide, only
        # when engram layers exist.
        if engram_layers:
            _install_safe_event_destruction()
        # The indexer (C8) rides the index_source roles, not the ratios; the int8
        # index-K + scale live together in one plane (no separate 6th scale plane).
        xlite_config.index_c8_mask = [r.is_index_source for r in roles]

    def _build_model(self) -> None:
        super()._build_model()
        # fp32 gate (like gate_bias): bf16 logits flip expert sets vs native — the top-k
        # margins sit below the bf16 grid noise.
        layers, _ = self._get_layers_and_model_prefix()
        mlp_prefix = self._decoder_layer_mlp_module
        self.xlite_model.gate = get_layer_weights(
            layers,
            f"{mlp_prefix}.gate.weight",
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        self.xlite_model.tid2eid = []  # topk-routed everywhere, no hash tables

    def _bind_compressor_and_indexer(self, layers: Sequence[nn.Module], indexer_mask: list[bool]) -> None:
        """Bind compressor + indexer weights (V4.1: role-driven, ratio-1 bypass, derived index-K)."""
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        roles = list(xlite_config.v41_roles)
        compress_ratios = list(xlite_config.compress_ratios)[: len(layers)]
        kv_mask = [r.is_kv_source for r in roles]  # owns compressor + long_kv write
        owns_k_mask = [r.is_kv_source and r.is_index_source for r in roles]  # owns wk/k_norm
        ratio2_mask = [r.is_kv_source and compress_ratios[i] == 2 for i, r in enumerate(roles)]

        # Compressor (kv_source layers only; NO ape). ratio2: fp32 wkv/wgate + state;
        # ratio1: bf16 wkv only (bypass, no gate/state). comp_w_kv is the one per-layer
        # weight — its dtype follows the ratio; the rest are single masked calls.
        def _comp_w_kv_proc(i: int) -> Callable[[torch.Tensor], torch.Tensor]:
            return (
                (lambda w: w.to(torch.float32).contiguous())
                if ratio2_mask[i]
                else (lambda w: w.to(torch.bfloat16).contiguous())
            )

        xlite_model.comp_w_kv = [
            (
                get_layer_weights([layers[i]], "self_attn.compressor.wkv.weight", post_fn=_comp_w_kv_proc(i))[0]
                if kv_mask[i]
                else torch.empty(0, dtype=torch.float32)
            )
            for i in range(len(layers))
        ]
        xlite_model.comp_w_gate = get_layer_weights(
            layers,
            "self_attn.compressor.wgate.weight",
            mask=ratio2_mask,
            post_fn=lambda w: w.to(torch.float32).contiguous(),
        )
        xlite_model.comp_norm = get_layer_weights(
            layers, "self_attn.compressor.norm.weight", mask=kv_mask, post_fn=self._apply_norm
        )
        # No ape / no idxComp in V4.1; empty per-layer placeholders keep the C++ size
        # checks happy (the kernels are nullptr-gated).
        xlite_model.comp_ape = [torch.empty(0, dtype=torch.float32) for _ in range(len(layers))]
        xlite_model.idx_comp_ape = [torch.empty(0, dtype=torch.float32) for _ in range(len(layers))]
        xlite_model.idx_comp_w_kv = [torch.empty(0, dtype=torch.float32) for _ in range(len(layers))]
        xlite_model.idx_comp_w_gate = [torch.empty(0, dtype=torch.float32) for _ in range(len(layers))]
        xlite_model.idx_comp_norm = [torch.empty(0, dtype=torch.bfloat16) for _ in range(len(layers))]

        # Indexer: index_source layers own weights_proj; owns_k layers additionally own
        # wk + k_norm (plain bf16 Linears, bypassing init_matmul_weights).
        xlite_model.idx_w_k = get_layer_weights(
            layers,
            "self_attn.indexer.wk.weight",
            mask=owns_k_mask,
            post_fn=lambda w: w.to(torch.bfloat16).contiguous(),
        )
        xlite_model.idx_k_norm = get_layer_weights(
            layers, "self_attn.indexer.k_norm.weight", mask=owns_k_mask, post_fn=self._apply_norm
        )
        xlite_model.idx_weights_proj = get_layer_weights(
            layers, "self_attn.indexer.weights_proj.weight", mask=indexer_mask
        )

    def _bind_hc_head(self, model_prefix: str) -> None:
        """V4.1 has no transformer-level MHC head (ends with hc_collapse, done in C++)."""

    def _bind_engram(self, layers: Sequence[nn.Module], model_prefix: str) -> None:
        # Engram weights per engram_layer_ids position: wkv W8A8, q/k bf16, rotation a
        # model-level buffer read off the runnable.
        engram_layers = list(self.xlite_config.engram_layer_ids)
        if engram_layers:
            engram_layer_modules = [layers[i] for i in engram_layers]
            self.init_matmul_weights(engram_layer_modules, "engram_wkv", "engram.wkv")
            xlite_model = self.xlite_model
            xlite_model.engram_q_weight = get_layer_weights(
                engram_layer_modules,
                "engram.q_weight",
                post_fn=lambda w: w.to(torch.bfloat16).contiguous(),
            )
            xlite_model.engram_k_weight = get_layer_weights(
                engram_layer_modules,
                "engram.k_weight",
                post_fn=lambda w: w.to(torch.bfloat16).contiguous(),
            )
            rotation = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.engram_rotation")
            # `engram_rotation_config` lives on the TOP-LEVEL config.json (hf_config),
            # not on text_config — normalize_deepseek_v41_config writes it to hf_config
            # and the released checkpoint only carries it at the root. Falling back
            # through hf_text_config to hf_config keeps the rotated-QuaRot checkpoints
            # (optional/quarot.safetensors present) bound instead of silently binding
            # empty, which leaves the C++ engram gate scoring on the rotated basis
            # (sigmoid saturation, ~14x L1 injection blowup on repeated prefixes).
            rot_cfg = (
                getattr(self.hf_text_config, "engram_rotation_config", None)
                or getattr(self.vllm_config.model_config.hf_config, "engram_rotation_config", None)
                or {}
            )
            if rotation is not None and rot_cfg.get("value_projection_rotated", False):
                xlite_model.engram_rotation = rotation.to(torch.float32).contiguous()
            else:
                xlite_model.engram_rotation = torch.empty(0, dtype=torch.float32)

    # ----- KV cache: vllm per-plane pools -> xlite CXA tuple (V4.1 plane paths) -----

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        """Build the per-layer CXA tuple for V4.1.

        Plane order ``(indexer_state, indexer_k, compress_kv, state, swa_kv[, scale])``:
        ``indexer_state`` always empty; ``indexer_k`` a ``(k, scale)`` tuple on owning
        layers, aliased by consumers; ``compress_kv`` = ``long_kv_cache``; ``state`` on
        ratio-2 kv_source layers only; ``swa_kv`` per-layer.
        """
        layers, _ = self._get_layers_and_model_prefix()
        compress_ratios = list(self.xlite_config.compress_ratios)
        roles = list(self.xlite_config.v41_roles)
        n_layers = self.xlite_config.n_layers
        out: list[tuple[torch.Tensor, ...]] = []
        for i, layer in enumerate(layers[:n_layers]):
            ratio = compress_ratios[i] if i < len(compress_ratios) else 0
            role = roles[i] if i < len(roles) else None
            swa = self._unwrap_cache(layer.self_attn.dsa_attn.swa_cache_layer.kv_cache)
            # long_kv_cache exists only on kv_source layers; the alias is not mirrored
            # onto consumers, so bind the source's cache explicitly.
            if role is not None and role.is_kv_source:
                compress = self._unwrap_cache(layer.self_attn.long_kv_cache.kv_cache)
            elif role is not None and role.kv_source_layer >= 0:
                compress = self._unwrap_cache(layers[role.kv_source_layer].self_attn.long_kv_cache.kv_cache)
            else:
                compress = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            # owns_k layers own the k_cache; consumer index_source layers alias the
            # kv_source's (index_k must be non-empty on every is_index_source layer —
            # consumers also run TopK on it).
            indexer_k: torch.Tensor
            indexer_scale: torch.Tensor | None = None
            if role is not None and role.is_index_source:
                src = layer if role.is_kv_source else layers[role.kv_source_layer]
                ik = self._unwrap_cache(src.self_attn.indexer.k_cache.kv_cache)
                if isinstance(ik, (tuple, list)):
                    indexer_k, indexer_scale = ik[0], ik[1]
                else:
                    indexer_k = ik
            else:
                indexer_k = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            # compressor state exists only on ratio-2 kv_source layers (ratio-1 bypass has none).
            if ratio == 2 and role is not None and role.is_kv_source:
                state = self._unwrap_cache(layer.self_attn.compressor.state_cache.kv_cache)
            else:
                state = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            indexer_state = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            if indexer_scale is not None:
                out.append((indexer_state, indexer_k, compress, state, swa, indexer_scale))
            else:
                out.append((indexer_state, indexer_k, compress, state, swa))
        return out

    # ----- Engram: per-request lookup rows + token mask for the engram gate -----

    def _before_forward(
        self, rt: Runtime, num_tokens: int
    ) -> tuple[list[torch.Tensor], torch.Tensor] | None:
        """Collect this step's engram gate inputs (lookup rows + token mask).

        The V2 path bypasses ``model.forward``, so drive ``model_state.prepare_engram()``
        (the low-level ``prepare_engram(input_ids, positions)`` omits the pre-gathered
        inputs and would leave the gate disabled). Returns the per-engram-layer lookup
        rows and the int32 token mask for ``forward_v2(..., engram_rows=, engram_mask=)``:
        the native side owns them with the submitted task and the forward thread stages
        them into the runtime slot at consumption time, so back-to-back steps cannot
        overwrite a queued task's inputs (the host-side publish race). ``None`` — engram
        off, or inputs never gathered this step (e.g. a keepalive dummy) — submits the
        task without engram inputs. Buffers are capacity-sized; slice to this step's
        tokens.
        """
        engram_layer_ids = list(self.xlite_config.engram_layer_ids)
        # Release deferred NPU events (see _install_safe_event_destruction)
        # once the device has passed their records; runs every step on the
        # forward thread, and native-segment deaths are swept by the next
        # decode step in mixed mode.
        _sweep_deferred_events()
        if not engram_layer_ids:
            return None
        # Cross-rank caller gate (XLITE_FWD_DP_GATE): prepare_engram() below launches this
        # step's engram collectives (lookup gather / EP A2A) from THIS python thread, while
        # the model's own collectives run on the fwd thread. The two issuer threads must
        # interleave identically on every rank or the aiv collectives' exact-generation
        # rendezvous pairs a gather's flag with a unit's and wedges/corrupts. The C++ side
        # holds this thread until every rank's fwd thread has returned from the previous
        # unit's handler (i.e. that unit's collectives are fully enqueued), pinning one
        # uniform per-communicator launch sequence. No-op unless the gate is on.
        # The wait spins in PYTHON on the non-blocking C++ probe: the probe binding is
        # pure C++ (no python C-API) because the fwd-thread glue can reach this path
        # with a detached thread state, where any GIL release inside the binding
        # aborts the interpreter (run-9). time.sleep releases the GIL natively, so
        # the fwd thread can run its python glue between device launches while this
        # gate waits (a C-API GIL release in the binding held it and froze the fwd
        # thread mid-handler — the run-8 wedge).
        while not rt.fwd_gate_caller_probe():
            time.sleep(5e-4)
        model_state = getattr(self.npu_runner, "model_state", None)
        prepare_engram = getattr(model_state, "prepare_engram", None) if model_state is not None else None
        graph_inputs: dict = prepare_engram() if prepare_engram is not None else {}
        # Retire marker: this step's engram collectives (torch PGHCCL all-gathers with
        # their single-flag IPC notify fences on the offload stream) just went into
        # flight. Recording on the caller stream gives the NEXT step's caller gate a
        # non-blocking completion probe (no stream sync): it must not arm new fences
        # while these are unconsumed — two in-flight instances coalesce their fires on
        # one notify flag and the later fence's waiter starves device-side (the
        # batch-boundary wedge: the caller had run two steps of fence-ahead).
        rt.record_caller_retire(torch.npu.current_stream().npu_stream)  # type: ignore[attr-defined]
        lookups: dict = graph_inputs.get("engram_lookups", {})
        token_mask: torch.Tensor = graph_inputs.get("engram_mask")
        if not lookups or token_mask is None:
            return None
        return (
            [lookups[lid][:num_tokens] for lid in engram_layer_ids],
            token_mask[:num_tokens].to(torch.int32),
        )

    # ----- CXA builder hooks: V4.1 role-driven deltas (no ratio==4 source) -----

    # V4.1's DSA surface suffixes (orig-style exact keys; indexer_state absent).
    _CXA_PLANE_SUFFIXES = {
        "indexer_state": ".indexer.compressor.state_cache",
        "indexer": ".indexer.k_cache",
        "compress": ".long_kv_cache",
        "state": ".compressor.state_cache",
        "swa": ".swa_cache",
    }

    @staticmethod
    def _cxa_entry_req_view(entry: Any) -> Any | None:
        """V4.1 surface entries ARE the request views (no ``.req_metadata`` nesting)."""
        return entry

    def _cxa_static_tables(self):
        """Static per-layer tables snapshotted to python lists (12-18).

        The per-step metadata loop otherwise round-trips the config ScriptObject
        ~200×/step (``compress_ratios[i]``, ``v41_roles[i].kv_source_layer`` /
        ``is_index_source`` / the ``is_kv_source`` scan — each a C++ attr
        dispatch through the ``_Fwd`` proxy) ≈ the post-Phase-C tail block
        (py-spy: ``_Fwd.__get__`` self-time under ``_build_cxa_attn_meta``).
        Everything cached here is model-static (fixed by _build_model_config).
        """
        cached = getattr(self, "_cxa_tables", None)
        if cached is None:
            roles = self.xlite_config.v41_roles
            cached = self._cxa_tables = (
                list(self.xlite_config.compress_ratios),
                [r.kv_source_layer for r in roles],
                [bool(r.is_index_source) for r in roles],
                [i for i, r in enumerate(roles) if r.is_kv_source],
            )
        return cached

    def _cxa_source_layer(self) -> int:
        """Flat-default source: the first kv_source layer."""
        kv_sources = self._cxa_static_tables()[3]
        if not kv_sources:
            raise RuntimeError("xlite V4.1: no kv_source layer to source CXA metadata from")
        return kv_sources[0]

    def _cxa_layer_source(self, i: int) -> int:
        """Layer i's row source: the latest kv_source at or below i; ratio==0 layers own their row."""
        tables = self._cxa_static_tables()
        if tables[0][i] == 0:
            return i  # independent pool: the whole row is the layer's own
        src = tables[1][i]
        if src < 0:
            raise RuntimeError(f"xlite V4.1: layer {i} has no kv_source at or below it")
        return src

    def _cxa_swa_own(self, i: int) -> bool:
        """V4.1: every layer owns a distinct SWA pool — consumers MUST use their own SWA
        block_table (the source's block_id indexes the source's group and would clobber
        another layer's entries)."""
        return True

    def _cxa_required_planes(self) -> tuple[str, ...]:
        """Only SWA is guaranteed on the source; indexer_state does not exist in V4.1."""
        return ("swa",)

    def _cxa_plane_slot_args(self, pn: str, ratio: int) -> tuple[int, int]:
        """(mapping ratio, storage block_size) — V4.1 storage units: the long_kv/indexer
        block_size = config_block_size // ratio, mapped at the layer's own ratio."""
        idx = 2 if pn == "compress" else 1
        return ratio, self._cxa_block_sizes[idx] // max(1, ratio)

    def _cxa_indexer_gated(self, i: int) -> bool:
        """The indexer rides the index_source role, not the ratios."""
        return not self._cxa_static_tables()[2][i]

    def _cxa_ratios_list(self) -> list[int]:
        """Cached python ratios (the per-step metadata loop reads this once)."""
        return self._cxa_static_tables()[0]

    def _cxa_cxx_derive_planes(self) -> tuple[str, ...]:
        """V4.1 hands compress/indexer FLAT slots to the C++ PrepareAttn derivation
        (compressor_slot kernel): the python aclnnCompressorMetadata feed blocks the
        host ~0.85ms per dispatch inside the aclnn call — 8 dispatches/step were the
        dominant inter-step tail block. XLITE_CXX_COMP_SLOT=0 reverts to the feed.
        """
        cached = getattr(self, "_cxa_cxx_slot_planes", None)
        if cached is None:
            cached = () if os.environ.get("XLITE_CXX_COMP_SLOT", "1") == "0" else (
                "compress",
                "indexer",
            )
            self._cxa_cxx_slot_planes = cached
        return cached


class MiniMaxM2XliteModel(StandardXliteModel):
    """xlite adapter for MiniMax M2 architectures."""

    _supported_architectures: Sequence[str] | str = ["MiniMaxM2ForCausalLM"]
    _decoder_layer_mlp_module: str = "block_sparse_moe"

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.rope_head_dim = hf_config.rotary_dim
        xlite_config.n_dense_layers = 0
        xlite_config.n_routed_experts = hf_config.num_local_experts
        xlite_config.n_shared_experts = 0
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.intermediate_size
        xlite_config.norm_topk_prob = True
        xlite_config.qk_norm_full = True
        xlite_config.scoring_func = ScoringFuncSigmoid


def get_adapter_xlite_model(npu_runner: XliteModelRunner, vllm_config: VllmConfig) -> XliteModelBase:
    """Look up and initialize the appropriate xlite model adapter based on the architecture specified in vLLM config and
    the runnable model.

    Args:
        npu_runner (XliteModelRunner): The NPU model runner instance.
        vllm_config (VllmConfig): Runtime configuration for model execution.

    Raises:
        ValueError: If the model architecture is not supported by xlite.

    Returns:
        XliteModelBase: An initialized xlite model adapter ready for inference.
    """
    architecture = vllm_config.model_config.architectures[0]
    if not (strategy_class := _architecture_strategy_map.get(architecture)):
        raise ValueError(f"{architecture} not supported!")
    return strategy_class(npu_runner, vllm_config)


class XliteWrapper:
    """A graph-based wrapper that dispatches between xlite and runnable paths.

    Since v0.28.0, batches are routed by token count (max across DP ranks) instead of the batch attention state:
    batches within the preallocated budget (:attr:`max_tokens`, sized by ``full_mode``) run on xlite, others fall
    back to the native runnable.
    """

    def __init__(self, npu_runner: XliteModelRunner, vllm_config: VllmConfig, device: torch.device) -> None:
        """Initialize xlite runtime, model tensors, and hidden-state workspace.

        Args:
            npu_runner (XliteModelRunner): The native NPU model runner.
            vllm_config (VllmConfig): Runtime configuration for execution.
            device (torch.device): The device to initialize the xlite model on.

        Raises:
            ValueError: If xlite runtime tensor-pool initialization fails.
        """
        self.npu_runner: XliteModelRunner = npu_runner
        self.npu_runnable: nn.Module = npu_runner.fallback_model
        self.device = device
        # tag for XLITE_STEP_DEBUG per-rank routing logs
        self._xlite_rank_tag = str(torch.distributed.get_rank())
        # `full_mode` only sizes the token budget (see the comment in `StandardXliteModel._build_config`).
        self.full_mode: bool = get_ascend_config().xlite_graph_config.full_mode
        self.data_parallel_size = vllm_config.parallel_config.data_parallel_size
        self._is_dummy_batch: bool = False

        WeightUtils.set_dummy(torch.empty(1, device=device, dtype=vllm_config.model_config.dtype))
        self.adapter_xlite_model = get_adapter_xlite_model(npu_runner, vllm_config)  # python adapter instance
        self.xlite_model = self.adapter_xlite_model.xlite_model  # xlite C++ model instance
        # Adapters expose either one shared rope table (most models) or per-layer tables
        # (V4/V4.1: YaRN scaling differs by layer). Normalize to the list shape the
        # forward bindings take; a single-table list is broadcast per layer in C++.
        rope_cache = self.adapter_xlite_model.rope_cossin_cache
        self.freq_cis = list(rope_cache) if isinstance(rope_cache, (list, tuple)) else [rope_cache]
        xlite_config = self.adapter_xlite_model.xlite_config
        self.xlite_rt = Runtime(
            devid=device.index,
            size=0,
            rank=torch.distributed.get_rank(),
            tp_size=xlite_config.def_tp_size,
            dp_size=xlite_config.def_dp_size,
            moe_tp_size=xlite_config.moe_tp_size,
            moe_ep_size=xlite_config.moe_ep_size,
        )
        # The xlite token budget: batches with more tokens (max across DP ranks) are routed to the native runnable.
        self.max_tokens = xlite_config.max_m
        self.hidden_states = torch.empty(
            self.max_tokens, xlite_config.hidden_size, device=self.device, dtype=self.adapter_xlite_model.dtype
        )
        # One [max_tokens, hidden_size] capture buffer per aux layer baked into the xlite
        # config (see `StandardXliteModel._build_model_config`); empty = capture disabled.
        self.aux_hidden_state_layers: tuple[int, ...] = tuple(xlite_config.aux_layer_ids)
        self.aux_hidden_states: list[torch.Tensor] = [
            torch.empty(
                self.max_tokens, xlite_config.hidden_size, device=self.device, dtype=self.adapter_xlite_model.dtype
            )
            for _ in self.aux_hidden_state_layers
        ]
        # Persistent one-token batch for DP dummy runs (`dummy_batch`): constant, allocated once.
        self._dummy_attn_metadata = self._init_dummy_metadata(xlite_config)

        # init_tensor_pool_for: xlite >= 0.2.0rc8; older xlite: plain pool + process-wide HCCL_BUFFSIZE
        if hasattr(self.xlite_model, "init_tensor_pool_for"):
            ret = self.xlite_model.init_tensor_pool_for(self.xlite_rt)
        else:
            rt_pool_size = self.xlite_model.get_tensor_pool_size()
            if torch.distributed.get_rank() == 0:
                logger.info("xlite runtime pool size: %s MB", rt_pool_size)
            ret = self.xlite_rt.init_tensor_pool(rt_pool_size)
        if ret != 0:
            raise ValueError("xlite wrapper init failed! see the xlite log above")

    def __del__(self) -> None:
        self.npu_runner = None  # type: ignore[assignment]
        self.npu_runnable = None  # type: ignore[assignment]
        # __init__ may have failed before the adapter was created; go through __dict__ so a
        # half-constructed wrapper does not hit __getattr__ and mask the original error.
        if (adapter := self.__dict__.get("adapter_xlite_model")) is not None:
            adapter.npu_runner = None  # type: ignore[assignment]
            adapter.xlite_model = None  # type: ignore[assignment]

    def __getattr__(self, key: str) -> Any:
        """Proxy unknown attributes to the wrapped runnable model.

        Args:
            key (str): The attribute name requested by the caller.

        Raises:
            AttributeError: If neither wrapper nor runnable has the attribute.

        Returns:
            Any: Attribute value resolved from the runnable.
        """
        try:
            return getattr(self.npu_runnable, key)
        except Exception as e:  # runnable may raise various exceptions
            raise AttributeError(f"{self.__class__.__name__} object has no attribute {key}") from e

    def register_kv_caches(self, kv_caches: XliteLayerCaches | list[Any]) -> None:
        """Register KV cache references used by xlite runtime.

        Mapping form: per-layer cache views keyed by layer index, then cache name (the
        runner contract of the mainline adapters). Flat-list form: what the DeepSeek
        V4/V4.1 adapters receive; they rebuild their CXA tuples from their own cache
        layers and ignore the views themselves.
        """
        # The flat-list form is the DeepSeek V4/V4.1 adapter contract; everything else
        # must be the name-keyed mapping.
        if not isinstance(kv_caches, Mapping | list):
            raise TypeError("xlite: adapters register caches from the runner's per-layer name-keyed views or a flat per-layer list")
        self.kv_caches = self.adapter_xlite_model.extract_kv_cache(kv_caches)
        logger.info_once("xlite: registered kv caches: %s", _TensorRepr(self.kv_caches, max_it=None))

    @property
    def structured_kv_cache(self) -> bool:
        """Whether the active adapter consumes structured per-layer cache views."""
        return self.adapter_xlite_model._structured_kv_cache

    @contextmanager
    def dummy_batch(self) -> Generator[None, None, None]:
        """Mark the enclosed run as a DP dummy batch.

        Idle DP ranks run ``NPUWorker.execute_dummy_batch`` through the xlite forward to keep the DP collectives
        aligned. xlite only requires such a rank to contribute a minimum of one token for one request, so while
        the flag is set the wrapper clamps every request-derived quantity to exactly that. The DP-agreed output
        buffer size is unaffected (see `XliteWrapper.__call__`).
        """
        self._is_dummy_batch = True
        try:
            yield
        finally:
            self._is_dummy_batch = False

    def _init_dummy_metadata(self, xlite_config: Any) -> AttnMetaV2:
        """Build the constant one-token batch used for DP dummy runs (`dummy_batch()`).

        Idle DP ranks run ``NPUWorker.execute_dummy_batch`` through the xlite forward to keep the DP
        collectives aligned; xlite only requires such a rank to contribute one token for one request.
        Its KV write lands on block 0 / slot 0 — not provably free; xlite's kernels have no
        negative-slot skip yet.
        """
        dummy = AttnMetaV2()
        dummy.lens_cpu = [1]
        dummy.cached_lens_cpu = [0]
        dummy.lens = torch.ones(1, dtype=torch.int32, device=self.device)
        dummy.cached_lens = torch.zeros(1, dtype=torch.int32, device=self.device)
        dummy.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        pos_dim = 3 if xlite_config.mrope_section else 1
        dummy.positions = torch.zeros((pos_dim, 1), dtype=torch.int64, device=self.device)
        dummy.slot_mapping = [torch.zeros(1, dtype=torch.int32, device=self.device)]
        dummy.block_tables = [torch.zeros((1, 1), dtype=torch.int32, device=self.device)]
        self._dummy_family_block_table = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        return dummy

    def _common_attn_metadata(self) -> AscendCommonAttentionMetadata:
        """Return the main full-attention group's common attention metadata.

        Homogeneous models keep group 0 exactly as before. Hybrid adapters (KDA may own group 0)
        select the group that owns the full-attention KV cache via `_select_main_common_group`.
        """
        return self._select_main_common_group(self._common_attn_metadata_by_group(), self._kv_cache_groups())

    def _common_attn_metadata_by_group(self) -> dict[int, AscendCommonAttentionMetadata]:
        """Return the per-group common attention metadata retained by the runner.

        V2 stores one entry per KV cache group under ``model_state._decoder_replay_common_metadata``.
        """
        # model_state may not have run decoder replay init (the base returns early for models
        # without decoder_replay_layers); yield an empty dict instead of AttributeError.
        model_state = getattr(self.npu_runner, "model_state", None)
        if model_state is not None:
            return getattr(model_state, "_decoder_replay_common_metadata", None) or {}
        common = getattr(self.npu_runner, "_decoder_replay_common_metadata", None)
        return {0: common} if common is not None else {}

    def _kv_cache_groups(self) -> list[Any]:
        config = getattr(self.npu_runner, "kv_cache_config", None)
        return list(config.kv_cache_groups) if config is not None else []

    def _select_main_common_group(self, by_group: dict[int, Any], kv_cache_groups: Sequence[Any]) -> Any:
        """Return the main group's common metadata (default: group 0)."""
        if not by_group:
            raise ValueError(
                "xlite: no per-group common attention metadata retained by the runner "
                "(_decoder_replay_common_metadata is empty; decoder replay init has not run)"
            )
        gid, _ = self.adapter_xlite_model._resolve_attn_group_ids(kv_cache_groups)
        if gid not in by_group:
            raise ValueError(
                f"xlite: main group {gid} has no common attention metadata "
                f"(registered groups: {sorted(by_group)}; decoder replay init may not have run)"
            )
        return by_group[gid]

    def _main_block_table(self, common: Any) -> torch.Tensor:
        """Main KV group's kernel-granularity block table via the upstream AttentionGroup mapping."""
        groups = self._kv_cache_groups()
        if not groups:
            raise ValueError("xlite: no KV cache groups available")
        gid, _ = self.adapter_xlite_model._resolve_attn_group_ids(groups)
        for group_list in getattr(self.npu_runner, "attn_groups", None) or []:
            if not group_list or group_list[0].kv_cache_group_id != gid:
                continue
            mapped_sizes = {g.kernel_block_size for g in group_list if g.kernel_block_size is not None}
            assert len(mapped_sizes) <= 1, (
                f"xlite: main group {gid} AttentionGroups disagree on kernel block size: {mapped_sizes}"
            )
            with_mapping = next((g for g in group_list if g.kernel_block_size is not None), None)
            if with_mapping is not None:
                return with_mapping._with_kernel_block_table(common).block_table_tensor
            break
        return common.block_table_tensor

    @staticmethod
    def _mamba_state_table(
        table: torch.Tensor,
        seq_lens: torch.Tensor,
        spec: MambaSpec,
        align: bool,
        num_speculative_blocks: int,
    ) -> torch.Tensor:
        """Resolve each request's active mamba state page using the native align rules."""
        from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

        state_table = mamba_get_block_table_tensor(table, seq_lens, spec, align, num_speculative_blocks)
        return state_table[:, :1].to(dtype=torch.int32).contiguous()

    def _append_extra_block_tables(
        self,
        meta: AttnMetaV2,
        by_group: dict[int, Any],
        kv_cache_groups: Sequence[Any],
        is_dummy: bool,
    ) -> None:
        """Append the extra family block tables to the main-KV slot, verbatim."""
        _, extra_gids = self.adapter_xlite_model._resolve_attn_group_ids(kv_cache_groups)
        if not extra_gids:
            return
        batch = len(meta.lens_cpu)
        attn_groups = getattr(self.npu_runner, "attn_groups", None) or []
        block_tables = getattr(self.npu_runner, "block_tables", None)
        input_block_tables = getattr(block_tables, "input_block_tables", None)
        tables = []
        for gid in extra_gids:
            if is_dummy:
                tables.append(self._dummy_family_block_table)
                continue
            group_list = next(
                (groups for groups in attn_groups if groups and groups[0].kv_cache_group_id == gid),
                None,
            )
            if group_list is None:
                raise ValueError(f"xlite hybrid: extra group {gid} has no AttentionGroup")
            # Extra groups are manager==kernel addressed; remap if one ever gains a kernel expansion.
            assert all(g.kernel_block_size is None for g in group_list), (
                f"xlite hybrid: extra group {gid} gained a kernel block expansion; its table needs mapping"
            )
            group = kv_cache_groups[gid]
            specs = group.kv_cache_specs.values()
            mamba_spec = next((spec for spec in specs if isinstance(spec, MambaSpec)), None)
            if mamba_spec is not None:
                params = group.manager_config.params
                align = bool(params.enable_prefix_caching)
                num_speculative_blocks = int(params.num_speculative_blocks)
                if align:
                    common = by_group.get(gid)
                    table = common.block_table_tensor if common is not None else None
                    if common is not None and table is not None and table.shape[0] >= batch:
                        table = table[:batch]
                        seq_lens = common.seq_lens[:batch].to(dtype=torch.int32)
                    else:
                        if input_block_tables is None or gid >= len(input_block_tables):
                            raise ValueError(f"xlite hybrid: extra group {gid} has no block table")
                        table = input_block_tables[gid][:batch]
                        seq_lens = (meta.cached_lens + meta.lens)[:batch].to(dtype=torch.int32)
                    tables.append(self._mamba_state_table(table, seq_lens, mamba_spec, align, num_speculative_blocks))
                    continue
            if gid in by_group:
                tables.append(by_group[gid].block_table_tensor)
                continue
            # GDN reuse skips follower common metadata; use its gathered block table.
            if input_block_tables is None or gid >= len(input_block_tables):
                raise ValueError(f"xlite hybrid: extra group {gid} has no block table")
            tables.append(input_block_tables[gid])
        # Rebuild from the common main-KV slot so repeated dummy runs stay idempotent.
        meta.block_tables = [*meta.block_tables[:1], *tables]

    def _build_attn_meta(
        self, common: AscendCommonAttentionMetadata, positions: torch.Tensor, is_dummy: bool
    ) -> AttnMetaV2:
        """Assemble the unified common-based attention metadata for one forward step.

        Resolves the DP-dummy constant batch, the per-runner-generation assembly, and the hybrid
        family-table augmentation.
        """
        # DP dummy steps reuse the constant one-token batch; real steps derive from `common`.
        meta = self._dummy_attn_metadata
        if not is_dummy:
            num_reqs = common.num_reqs
            seq_lens_cpu = common.seq_lens_cpu
            query_lens = torch.diff(common.query_start_loc_cpu[: num_reqs + 1])
            # `lens` / `cached_lens` are the only derived tensors; everything else is a view of the
            # runner's buffers — safe because xlite brackets its forward with stream events, so the
            # next step's in-place buffer rewrites are stream-ordered against these reads.
            query_start_loc = common.query_start_loc[: num_reqs + 1]
            lens = query_start_loc[1:] - query_start_loc[:-1]
            cached_lens = torch.clamp(common.seq_lens[:num_reqs] - lens, min=0)
            meta = AttnMetaV2()
            meta.lens_cpu = query_lens.tolist()
            meta.cached_lens_cpu = torch.clamp(seq_lens_cpu[:num_reqs] - query_lens, min=0).tolist()
            meta.lens = lens
            meta.cached_lens = cached_lens
            meta.query_start_loc = query_start_loc
            meta.positions = positions
            meta.slot_mapping = [common.slot_mapping]
            meta.block_tables = [self._main_block_table(common)]
        # Hybrid adapters append their mamba/tail family tables to the common main-KV slot —
        # the constant dummy batch too (its per-family entries are (1,1) zero tables).
        self._append_extra_block_tables(meta, self._common_attn_metadata_by_group(), self._kv_cache_groups(), is_dummy)
        return meta

    def _upgrade_light_surface(self, surface: Any) -> None:
        """Rare native-fallback step: lazily rebuild the full per-group build that
        the light prepare skipped.

        ``XliteLightDeviceMetadata`` only produces 4-field alias entries on
        steady decode steps (the per-group eager derivation chain never runs);
        the native forward of a fallback step consumes the derived fields
        (smla/qli/c2, ...). Scan the surface for any entry carrying
        ``_xlite_upgrade``, run one full build and ``update``-replace every
        layer key in place (the full dict covers all groups, including ones
        whose derived fields this group does not carry directly). No-op when
        no light entries exist.
        """
        if surface is None:
            return
        upgraded = None
        for entry in surface.values():
            upgrade = getattr(entry, "_xlite_upgrade", None)
            if upgrade is not None:
                upgraded = upgrade()
                break
        if upgraded:
            logger.warning_once(
                "xlite surface upgrade: full per-group build ran for a native fallback step "
                "(light prepare's lazy path verified)"
            )
            surface.update(upgraded)

    def __call__(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: Any,
    ) -> XliteForwardResult:
        """Run one forward step through xlite graph or fallback runnable path.

        Args:
            input_ids (torch.Tensor | None): Token IDs for current step.

            positions (torch.Tensor): Position IDs used by attention.
            intermediate_tensors (IntermediateTensors | None): Optional intermediate tensors from pipeline stages.
            inputs_embeds (torch.Tensor | None): Optional external input embeddings (e.g. multimodal/deepstack
                scenarios).
            **model_kwargs (Any): Additional keyword arguments for the runnable.

        Returns:
            XliteForwardResult: Forward outputs from xlite graph or the original runnable implementation.
        """
        forward_context = get_forward_context()
        common = self._common_attn_metadata()
        # Route by token count, max across DP ranks (graph modes hold the bucket-padded count — safe:
        # xlite only requires DP-uniform output rows never smaller than the rank's own token count).
        num_tokens: int
        if (num_tokens := _EXTRA_CTX.max_tokens_across_dp) is None:
            if (dp_metadata := forward_context.dp_metadata) is not None:
                num_tokens = dp_metadata.num_tokens_across_dp_cpu.max().item()
            else:
                num_tokens = common.num_actual_tokens
        if _XLITE_STEP_DEBUG:
            padded_in = (
                input_ids.size(0)
                if input_ids is not None
                else (inputs_embeds.size(0) if inputs_embeds is not None else -1)
            )
            logger.warning(
                "XLITE-STEP rank=%s num_tokens=%d max_tokens=%d actual=%d extra=%s dp_meta=%s"
                " dummy=%s padded_in=%s",
                getattr(self, "_xlite_rank_tag", "?"),
                num_tokens,
                self.max_tokens,
                common.num_actual_tokens,
                _EXTRA_CTX.max_tokens_across_dp,
                forward_context.dp_metadata is not None,
                self._is_dummy_batch,
                padded_in,
            )
        if num_tokens > self.max_tokens:
            if self.full_mode:
                logger.warning_once(
                    "xlite: token number exceeded expected limit (%d >%d), consider opening an issue at %s",
                    num_tokens,
                    self.max_tokens,
                    "https://atomgit.com/openeuler/GVirt",
                )
            if _XLITE_STEP_DEBUG:
                logger.warning(
                    "XLITE-STEP rank=%s FALLBACK-NATIVE num_tokens=%d > max_tokens=%d",
                    self._xlite_rank_tag,
                    num_tokens,
                    self.max_tokens,
                )
            # TEMP-REMOVED (light-prepare decommission, phase 1): with the shim
            # uninstalled every step already runs the full build, so surface
            # entries never carry alias objects; _upgrade_light_surface would be
            # a no-op. The method is kept until the decommission is validated.
            # self._upgrade_light_surface(forward_context.attn_metadata)
            # Native fallback steps carry EP/TP collectives too, so they must count toward
            # the cross-rank forward gate (XLITE_FWD_DP_GATE): without this, the two DP
            # groups' communicator op sequences diverge whenever one group falls back to a
            # native (over-budget) step while the other runs fwd-thread xlite steps. The C++
            # side no-ops unless the gate is on; Begin/End also drain the device around the
            # native forward, matching the fwd-thread-off serialization for this rare path.
            self.xlite_rt.fwd_gate_begin()
            try:
                return self.npu_runnable(input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs)
            finally:
                self.xlite_rt.fwd_gate_end()

        # `input_ids` / `inputs_embeds` length = padded token count = the output rows consumers expect.
        if input_ids is not None:
            num_padded_input_tokens = input_ids.size(0)
        elif inputs_embeds is not None:
            num_padded_input_tokens = inputs_embeds.size(0)
        else:  # defensive: the model always receives at least one of the two
            num_padded_input_tokens = common.num_actual_tokens

        num_actual_tokens = common.num_actual_tokens
        # Rows handed to xlite: the true token count, or exactly one token for a DP
        # dummy batch. The clamp must stay unconditional (before the adapter/unified
        # dispatch): the adapter (CXA) path builds real-size metadata from the DSA
        # dict, and a dummy batch reaching it with `num_actual_tokens` (the real
        # scheduler output the base `_dummy_run` assembles) runs a full-size forward
        # whose DP collectives drag out and, under `--async-scheduling`, widen the
        # cross-step overlap that closes the HCCL deadlock ring.
        num_forward_tokens = 1 if self._is_dummy_batch else num_actual_tokens
        if self._is_dummy_batch:
            # Dummy goes through the adapter first so CXA geometry (5 planes) stays
            # structurally correct; the adapter truncates the token accounting to
            # 1 request / 1 token for the discarded output. Non-CXA adapters return
            # None and the unified common-based dummy assembly takes over.
            xlite_attn_metadata = self.adapter_xlite_model._build_attn_meta(
                forward_context.attn_metadata, positions, num_tokens, common, True
            )
            if xlite_attn_metadata is None:
                xlite_attn_metadata = self._build_attn_meta(common, positions, True)
        else:
            xlite_attn_metadata = self.adapter_xlite_model._build_attn_meta(forward_context.attn_metadata, positions, num_tokens, common)
            if xlite_attn_metadata is None:
                xlite_attn_metadata = self._build_attn_meta(common, positions, False)
        # under DP, `num_tokens` is the max number of tokens across all DP ranks for data alignment
        h = self.hidden_states[:num_tokens]
        curr_stream = torch.npu.current_stream().npu_stream  # type: ignore[attr-defined]
        if curr_stream == 0:
            logger.warning_once(
                "xlite: current stream handle is 0; xlite will fall back to blocking stream synchronization."
            )
        # Adapter pre-forward hook (e.g. V4.1 collects its engram gate inputs here);
        # they ride on the forward task so the forward thread consumes them per task.
        engram_inputs = self.adapter_xlite_model._before_forward(self.xlite_rt, num_forward_tokens)
        engram_rows, engram_mask = engram_inputs if engram_inputs is not None else (None, None)
        if inputs_embeds is None or inputs_embeds.size(0) == 0:
            input_ids = cast(torch.Tensor, input_ids)
            self.xlite_model.forward_v2(
                rt=self.xlite_rt,
                input=input_ids[:num_forward_tokens],
                attn_meta=xlite_attn_metadata,
                kv_cache=self.kv_caches,
                freqs_cis=self.freq_cis,
                output=h,
                aux_outputs=self.aux_hidden_states,
                curr_stream=curr_stream,
                engram_rows=engram_rows,
                engram_mask=engram_mask,
            )
        else:
            inputs_embeds = inputs_embeds[:num_forward_tokens]
            deepstack_input_embeds = getattr(self.npu_runnable, "deepstack_input_embeds", [])
            xlite_deepstack_input_embeds = [
                deepstack_input[: inputs_embeds.size(0)] for deepstack_input in deepstack_input_embeds
            ]
            # `forward_with_inputs_embeds_v2` runs the same layer loops as `forward_v2`
            # (including the V4.1 engram dispatch); the embeds skip the vocab-embedding
            # lookup, everything downstream is identical.
            self.xlite_model.forward_with_inputs_embeds_v2(
                rt=self.xlite_rt,
                input=inputs_embeds,
                attn_meta=xlite_attn_metadata,
                kv_cache=self.kv_caches,
                freqs_cis=self.freq_cis,
                output=h,
                aux_outputs=self.aux_hidden_states,
                curr_stream=curr_stream,
                deepstack_input=xlite_deepstack_input_embeds,
                engram_rows=engram_rows,
                engram_mask=engram_mask,
            )
            # On main, embed_input_ids clears the previous batch before preparing the next one.
            if (
                deepstack_input_embeds
                and vllm_version_is("0.35.0")
                and callable(_clear_stack := getattr(self.npu_runnable, "_clear_deepstack_input_embeds", None))
            ):
                _clear_stack(inputs_embeds.size(0))
        if self.aux_hidden_state_layers:
            return h[:num_padded_input_tokens], [aux[:num_padded_input_tokens] for aux in self.aux_hidden_states]
        return h[:num_padded_input_tokens]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | torch.nn.Module:
        # TODO: consider implementing a custom logits computation path for xlite to avoid falling back to the native
        return self.npu_runnable.compute_logits(hidden_states)  # type: ignore[attr-defined]
