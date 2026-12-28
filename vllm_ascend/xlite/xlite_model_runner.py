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
# This file is a part of the vllm-ascend project.
# Adapted from vllm-project/vllm/vllm/worker/gpu_model_runner.py
#
"""xlite model runner mixin and the MRV2 subclass for `vllm-ascend`"""

from contextlib import AbstractContextManager, contextmanager
from typing import Any, Callable

import os

import torch
import torch.nn as nn
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.utils import is_hidden_state_cache_spec
from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
from vllm_ascend.worker.v2.attn_utils import _get_layer_kv_cache_specs
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.xlite.utils import _TensorRepr
from vllm_ascend.xlite.xlite import XliteWrapper


# TEMPORARY diagnostic hook (revert before commit): with XLITE_STACK_SIG=1,
# SIGUSR1 dumps all-thread python stacks to /tmp/xlite_stacks_<pid>.txt so a
# livelock can be captured without py-spy (unavailable on this host).
if os.environ.get("XLITE_STACK_SIG") == "1" and not os.environ.get("_XLITE_STACK_SIG_ARMED"):
    os.environ["_XLITE_STACK_SIG_ARMED"] = "1"

    def _xlite_dump_stacks(signum, frame):
        try:
            import faulthandler
            import sys as _sys

            with open(f"/tmp/xlite_stacks_{os.getpid()}.txt", "a") as f:
                f.write(f"\n===== SIGUSR1 at {_sys.stderr} pid={os.getpid()} =====\n")
                faulthandler.dump_traceback(file=f, all_threads=True)
        except Exception:
            pass

    import signal

    signal.signal(signal.SIGUSR1, _xlite_dump_stacks)


def _hidden_state_cache_layers(kv_cache_config: KVCacheConfig) -> frozenset[str]:
    """Names of hidden-state-only cache layers (per-layer specs, as the MRV2 reshape reads them)."""
    return frozenset(
        name for name, spec in _get_layer_kv_cache_specs(kv_cache_config).items() if is_hidden_state_cache_spec(spec)
    )


class _LightDSAEntry:
    """xlite-owned per-layer surface entry for decode steps (light prepare).

    The wrapper's req-view reads are pinned to four fields: block_table /
    slot_mapping / num_actual_tokens / query_start_loc — all zero-copy aliases
    of the common metadata.
    ``req_metadata`` nests the entry itself, satisfying both surface
    contracts: V4 (unwraps the nesting) and V4.1 (returns the entry).

    Steady decode steps run on this entry; capture/FULL/rare native fallback
    steps (DP imbalance) have the wrapper call ``_xlite_upgrade`` to lazily
    run the full per-group build and replace it in place.
    """

    def __init__(self, common, shim, build_fn, kwargs):
        self.block_table = common.block_table_tensor
        self.slot_mapping = common.slot_mapping
        self.num_actual_tokens = common.num_actual_tokens
        self.query_start_loc = common.query_start_loc
        self.req_metadata = None
        self._shim = shim
        self._build_fn = build_fn
        self._kwargs = kwargs

    def _xlite_upgrade(self) -> dict[str, Any]:
        return self._shim.full_rebuild(self._build_fn, self._kwargs)


class XliteLightDeviceMetadata(TargetDeviceMetadata):
    """Shim taking over the ``model_state.device_metadata`` slot on A3 (no A5
    packed cache).

    The stock slot is None on A3, so prepare_attn goes straight to the full
    ``build_attn_metadata`` (per-group eager derivation chain, ~200 ops per
    step). This shim only overrides the :meth:`run_build` dispatch: steady
    decode steps take the light construction — the common metadata is built by
    **reusing the original code unchanged** (empty attn_groups skip the group
    loop + the existing ``common_metadata_callback`` hook captures each slot's
    common), and per-layer entries become 4-field alias objects;
    capture/FULL/replay steps run the full
    :meth:`TargetDeviceMetadata.run_build` unchanged. The executor / finish /
    begin_forward machinery is all inherited.

    Rejected alternatives (record): patching the builder instance (large
    upstream signature drift surface) and a switch in attn_utils (external
    file). This design = subclass + the official None slot + the existing
    callback hook; zero changes to the rest of vllm-ascend.
    """

    def __init__(self, model_state, runner: "XliteModelRunner | None" = None):
        super().__init__()
        self._model_state = model_state
        # Backref used only for the runner_enabled dispatch gate: builds made
        # while the native model is the active forward backend (wrapper
        # bypassed) must never take the light path.
        self._runner = runner
        self.light_steps = 0

    def run_build(self, build_fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
        # Light prepare serves only steps whose metadata consumer is the xlite
        # wrapper: the alias entries pin four req-view fields and drop the
        # derived per-layer state (dsa_v41 rope cos/sin tables) that the native
        # model reads. Consumer-based dispatch:
        # - steady serving steps: the wrapper consumes -> light build;
        # - capture/FULL/replay, PCP/DCP, dummy/idle builds and the vllm 0.35
        #   scheduler-realistic warmup -> full build via
        #   ``TargetDeviceMetadata.run_build``.
        # The warmup signal is the current step's request ids, stashed by
        # ``XliteModelRunner.prepare_inputs``: vllm warmup.py builds its
        # synthetic requests with fixed "_warmup" req_id substrings
        # (_v2_mixed_warmup / _context_warmup_ / _step5_dsa_warmup), unlike
        # serving ids (req_<i>_<random_uuid>). TODO(xlite): prefer an explicit
        # upstream "this is a warmup step" marker over the req_id substring
        # once vllm provides one.
        full_graph = bool(kwargs.get("full_graph_mode", False) or kwargs.get("for_cudagraph_capture", False))
        runner = self._runner
        if (
            not full_graph
            and runner is not None
            and runner.runner_enabled
            and self._light_ok(kwargs)
        ):
            return self._light_build(build_fn, **kwargs)
        return super().run_build(build_fn, **kwargs)

    def _is_warmup_build(self) -> bool:
        """True when the current step's scheduled requests carry vllm's warmup
        req_id markers (see :meth:`run_build`). Missing ids keep the light path."""
        runner = self._runner
        req_ids = getattr(runner, "_xlite_step_req_ids", None) if runner is not None else None
        if not req_ids:
            return False
        return any("_warmup" in str(req_id) for req_id in req_ids)

    def _light_ok(self, kwargs: dict[str, Any]) -> bool:
        """Conservatively fall back to the full build on special paths: PCP/DCP/
        replay, any model-specific extra fields, dummy batches, or warmup."""
        return (
            kwargs.get("pcp_context") is None
            and kwargs.get("dcp_local_seq_lens") is None
            and kwargs.get("model_specific_attn_metadata") is None
            and kwargs.get("replay_start") is None
            and kwargs.get("seq_lens_np") is not None
            # Dummy builds bypass the wrapper and run the native model,
            # whose attention layers (dsa_v41 rope) read derived per-layer fields
            # (cos/sin tables) that only the full per-group build produces.
            and not kwargs.get("offload_dummy", False)
            # vllm 0.35 scheduler-realistic warmup steps are indistinguishable
            # from real serving steps except for their synthetic req_id markers
            # (see :meth:`run_build`); their consumer is the native model, so
            # they must take the full build. A client-supplied id containing
            # "_warmup" only costs one full build, never correctness.
            and not self._is_warmup_build()
        )

    def _light_build(self, build_fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
        """Steady decode step: skip build_attn_metadata's per-group loop and
        mirror each slot's common directly from kwargs (the attn_utils L514-556
        construction — every field comes from kwargs), then assemble 4-field
        alias entries. The per-group eager derivation chain no longer runs; the
        decoder-replay side channel is filled here directly (prepare_attn's
        callback used to do exactly this).

        build_fn is NOT called: with empty attn_groups it would only compute
        locals and return an empty dict — zero side effects.
        capture/FULL/replay/PCP/DCP steps go through run_build's full path.
        """
        if self._failed:
            raise RuntimeError("Metadata producer failed; recreate the target model state before retry")
        if self.executor.submission_in_flight or self._tasks:
            raise RuntimeError("Target metadata was not retired before rebuilding inputs")
        num_reqs = kwargs["num_reqs"]
        num_tokens = kwargs["num_tokens"]
        num_actual_tokens = kwargs.get("num_actual_tokens") or num_tokens
        num_input_tokens = kwargs.get("num_input_tokens") or num_tokens
        seq_lens_np = kwargs["seq_lens_np"]
        seq_lens_dev = kwargs["seq_lens"]
        seq_lens_cpu = torch.from_numpy(seq_lens_np)[:num_reqs]
        positions = kwargs.get("positions")
        if positions is None:
            # Mirror attn_utils L470-471 (zero-fill fallback when positions is absent)
            positions = torch.zeros(num_tokens, dtype=torch.int64, device=seq_lens_dev.device)
        real_groups = kwargs["attn_groups"]
        metadata: dict[str, Any] = {}
        replay_commons = self._model_state._decoder_replay_common_metadata
        replay_commons.clear()
        causal = kwargs.get("causal", True)
        for i, groups in enumerate(real_groups):
            if not groups:
                continue  # stock L514-515: empty slot (resident/hot storage) has no consumer
            common = AscendCommonAttentionMetadata(
                query_start_loc=kwargs["query_start_loc_gpu"],
                query_start_loc_cpu=kwargs["query_start_loc_cpu"],
                seq_lens_cpu=seq_lens_cpu,
                seq_lens_cpu_upper_bound=seq_lens_cpu,
                seq_lens=seq_lens_dev[:num_reqs],
                num_reqs=num_reqs,
                num_actual_tokens=num_actual_tokens,
                max_query_len=kwargs["max_query_len"],
                block_table_tensor=kwargs["block_tables"][i],
                slot_mapping=kwargs["slot_mappings"][i],
                positions=positions,
                attn_state=kwargs.get("attn_state"),
                graph_pad_size=kwargs.get("graph_pad_size", -1),
                num_input_tokens=num_input_tokens,
                is_prefilling=kwargs["is_prefilling"],
                max_seq_len=kwargs["max_seq_len"],
                causal=causal if isinstance(causal, bool) else causal.get(i, True),
                req_ids_tensor=kwargs.get("req_ids_tensor"),
                token_to_req=kwargs.get("token_to_req"),
                offload_dummy=kwargs.get("offload_dummy", False),
                req_topk_buffer_slots=kwargs.get("req_topk_buffer_slots"),
                req_topk_buffer_active=kwargs.get("req_topk_buffer_active"),
                req_topk_buffer_stable_prefixes=kwargs.get("req_topk_buffer_stable_prefixes"),
                copy_sfa_draft_index=kwargs.get("copy_sfa_draft_index"),
                copy_sfa_restore_tails=kwargs.get("copy_sfa_restore_tails", False),
            )
            replay_commons[i] = common
            entry = _LightDSAEntry(common, self, build_fn, kwargs)
            entry.req_metadata = entry
            for group in groups:
                for name in group.layer_names:
                    metadata[name] = entry
        self.light_steps += 1
        if self.light_steps == 1:
            logger.warning(
                "xlite light prepare: step=%d slots=%d entries=%d",
                self.light_steps,
                len(replay_commons),
                len(metadata),
            )
        self.begin_forward()  # mirror the tail of base run_build (zero tasks on this path → no-op)
        return metadata

    def full_rebuild(self, build_fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        """Lazy full build for rare native fallback steps (the wrapper calls in
        via ``_xlite_upgrade``)."""
        return super().run_build(build_fn, **kwargs)


class XliteModelRunnerMixin:
    fallback_model: nn.Module
    """The fallback model from the native :class:`NPUModelRunner` implementation."""
    runner_cls: type[XliteWrapper] = XliteWrapper
    """The class of the xlite model forward backend; consistent with :data:`runner_model`."""
    runner_model: XliteWrapper
    """The xlite model forward backend; consistent with :data:`runner_cls`."""
    _runner_enabled: bool = False
    """If :data:`runner_model` is the current model forward backend; otherwise, :data:`fallback_model`."""
    _xlite_step_req_ids: list[str] | None = None
    """Host-side request ids of the current step's batch, refreshed by
    :meth:`XliteModelRunner.prepare_inputs`; read by the light-prepare warmup
    dispatch (no device sync)."""
    # Provided by the concrete runner base.
    kv_caches: list[torch.Tensor]
    device: torch.device

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        assert get_ascend_config().xlite_graph_config.enabled, "xlite graph must be enabled to use XliteModelRunner"
        super().__init__(*args, **kwargs)

    @contextmanager
    def _bypass_xlite_wrapper(self):
        """Temporarily route ``self.model`` to the native runnable.

        Profile runs and dummy runs (including ``execute_dummy_batch`` and cudagraph capture warmups) should not enter
        the xlite forward path.
        """
        if not self.runner_enabled:
            yield
            return

        self.model = self.fallback_model
        try:
            yield
        finally:
            self.model = self.runner_model  # type: ignore[assignment]

    @property
    def model(self) -> nn.Module:
        """The current model forward backend, either :data:`runner_model` or :data:`fallback_model`."""
        return self._model

    @model.setter
    def model(self, value: nn.Module) -> None:
        self._model = value
        self._runner_enabled = isinstance(value, self.runner_cls)

    @model.deleter
    def model(self) -> None:
        self._runner_enabled = False
        del self._model
        del self.fallback_model
        del self.runner_model

    @property
    def runner_enabled(self) -> bool:
        """If the current model forward backend is the xlite runner."""
        return self._runner_enabled

    def _attention_kv_caches(self, hidden_state_layers: frozenset[str]) -> list[torch.Tensor]:
        """Flat attention-cache tensors, hidden-state-only layers excluded by spec.

        The patched flatten (per-tensor device/None guards) over the name-keyed
        ``kv_caches_by_layer``; falls back to the unfiltered ``kv_caches`` without it.
        """
        caches_by_layer: dict[str, Any] | None = getattr(self, "kv_caches_by_layer", None)
        if caches_by_layer is None:
            logger.warning_once(
                "xlite: no name-keyed kv_caches_by_layer; registering the unfiltered "
                "kv_caches list, hidden-state-only caches included."
            )
            return self.kv_caches
        return [
            tensor
            for name, cache in caches_by_layer.items()
            if name not in hidden_state_layers
            for tensor in (cache if isinstance(cache, (tuple, list)) else (cache,))
            if tensor is not None and tensor.device == self.device
        ]


class XliteModelRunner(XliteModelRunnerMixin, NPUModelRunner):  # type: ignore[misc]
    """xlite model runner for model runner V2 (`vllm_ascend/worker/v2/model_runner.py`).

    Keeps all V2-only adaptations (KV cache regrouping, `decode_query_len` alias, sparse C8 guard,
    `load_model` signature) here so that the V1 subclass can be removed without touching it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        enable_sparse_sfa_c8 = self.vllm_config.cache_config.cache_dtype in ["fp8", "int8"]
        enable_sparse_li_c8 = self.vllm_config.attention_config.indexer_kv_dtype in ["fp8", "int8"]
        if enable_sparse_sfa_c8 or enable_sparse_li_c8:
            logger.error("xlite does not currently support Sparse SFA/LI C8.")

    @property
    def uniform_decode_query_len(self) -> int:
        """V1-compatibility alias for the V2 ``decode_query_len`` attribute.

        ``NPUWorker.execute_dummy_batch`` reads the V1 attribute name via ``getattr`` to size DP dummy
        batches; the attribute was renamed in V2, and without this alias the fallback would silently
        size them to a single token per rank.
        """
        return self.decode_query_len

    def prepare_inputs(self, *args: Any, **kwargs: Any) -> Any:
        """Refresh the per-step request-id stash for the light-prepare dispatch.

        vllm's scheduler-realistic warmup (warmup.py ``warmup_kernels``) marks
        its synthetic requests with fixed "_warmup" req_id substrings, unlike
        serving ids (req_<i>_<random_uuid>). ``XliteLightDeviceMetadata.run_build``
        reads this stash later in the same execute_model to route warmup steps
        (whose metadata consumer is the native model) to the full build.
        """
        input_batch = super().prepare_inputs(*args, **kwargs)
        self._xlite_step_req_ids = getattr(input_batch, "req_ids", None)
        return input_batch

    def get_model(self) -> nn.Module:
        """Returns the unwrapper fallback model. See :meth:`NPUModelRunner.get_model` for details."""
        with self._bypass_xlite_wrapper():
            return super().get_model()

    def load_model(self, load_dummy_weights: bool = False, *args: Any, **kwargs: Any) -> None:
        super().load_model(load_dummy_weights, *args, **kwargs)
        self.fallback_model = self.model
        # NOTE: this will create a circular reference between XliteModelRunner and XliteWrapper instances,
        # but this should be fine since they are both long-lived objects
        self.model = self.runner_model = self.runner_cls(self, self.vllm_config, device=self.device)  # type: ignore[assignment]

    def _dummy_run(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Route dummy/profile runs to the native runnable, bypassing the xlite wrapper.

        See :meth:`_bypass_xlite_wrapper` for why dummy runs must not trigger the xlite forward. Delegates every
        argument to the base implementation unchanged. The guards read keyword arguments only; ``uniform_decode``
        and ``is_profile`` are keyword-only in the V2 base signature, so they cannot arrive positionally here.
        """
        if not kwargs.get("is_profile", False):
            # DP `execute_dummy_batch` must be routed to xlite forward path to avoid out of sync issues
            if kwargs.get("uniform_decode") and self.runner_enabled:
                # xlite only needs one token for one request from a dummy rank
                with self.runner_model.dummy_batch():
                    return super()._dummy_run(*args, **kwargs)  # type: ignore[return-value]
            return super()._dummy_run(*args, **kwargs)  # type: ignore[return-value]

        with self._bypass_xlite_wrapper():
            return super()._dummy_run(*args, **kwargs)  # type: ignore[return-value]

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, kv_cache_allocation_context: AbstractContextManager | None = None
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context=kv_cache_allocation_context)
        # Drop hidden-state-only caches by spec (per-layer, as the MRV2 reshape does):
        # xlite registers attention K/V pairs only.
        hidden_state_layers = _hidden_state_cache_layers(kv_cache_config)
        flat_caches = self._attention_kv_caches(hidden_state_layers)
        # Hybrid adapters resolve per-layer ownership from the runner's name -> view mapping;
        # legacy adapters keep the flat group-by-group order.
        kv_caches: dict[str, Any] | list[Any]
        if self.runner_model.structured_kv_cache:
            kv_caches = {
                name: cache for name, cache in self.kv_caches_by_layer.items() if name not in hidden_state_layers
            }
        else:
            kv_caches = flat_caches
        logger.info_once("xlite: registering kv caches to runner model: %s", _TensorRepr(flat_caches, max_it=None))
        self.runner_model.register_kv_caches(kv_caches)
        # Light prepare: on A3 super() leaves device_metadata None (no A5
        # packed cache), so prepare_attn goes straight to the full
        # build_attn_metadata. Install the shim subclass over that slot (the
        # official None → replaceable hook point): steady decode steps build
        # only the common + alias entries (the per-group eager derivation
        # chain, ~200 ops/step, no longer runs); capture/FULL/native-fallback
        # steps take the full path via run_build's dispatch. Installed on the
        # main model_state only — profiling's throwaway state stays None
        # (straight to the full build; profiling bypasses xlite anyway).
        # The shim only fits attention stacks whose providers defer metadata
        # producers (dsa_v41 defers unconditionally, so V4.1's submit/wait pair).
        # V4's dsa_v1 stack has no deferring provider (the indexer defers only
        # under DCP sharding), so an attached executor would never submit and
        # dsa_v1's unconditional wait_for_device_metadata would raise. Leave the
        # slot None for those architectures: prepare_attn builds the metadata
        # inline, exactly like the native path.
        # TODO(xlite): install the shim for V4 too once its attention stack
        # gains a deferring metadata provider (or dsa_v1 gates the wait on
        # executor presence).
        # 12-28: re-installed (decommission phase 1 reverted by user decision) —
        # the wrapper CXA build consumes the 4-field alias entries directly, so
        # the stock full build's per-group eager derivation chain (~200 ops/step)
        # was pure waste for wrapper-consumed steps and its host occupancy ate
        # the step margin (the post-D2H-fix jitter). The 12-17-era "light device
        # meta" behavior is exactly this shim active.
        if (
            self.model_state.device_metadata is None
            and self.vllm_config.model_config.architecture == "DeepseekV41ForCausalLM"
        ):
            self.model_state.device_metadata = XliteLightDeviceMetadata(self.model_state, runner=self)
