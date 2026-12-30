# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private bounded experiment for single-pass Qwen3 embeddings."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.nn import Module

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


def enabled(c: VllmConfig) -> bool:
    """An explicit, private opt-in. Plain engines keep the original layout."""
    extra = c.additional_config
    if not isinstance(extra, dict):
        return False
    flag = extra.get("single_pass_pooling", False)
    if not isinstance(flag, bool):
        raise ValueError("single_pass_pooling expects a boolean")
    return flag


def page_count(max_tokens: int, seqs: int, block: int) -> int:
    """Maximum pages if each row has at least one token. Include the null page."""
    if min(max_tokens, seqs, block) < 1:
        raise ValueError("positive limits required")
    n = min(max_tokens, seqs)
    return 1 + n + (max_tokens - n) // block


def require_single_pass(c: VllmConfig) -> None:
    m, k, s, p = c.model_config, c.cache_config, c.scheduler_config, c.parallel_config
    if (
        m.runner_type != "pooling"
        or m.hf_config.model_type != "qwen3"
        or m.attn_type != "decoder"
        or m.pooler_config is None
        or m.pooler_config.seq_pooling_type != "LAST"
        or str(m.dtype) != "torch.bfloat16"
        or m.quantization is not None
        or m.is_encoder_decoder
        or m.is_multimodal_model
        or m.enable_prompt_embeds
        or s.enable_chunked_prefill
        or s.async_scheduling
        or s.scheduler_cls is not None
        or s.watermark != 0.0
        or s.max_num_batched_tokens < m.max_model_len
        or (s.max_num_scheduled_tokens or s.max_num_batched_tokens) < m.max_model_len
        or k.enable_prefix_caching
        or k.kv_sharing_fast_prefill
        or k.cache_dtype != "auto"
        or k.kv_cache_host_pinned
        or k.kv_offloading_size is not None
        or k.num_gpu_blocks_override is not None
        or c.kv_transfer_config is not None
        or c.speculative_config is not None
        or c.lora_config is not None
        or c.attention_config.hisparse_config is not None
        or p.pipeline_parallel_size != 1
        or p.data_parallel_size != 1
        or p.prefill_context_parallel_size != 1
        or p.max_dcp_size != 1
        or p.tensor_parallel_size not in (1, 2)
        or p.use_ubatching
    ):
        raise ValueError("unsupported single-pass configuration")


def cap_blocks(c: VllmConfig, groups: list[KVCacheGroup], num_blocks: int) -> int:
    """Cap one stage after capacity checks, before scheduler and worker placement."""
    require_single_pass(c)
    (group,) = groups
    s = c.scheduler_config
    return min(
        num_blocks,
        page_count(s.max_num_batched_tokens, s.max_num_seqs, group.block_size),
    )


def check_layers(model: Module, c: VllmConfig) -> None:
    """Inspect all attention modules before the planner drops read-only layers."""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.models.qwen3 import (
        Qwen3Attention,
        Qwen3DecoderLayer,
        Qwen3ForCausalLM,
        Qwen3Model,
    )
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionImpl,
    )

    require_single_pass(c)
    modules = get_layers_from_vllm_config(c, AttentionLayerBase)
    if (
        not current_platform.is_cuda()
        or not isinstance(model, Qwen3ForCausalLM)
        or type(model.model) is not Qwen3Model
        or not modules
        or len(modules) != c.model_config.hf_config.num_hidden_layers
        or len(model.model.layers) != len(modules)
        or any(
            type(block) is not Qwen3DecoderLayer
            or type(block.self_attn) is not Qwen3Attention
            for block in model.model.layers
        )
        or {id(block.self_attn.attn) for block in model.model.layers}
        != {id(layer) for layer in modules.values()}
    ):
        raise ValueError(
            f"expected the native single-pass Qwen3 implementation, got {type(model)}"
        )
    if any(
        type(layer) is not Attention
        or layer.kv_sharing_target_layer_name
        or layer.kv_cache_update_bypass
        or layer.sliding_window is not None
        or layer.is_draft_layer
        or layer.kv_cache_torch_dtype != c.model_config.dtype
        or layer.attn_type != AttentionType.DECODER
        or layer.get_attn_backend() is not FlashAttentionBackend
        or type(layer.impl) is not FlashAttentionImpl
        or layer.impl.vllm_flash_attn_version != 2
        for layer in modules.values()
    ):
        raise ValueError("all layers must read only their own causal pages")


def place(c: VllmConfig, config: KVCacheConfig) -> KVCacheConfig:
    """Describe a shared device region for one logical full-attention group."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    require_single_pass(c)
    if len(config.kv_cache_groups) != 1 or len(config.kv_cache_tensors) != 1:
        raise ValueError("one full-attention group required")
    (group,) = config.kv_cache_groups
    (t,) = config.kv_cache_tensors
    specs = list(group.kv_cache_specs.values())
    if (
        not specs
        or group.host_resident
        or group.manager_config.manager_cls != FullAttentionManager
        or len(specs) != c.model_config.hf_config.num_hidden_layers
        or type(specs[0]) is not AttentionSpec
        or any(spec != specs[0] for spec in specs)
        # A sharding-capable layer is still local when max_dcp_size == 1.
        or group.dcp_sharded != specs[0].dcp_sharded
        or c.cache_config.get_resolved_kv_cache_layout().name != "LBNHC"
        or t.host_resident
        or t.offset != 0
        or t.layers != group.layer_names
        or t.layer_stride != t.block_stride * config.num_blocks
        or t.size != t.layer_stride * len(t.layers)
    ):
        raise ValueError("expected a uniform layer-outermost attention group")
    # Keep logical page allocation, slot mapping, causal mask, and attention
    # execution unchanged. Each layer overwrites every slot that it will read.
    views = [replace(t, layers=[name], size=t.layer_stride) for name in t.layers]
    return replace(config, kv_cache_tensors=views)


def guard_step(out: SchedulerOutput) -> None:
    """Stop before any layer runs if cross-step state could be needed."""
    scheduled = out.num_scheduled_tokens
    if (
        len(out.scheduled_new_reqs) != len(scheduled)
        or {r.req_id for r in out.scheduled_new_reqs} != scheduled.keys()
        or out.scheduled_cached_reqs.req_ids
        or any(
            r.num_computed_tokens
            or r.replay_start
            or r.pooling_params is None
            or r.pooling_params.task != "embed"
            or r.mm_features
            or r.prompt_embeds is not None
            or r.prompt_token_ids is None
            or len(r.prompt_token_ids) == 0
            or len(r.prompt_token_ids) != scheduled.get(r.req_id)
            or len(r.prefill_token_ids) != len(r.prompt_token_ids)
            for r in out.scheduled_new_reqs
        )
    ):
        raise ValueError("partial input or state continuation")
