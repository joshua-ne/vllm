# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU Qwen3-Embedding-0.6B capacity probe for vLLM 9867e784."""

import argparse
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pynvml as nv
import torch

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MIB = 1 << 20


def sample(handle, stop, path):
    peak = 0
    with path.open("x") as f:
        print("monotonic_ns,compute_bytes", file=f)
        while True:
            procs = nv.nvmlDeviceGetComputeRunningProcesses(handle)
            if len(procs) > 1:
                raise RuntimeError("Run on an otherwise idle GPU")
            used = procs[0].usedGpuMemory if procs else 0
            print(time.monotonic_ns(), used, sep=",", file=f, flush=True)
            peak = max(used, peak)
            if stop.wait(0.02):
                return peak


def run(args):
    import vllm
    from vllm.platforms import current_platform

    if torch.accelerator.device_count() != 1:
        raise RuntimeError("Expose one GPU using CUDA_VISIBLE_DEVICES")
    reuse = args.mode == "reuse"
    length, count = args.length, args.batch
    pages = 1 + count * (length // 64)
    budget = (
        args.kv_mib * MIB if args.kv_mib else pages * (1 if reuse else 28) * (MIB // 4)
    )
    inputs = np.random.default_rng(78786).integers(
        100, 60000, (count, length), dtype="<i4"
    )
    inputs[:, 0] = 100 + np.arange(count)
    inputs[:, -1] = 151643
    info = {
        "mode": args.mode,
        "length": length,
        "batch": count,
        "step_tokens": args.step_tokens,
        "kv_limit_bytes": budget,
        "gpu": current_platform.get_device_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "input_sha256": hashlib.sha256(inputs).hexdigest(),
    }
    print("SETUP", json.dumps(info), flush=True)

    def measure():
        llm = vllm.LLM(
            model=args.model,
            revision=REV if args.model == MODEL else None,
            runner="pooling",
            dtype="bfloat16",
            tensor_parallel_size=1,
            seed=47,
            max_model_len=length,
            max_num_seqs=count,
            block_size=64,
            max_num_batched_tokens=args.step_tokens,
            kv_cache_memory_bytes=budget,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            async_scheduling=False,
            enforce_eager=True,
            watermark=0.0,
            attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 2},
            additional_config={"single_pass_pooling": True} if reuse else {},
        )
        engine = llm.llm_engine
        cfg = engine.vllm_config
        limits = cfg.scheduler_config
        if (
            limits.max_num_scheduled_tokens or limits.max_num_batched_tokens
        ) != args.step_tokens:
            raise RuntimeError("Unexpected scheduler budget")
        scheduler = engine.engine_core.engine_core.scheduler
        layers = [
            layer
            for layer in cfg.compilation_config.static_forward_context.values()
            if hasattr(layer, "kv_cache")
        ]
        if len(layers) != 28 or any(
            layer.impl.vllm_flash_attn_version != 2 for layer in layers
        ):
            raise RuntimeError("Expected 28 FA2 layers")
        pointers = {layer.kv_cache.data_ptr() for layer in layers}
        if len(pointers) != (1 if reuse else 28):
            raise RuntimeError("Unexpected KV layout. Check the imported vLLM package.")
        info.update(blocks=cfg.cache_config.num_gpu_blocks, kv_addresses=len(pointers))
        info["kv_pool_mib"] = info["blocks"] * len(pointers) / 4
        steps = []
        schedule = scheduler.schedule

        def record(*pos, **kw):
            result = schedule(*pos, **kw)
            if result.num_scheduled_tokens:
                rows = result.scheduled_new_reqs
                if len(rows) != len(result.num_scheduled_tokens) or any(
                    result.num_scheduled_tokens[row.req_id] != length
                    or row.num_computed_tokens
                    for row in rows
                ):
                    raise RuntimeError("Unexpected partial or cached input")
                ids = [row.prompt_token_ids[0] - 100 for row in rows]
                for i, row in zip(ids, rows):
                    if not np.array_equal(row.prompt_token_ids, inputs[i]):
                        raise RuntimeError("Changed scheduler input")
                steps.append(ids)
            return result

        scheduler.schedule = record
        try:
            result = llm.embed(
                [{"prompt_token_ids": row} for row in inputs.tolist()], use_tqdm=False
            )
            torch.accelerator.synchronize()
            vectors = np.array([r.outputs.embedding for r in result], dtype="<f4")
            if vectors.shape != (count, 1024) or not np.isfinite(vectors).all():
                raise RuntimeError("Unexpected embeddings")
            if sorted(i for step in steps for i in step) != list(range(count)):
                raise RuntimeError("Incomplete schedule")
            info.update(
                steps=steps,
                max_step_batch=max(map(len, steps)),
                torch_peak_bytes=torch.accelerator.max_memory_allocated(),
                torch_reserved_bytes=torch.accelerator.max_memory_reserved(),
                output_sha256=hashlib.sha256(vectors).hexdigest(),
            )
            np.save(args.out / "vectors.npy", vectors)
        finally:
            scheduler.schedule = schedule
            engine.engine_core.shutdown()

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(current_platform.get_device_uuid())
        stop = Event()
        with ThreadPoolExecutor(1) as executor:
            peak = executor.submit(sample, handle, stop, args.out / "memory.csv")
            try:
                measure()
            finally:
                stop.set()
        info["process_peak_mib"] = peak.result() / MIB
    finally:
        nv.nvmlShutdown()
    if args.reference:
        other = json.loads((args.reference / "result.json").read_text())
        ref = np.load(args.reference / "vectors.npy", allow_pickle=False)
        if other["mode"] != "native" or other["input_sha256"] != info["input_sha256"]:
            raise ValueError("Expected a native reference with identical inputs")
        info.update(
            max_abs_diff=float(np.max(np.abs(ref - np.load(args.out / "vectors.npy")))),
            same_schedule=other["steps"] == info["steps"],
            bitwise_equal=other["output_sha256"] == info["output_sha256"],
        )
    (args.out / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print("RESULT", json.dumps(info))
    if info.get("same_schedule") and not info["bitwise_equal"]:
        raise RuntimeError("Different embeddings with the same schedule")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "reuse"))
    parser.add_argument("--length", type=int, choices=(2048, 8192), default=8192)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--step-tokens", type=int)
    parser.add_argument("--kv-mib", type=int)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    total = args.batch * args.length
    if not 1 <= args.batch <= 32 or total > 65536:
        parser.error("Expected 1..32 rows, at most 65536 tokens total")
    if args.step_tokens is None:
        args.step_tokens = total
    if not args.length <= args.step_tokens <= total:
        parser.error("--step-tokens must be between length and batch * length")
    if args.kv_mib is not None and args.kv_mib <= 0:
        parser.error("--kv-mib must be positive")
    args.out.mkdir(parents=True)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
    run(args)
