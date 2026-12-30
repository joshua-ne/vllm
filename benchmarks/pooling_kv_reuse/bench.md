# Single-GPU KV capacity check for [#78786](https://github.com/vllm-project/vllm/issues/78786)

How many full-length inputs actually run in one scheduler step? This probe
embeds deterministic token IDs with [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3).
It checks capacity and vector agreement. It measures neither retrieval quality
nor throughput. The prototype reuses storage across 28 layers within a step.
Each layer still computes its own K and V.

## Setup

Install [vLLM 9867e784](https://github.com/vllm-project/vllm/tree/9867e784a8c82b82797b3915410214b01ecc33c1)
in two isolated environments with matching binaries and dependencies.
Keep one checkout clean. For the other, use the patched experiment branch
or run `git apply /absolute/path/to/single-pass.diff` once in a second clean
checkout before installation. With only the patched environment, `native`
leaves the feature off. Label that control as flag-off when reporting.

Use Linux, an idle NVIDIA GPU with BF16 and FlashAttention 2, and NVML
process accounting (`nvidia-ml-py`). The probe uses eager execution, TP1,
64-token blocks and synchronous scheduling with prefix caching and chunked
prefill disabled. On a dual-GPU host select **one** card, e.g. 0 or 1.
The script rejects multiple visible devices. Before using numeric indices
on bare metal, compare CUDA device order against NVML with
`nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv`. Match the
selected CUDA UUID below to the intended NVML UUID, even on identical cards.
Stop on a mismatch. Alternatively expose a single host GPU by UUID to the
container and select its local index 0.

## Quick check

Start in the directory containing `bench.py`. Set absolute interpreter paths.
Each command uses a fresh process and requires a new output directory.
For offline runs add `--model /path/to/the/same/snapshot` to both modes.

```bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
PY_NATIVE=/path/to/native/.venv/bin/python
PY_REUSE=/path/to/patched/.venv/bin/python
out=$(mktemp -d)
cp bench.py "$out/"
cd "$out"
echo "$out"
for py in "$PY_NATIVE" "$PY_REUSE"; do
    "$py" -c 'import torch, vllm; print(vllm.__version__, vllm.__file__, torch.cuda.get_device_properties(0).uuid)'
done
pair() {
    name=$1
    shift
    "$PY_NATIVE" bench.py native "$@" --out "$name-native"
    "$PY_REUSE" bench.py reuse "$@" --out "$name-reuse" --reference "$name-native"
}
pair short --length 2048
pair long --length 8192
pair budget --length 8192 --batch 2 --kv-mib 1024
"$PY_REUSE" bench.py reuse --length 8192 --batch 2 --kv-mib 1024 \
    --step-tokens 8192 --out control --reference budget-native
```

Read `steps` in each `result.json`. Row IDs are zero-based. The probe checks
the full input IDs at scheduling, the FA2 layers, KV addresses and all
returned embeddings. `--reference` checks the input hash and reports
`same_schedule`, `bitwise_equal` and `max_abs_diff`. A same-schedule mismatch
fails the command. To recheck the 8K pair from the saved files, run
`cmp long-native/vectors.npy long-reuse/vectors.npy` with matching NumPy versions.

| Case | Native KV | Reused KV | Expected steps if memory permits |
| --- | ---: | ---: | --- |
| One 2K row | 231 MiB | 8.25 MiB | Both `[[0]]` |
| One 8K row | 903 MiB | 32.25 MiB | Both `[[0]]` |
| Two 8K rows, 1 GiB KV ceiling | 1022 MiB | 64.5 MiB | Native `[[0],[1]]`, reuse `[[0,1]]` |
| Same ceiling, step limited to 8192 tokens | — | 32.5 MiB | Reuse `[[0],[1]]` |

One 8K row needs 129 blocks including the null block. Two in one step need
257 blocks, or 1799 MiB native and 64.25 MiB reused. A 1 GiB ceiling buys
146 native blocks. The prototype caps allocation for potentially uneven
rows, allowing 258 blocks at 16384 step tokens and 130 at 8192. A split
run can finish both rows. Compare vectors separately when step shapes differ.

## Testing a boundary

Keep `--kv-mib 1024` fixed and increase `--batch` one row at a time, e.g.
4 to 5 at 2K. By default the step budget is length × batch. Stop at the first
split or earlier if headroom is insufficient. For a **process** budget,
omit `--kv-mib` to request just the full batch's blocks in each mode.
Check the previous non-KV peak, next KV requirement and free memory before
increasing the batch. The 32-row and 65536-token limits cannot prevent OOM.
Eight 8K rows alone need 7175 MiB of native KV plus about 1136 MiB of
weights before activations or CUDA overhead. Skip that case at 8 GiB.

Report GPU model and VRAM, driver, both revisions, commands and result files.
`memory.csv` records NVML compute-process memory around engine startup,
embedding and shutdown. The sampler waits 20 ms between polls, but Python
can stall it for much longer. Check timestamp gaps. `process_peak_mib` is
the largest sample and may miss peaks. Torch allocated and reserved peaks
cover its allocator only. Use an independent monitor near a memory limit,
repeat in reverse order and retain failed runs. Report only a lower bound
when stopping early.
