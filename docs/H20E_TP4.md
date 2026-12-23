# H20e (78-SM) TP4 adaptation

This document describes the H20e TP4 port in branch `h20-tp4-rs-dtail`. The goal is to run the
existing lossless Hopper optimization stack on 8× NVIDIA H20-3e GPUs (SM90a, 78 SMs) at TP=4,
without regressing H200 behavior.

The original project was tuned for 132-SM H200 parts. On H20-3e TP4 (`vocab_local=32320`) three
items needed changes; all other optimizations are unchanged.

## What changed

### 1. Persistent vocab-sharded rejection sampler V3 (`kernels/hopper_sharded_rs_v3.cu`)

The original masked templates use 16 CTAs per logit at 152–210 registers (1 CTA/SM), which needs
96–128 cooperative CTAs at B=1–2 and fails on a 78-SM device. The H20 TP4 path now dispatches:

| H20 TP4 case | CTAs/logit × elems/thread × threads | Capacity | Compile resources |
|---|---:|---:|---|
| masked, `num_logits ≤ 8` | 8 × 16 × 256 | 32768 | 186–210 regs, 0 spill |
| masked, `num_logits 9..16` | 4 × 32 × 256 | 32768 | 255 regs, 48–80 B stack |
| unmasked, `num_logits ≤ 8` | original 16 × 4 × 512 | 32768 | unchanged |
| unmasked, `num_logits 9..16` | 4 × 16 × 512 | 32768 | 80–96 regs, 0 spill |

The grid is now at most 64 CTAs on 78 SMs. H200 and TP8 dispatches are unchanged.

### 2. Persistent Draft Tail (`kernels/hopper_dtail_v1.cu`)

At 132 SMs, TP4 assigns 256 vocabulary rows per CTA. At 78 SMs it needs 26 tile16 blocks = 416
rows per CTA. The old kernel had `MAXV=256`, kept per-row base logits in SMEM (requiring ~237 KB
for 416 rows, above the Hopper per-block limit), and its Phase-2 loop assumed at most 16 tiles
per CTA (one per warp).

The H20 TP4 adaptation:

- raises `MAXV` to 416;
- moves the per-row base logits from SMEM to a double-buffered global-memory workspace in
  `DTailControl` (L2 resident); dynamic SMEM becomes 224,224 B (208 KB weight shard + 11 KB
  Phase-2 scratch), fitting the Hopper limit;
- loops each of the 16 warps over 1–2 tile16 blocks and accumulates the per-lane/per-warp best
  across tiles before the existing warp reduction; both the `rows≤2` fast path and general path
  are covered;
- `logits_cache` stores use the tile-relative vocabulary offset.

The FP8 mode (default) compiles to 128 regs with 0 local spills; BF16 is 120 regs, Markov-only
77 regs. BF16 was slower than baseline on H20-3e TP4 in microbenchmarks, so keep the default FP8
mode.

### 3. Lossless 12-bit lm_head (`overlay/vllm/models/deepseek_v41/nvidia/model.py`)

On H20-class TP4 devices (`SM≤96`, `N=32320`), the large config used for `M=9..16` is slower than
cuBLAS (for example M=12: 101.25 → 112.32 µs). Dispatch is therefore limited to `M≤8` for that
case. The original `M≤16` behavior remains for H200 (`SM>96`) and TP8 (`N=16160`).

## Validation performed on 8× H20-3e (CUDA 13.2 / vLLM v0.35.0 image)

- **Build**: 23/24 extensions compile and import; the remaining OFF-path `hopper_megakernel`
  fails on a pre-existing missing header (`mega/mega_common.cuh`), unchanged from upstream.
- **RS V3**:
  - Cross-version bit-exact comparison against the previous extension at shapes that fit the
    original launch geometry (B=1,k=3 for the 8-CTA masked template; B=1,k=8 for the 4-CTA
    masked and 4-CTA unmasked templates): all valid sampled tokens, `num_sampled`, and
    `num_rejected` identical over 3 epochs for greedy/no-mask/top_p/top_k/min_p/ties cases.
  - Real 4-GPU stress (`world=4`, NVSwitch `multicast=True`, 10 scenarios including B1/B2 masked,
    B1/B2 unmasked, all-filters, ties, strict rejection, greedy, P2P fallback): 1100 iterations,
    4/4 ranks bit-identical; 600 back-to-back CUDA Graph replays succeeded (94.5 µs/step inside
    the stress harness).
- **DTail**:
  - Exact numerical tests on TP4 (vloc=32320) and TP8 (vloc=16160): (B,k) in
    (1,1),(1,3),(1,7),(2,7),(4,3), greedy/T=0.6/T=1.0/mixed+padding+beta — markov-only matches
    production ShardedMarkov bit-for-bit, BF16 and FP8 outputs exact. Additional production
    shapes (B,k)=(1,5),(2,5),(2,7) pass.
  - Simulated multi-rank exchange (world=4/8), 6 epochs, tie-breaking and peer publish exact.
  - CUDA Graph capture + 20 replays pass on TP4 and TP8.
  - L2-cold FP8 microbenchmark (144 MiB flush, 60 iterations, CUDA Graph): B=1,k=5 baseline
    162.5 µs → DTail 151.6 µs (−10.9 µs, 1.072×); B=2,k=5 175.2 → 163.9 µs (−11.2 µs, 1.069×).
- **Full TP4 stack** (same stock image/checkpoint/serving arguments):
  - 100-prompt mixed-temperature `logprobs` health check: 100/100 passed, 0 NaN.
  - Thinking, SSE streaming, tool_calls and a 20,180-token prefill smoke passed.
  - Startup logs confirm both new kernels active (`Vocab-Sharded RS V3`, `DTail ... mode=fp8,
    world=4, vloc=32320, multicast=True`).

Not rerun on H20e: full-vocabulary teacher-forced KL matrix from the H200 report, prompts >16K,
and long-duration high-concurrency soak. These remain recommended before a production cutover.

## Measured performance (TP4, k=5, max-num-batched-tokens=8192, max-num-seqs=60, Rust frontend)

Workload: 8 fixed prompts, greedy, 256 output tokens, isolated server, median of 3 runs. "Stock"
uses the same vLLM args without the overlay. "Previous safe H20" disables the two sampling kernels
only. All variants use the same checkpoint and 4× H20-3e.

| Concurrency | Metric | Stock | Previous safe H20 | H20 full adaptation |
|---:|---|---:|---:|---:|
| c=1 | step p50 | 7.77 ms | 5.17 ms | **5.09 ms** |
| c=1 | ITL | 7.88 ms | 5.24 ms | **5.16 ms** |
| c=1 | generation tok/s | 430 | 645 | 634–645* |
| c=2 | step p50 | 19.59 ms | 14.33 ms | **14.15 ms** |
| c=2 | ITL | 10.43 ms | 7.89 ms | **7.79 ms** |
| c=2 | generation tok/s | 636 | 833 | 828* |
| c=4 | step p50 | 44.78 ms | 40.49 ms | 40.83 ms (noise; B>2 bypasses both) |

\* tok/s varies with draft acceptance length; compare step/ITL for kernel cost. The full adaptation
is **1.53×** the stock step rate at c=1 and **1.38×** at c=2. Relative to the previous safe H20
profile, enabling the two adapted kernels reduces step p50 by **1.58% (c=1)** and **1.27% (c=2)**;
c=4 does not use them (`B>2` for RS V3 and `num_reqs*k>16` for DTail), so its small difference is
run-to-run noise.

Ablation of MoE V4 (separate from RS/DTail) confirmed it is still beneficial on H20e TP4:
disabling it increases step p50 by 4.3–4.7% across c=1/2/4. Do not disable it as part of this
port.

## Memory tradeoff (KV cache)

The adapted stack keeps extra resident GPU workspaces for speed. Compared with the same-argument
stock server, auto-sized KV cache is 299,700 blocks / 32.64 GiB (15.31M tokens, 14.60× full 1M
context) versus 335,212 blocks / 36.50 GiB. The main reasons are the replicated BF16 embedding
table (~1.32 GB/GPU), packed lossless-12 lm_head (~248.5 MB/GPU), and the FP8 draft head copy
(~165.5 MB/GPU), plus other workspaces. This is a memory-for-speed tradeoff, not a serving-arg
difference. Setting a larger `--kv-cache-memory` (for example 39,665,260,544 B = 36.94 GiB, the
value vLLM's memory log suggested as "fully utilize") recovers KV capacity but spends safety
headroom; it is not enabled by default and should only be considered after long-context,
high-concurrency stress testing.

## Usage

Build kernels in the stock image first (`./scripts/build-kernels.sh`), then launch. Both the new
RS/DTail kernels and all other optimizations are on by default:

```bash
MODEL_HOST=/path/to/DeepSeek-V4.1-Flash-1214 \
./scripts/serve-tp4-h20.sh
```

`scripts/serve-tp4-h20.sh` mounts the 29 overlay files and `BUILD_DIR` read-only and uses a
persistent host cache (`CACHE_ROOT`, default `$HOME/.cache/h20-port-tp4`). To use the previous
safe profile (both sampling kernels disabled) set `HOPPER_NO_SHARDED_RS=1 HOPPER_NO_DTAIL=1`.
These gates test presence/truthiness: remove them to enable, and do not set them to `"0"` to
disable.

A portable Docker Compose template is in [`docker-compose.h20e.yml`](../docker-compose.h20e.yml);
it uses `H20_MODEL_HOST`, `H20_REPO`, `H20_BUILD`, `H20_CACHE`, `H20_BIND`, and `H20_PORT`.
