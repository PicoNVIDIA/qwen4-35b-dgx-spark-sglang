<p align="center">
  <img src="assets/banner.svg" alt="Qwen4-35B-A3B NVFP4 on 1x DGX Spark" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/engine-Pure%20SGLang-ffffff?style=flat-square&labelColor=0d1117" alt="engine: Pure SGLang">
  <img src="https://img.shields.io/badge/hardware-1x%20DGX%20Spark%20(GB10%20SM121)-ffffff?style=flat-square&labelColor=0d1117" alt="hardware: 1x DGX Spark GB10 SM121">
  <img src="https://img.shields.io/badge/context-1.03M%20BF16%20%7C%202.04M%20FP8%20%7C%203.45M%20FP4-ffffff?style=flat-square&labelColor=0d1117" alt="context: 1.03M BF16 | 2.04M FP8 | 3.45M FP4">
  <img src="https://img.shields.io/badge/status-experimental-ffffff?style=flat-square&labelColor=0d1117" alt="status: experimental">
</p>

> [!NOTE]
> Independent personal experimental research recipe and benchmark log. Not an official build, product, or release; provided as-is with no endorsement.

Pure-SGLang serving recipe, SGLang patches, 8x B200 KL-QAT / SpecForge DFlash2 distillation scripts, and verified single-Spark benchmarks for **`Qwen4-35B-A3B`** on **1x DGX Spark (GB10, SM121, 128 GB unified memory)** with **1.03M to 3.45M token context windows**.

This builds on upstream `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `lmsysorg/sglang:qwen4`, and SpecForge.

## Highlights

- **193.0 tok/s single-stream decode (`t0/off`, peak 255) and 168.02 tok/s 14-prompt suite mean (+77.4% to +91.7% vs baseline SGLang):** Measured live on 1x DGX Spark with **16/16** suite checks passing and lossless BF16 KV cache.
- **265.8 tok/s Python code and 243.9 tok/s Rust code:** Up from 149.4 / 135.0 tok/s baseline, with 66 to 124 ms short-prompt TTFT and up to **4,177 tok/s** cold 32K prefill.
- **1.03M lossless BF16 KV by default (up to 3.45M with FP4 KV):** Quantizing all 415 dense/GDN/QSA/shared-expert/hyper-connection/`lm_head` layers to `W4A16_NVFP4` cuts total resident weights to **~40.7 GB** (-4.5 GB vs RadixArk NVFP4), leaving room for **1,033,536** lossless BF16 KV tokens, **2,037,376** FP8 KV tokens, or **3,451,904** FP4 KV tokens on a single 128 GB Spark at `--mem-fraction-static 0.74`.
- **Verified quality beats BF16 on arithmetic and hard reasoning:** Curriculum KL-QAT (`top-8 -> top-6 -> top-5 -> top-4` against the BF16 teacher on 8x B200s) scores **389/400 (97.3%)** on `arith` (vs 272/400 BF16), **200/200 (100.0%)** on `hard_arith`, **19/20 (95.0%)** on `eval_quality` (vs 17/20 BF16), and **16/16** on the executable suite.
- **64K Marlin shortlist draft `lm_head` + balanced on-policy DFlash2 + `NV_MEGA` runtime:** Retraining 5-layer DFlash2 on 37,396 balanced on-policy rollouts (60% prose/chat/tables/JSON/code non-thinking + 40% thinking) and restricting only the draft `lm_head` to a 64K-token Marlin shortlist (99.47% coverage, 100% lossless on full-248K target verification) adds double-digit tok/s across every workload.

<p align="center">
  <img src="assets/spark-side-by-side.gif" alt="Real-time 1.0x side-by-side terminal comparison: this recipe (161 tok/s, 4.4s) vs stock SGLang (95 tok/s, 7.5s) on 1x DGX Spark" width="96%">
</p>

---

## Performance

Measured live on **1x DGX Spark (GB10, SM121, 128 GB unified memory, driver `580.142`, Linux `6.17.0`)** running pure SGLang (`lmsysorg/sglang:qwen4`, pinned digest in [`PINS.md`](PINS.md)) pinned to the 10 Cortex-X925 3.9 GHz P-cores (`--cpuset-cpus="5-9,15-19"`).

### Decode Throughput by Workload (Single Stream, 1.03M Lossless BF16 KV)

Mean of 2 greedy runs per prompt (`run_suite.py`, `temperature=0`, `16/16` pass on both baseline and this build).

<p align="center"><img src="assets/chart-workloads.svg" alt="Decode throughput by workload on 1x DGX Spark" width="96%"></p>

| Workload | Category | Baseline SGLang (TTFT) | This Build (TTFT) | Speedup | Result |
|---|---|---:|---:|---:|---|
| `code_py` | Code | 149.4 tok/s *(179 ms)* | **265.8 tok/s** *(96 ms)* | **+77.9%** | PASS (7/7 unit tests) |
| `code_rs` | Code | 135.0 tok/s *(170 ms)* | **243.9 tok/s** *(93 ms)* | **+80.7%** | PASS |
| `math_shop` | Math | 149.6 tok/s *(165 ms)* | **264.7 tok/s** *(95 ms)* | **+76.9%** | PASS (`FINAL: 20.28`) |
| `math_train` | Math | 119.4 tok/s *(160 ms)* | **250.2 tok/s** *(95 ms)* | **+109.6%** | PASS (`11:55 AM, 192 km`) |
| `json_order` | JSON | 175.6 tok/s *(181 ms)* | **261.4 tok/s** *(122 ms)* | **+48.8%** | PASS (exact schema) |
| `json_meeting` | JSON | 143.1 tok/s *(296 ms)* | **233.0 tok/s** *(124 ms)* | **+62.8%** | PASS (exact schema) |
| `struct_table` | Structured | 65.5 tok/s *(127 ms)* | **128.0 tok/s** *(96 ms)* | **+95.5%** | PASS (8 table lines) |
| `struct_plan` | Structured | 53.1 tok/s *(132 ms)* | **105.9 tok/s** *(83 ms)* | **+99.6%** | PASS (10 table lines) |
| `chat_summary` | Chat | 69.2 tok/s *(779 ms)* | **114.2 tok/s** *(647 ms)* | **+65.1%** | PASS (198 words) |
| `chat_short` | Chat | 59.3 tok/s *(112 ms)* | **103.5 tok/s** *(68 ms)* | **+74.7%** | PASS (2 sentences) |
| `narr_lighthouse` | Narrative | 52.0 tok/s *(130 ms)* | **98.3 tok/s** *(83 ms)* | **+88.9%** | PASS (375 words) |
| `narr_market` | Narrative | 48.9 tok/s *(122 ms)* | **90.9 tok/s** *(83 ms)* | **+85.9%** | PASS (372 words) |
| `prose_gpu` | Prose | 53.0 tok/s *(117 ms)* | **96.4 tok/s** *(66 ms)* | **+81.8%** | PASS (363 words) |
| `prose_um` | Prose | 53.1 tok/s *(132 ms)* | **96.1 tok/s** *(91 ms)* | **+80.9%** | PASS (380 words) |
| `tool_weather` / `tool_flights` | Tool Calls | *(875 ms / 1,393 ms)* | *(388 ms / 783 ms)* | **-44% to -56% TTFT** | PASS (exact JSON args) |
| **14-prompt Suite Mean** | **All** | **94.72 tok/s** | **168.02 tok/s** | **+77.4%** | **16 / 16 PASS** |

<sub>*Why throughput varies by workload: DFlash2 speculative decoding drafts 8 tokens per verify step, so decode speed scales directly with the draft acceptance length and prompt entropy. Predictable syntax (Python, Rust, math derivations, strict JSON schemas) achieves high draft acceptance and runs at **233 to 266 tok/s**, while high-entropy open-ended prose, creative narrative, and conversational chat run at **91 to 114 tok/s**. All numbers above are greedy (`temperature=0`); sampled decoding (`temperature=1.0`, `bench_quick.py`) runs slightly lower on thinking prompts and is reported separately below.*</sub>

### Decode Throughput, Thinking Modes, and Concurrency by KV Cache Mode

Measured with `run_suite.py` (greedy 14-prompt mean) and `bench_quick.py` (`t0/off` 5-prompt non-thinking greedy, `t1/low` and `t1/high` sampled thinking at `temperature=1.0`, and `x4` concurrent streams).

| Config / KV Mode | Allocated KV Tokens | Suite Mean (14p) | Pass | `x1` Non-Thinking (`t0/off`, peak) | `x1` Thinking Low (`t1/low`) | `x1` Thinking High (`t1/high`) | `x4` Concurrent Agg (/ Stream) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline SGLang (BF16 KV) | 930K | 94.72 tok/s | 16/16 | 100.7 tok/s *(pk 136)* | 75.3 tok/s | 77.5 tok/s | 130.4 tok/s *(32.6/str)* |
| **Lossless BF16 KV (default)** | **1,033,536 (1.03M)** | **168.02 tok/s** | **16/16** | **193.0 tok/s** *(pk 255)* | 135.2 tok/s | 131.8 tok/s | 219.2 tok/s *(54.8/str)* |
| **FP8 KV (`fp8_e4m3`)** | **2,037,376 (2.04M)** | **166.99 tok/s** | **16/16** | 182.0 tok/s *(pk 238)* | 138.7 tok/s | 134.3 tok/s | **221.1 tok/s** *(55.3/str)* |
| **FP4 KV (`fp4_e4m3_block16`)** | **3,451,904 (3.45M)** | **164.72 tok/s** | **16/16** | 177.5 tok/s *(pk 227)* | **143.1 tok/s** | **143.7 tok/s** | 210.8 tok/s *(52.7/str)* |

<sub>*At short and medium contexts, lossless BF16 KV is slightly faster than FP8/FP4 KV on single-stream decode because it skips KV quantize/dequantize overhead while still fitting over 1M tokens. Switch to `KV_DTYPE=fp8_e4m3` (2.04M) or `KV_DTYPE=fp4_e4m3_block16` (3.45M) if you run multiple long-context sessions simultaneously.*</sub>

### Cold Prefill Throughput (2K to 32K Context)

Measured on 1x DGX Spark with a unique prefix per request so the radix prefix cache never hits (`max_tokens=1`, `enable_thinking=false`).

<p align="center"><img src="assets/chart-kv-prefill.svg" alt="Cold prefill throughput and KV cache modes on 1x DGX Spark" width="96%"></p>

| Context | Prompt Tokens | BF16 KV Prefill (TTFT) | FP8 KV Prefill (TTFT) |
|---|---:|---:|---:|
| **2K** | 2,090 | **3,448.0 tok/s** *(606 ms)* | 3,421.6 tok/s *(611 ms)* |
| **8K** | 8,246 | **3,941.1 tok/s** *(2.09 s)* | 2,994.8 tok/s *(2.75 s)* |
| **32K** | 32,816 | **4,177.4 tok/s** *(7.86 s)* | 3,941.6 tok/s *(8.33 s)* |
| **64K to 256K** | not measured | not measured | not measured |

<sub>*Note on prefill: W4A16 Marlin dense GEMMs dequantize to BF16 during prompt prefill, reaching **4,177 tok/s** at 32K cold context (7.86 s TTFT) with lossless BF16 KV cache.*</sub>

---

## Quality and Verification

PTQ on the 415 dense layers destroys reasoning accuracy (`arith` drops from 272/400 to 142/400). Full-vocab forward-KL QAT against the BF16 teacher (`Qwen/Qwen4-35B-A3B`) on 8x B200s recovers quality above BF16 while cutting active routed experts in half (`top-8 -> top-4`).

| Verification Suite | `target_c_nvfp4_qat_top4` | Reference Baseline | Source Log |
|---|---|---|---|
| **16-prompt executable suite (1x Spark, greedy)** | **16 / 16 PASS** | 16 / 16 PASS | [`results/raw/spark_p6_mega_only_bf16kv_suite.log`](results/raw/spark_p6_mega_only_bf16kv_suite.log) |
| **`arith` 400 (thinking=none, B200)** | **389 / 400 (97.3%)** | 272 / 400 (68.0% BF16) | [`results/raw/arith_target_c_nvfp4_qat_top4.log`](results/raw/arith_target_c_nvfp4_qat_top4.log) |
| **`hard_arith` 200 (thinking=high, B200)** | **200 / 200 (100.0%)** | 196 / 200 (`top-6`) | [`results/raw/arith_hard_target_c_nvfp4_qat_top4.log`](results/raw/arith_hard_target_c_nvfp4_qat_top4.log) |
| **`eval_quality` 20 (code/math/JSON/24K recall, B200)** | **19 / 20 (95.0%)** | 17 / 20 (85.0% BF16) | [`results/raw/eval_target_c_nvfp4_qat_top4.log`](results/raw/eval_target_c_nvfp4_qat_top4.log) |

---

## Key Optimizations

1. **Full Dense + Hyper-Connection + `lm_head` `W4A16_NVFP4` (`target_c_nvfp4`):** Quantizes all 415 dense projections (GDN, QSA, shared expert, hyper-connection low-rank projections, PLE projections, and `lm_head`) to ModelOpt `W4A16_NVFP4` (`patches/qwen3_5.py`, `patches/fp8_utils.py`, `patches/hyperconnection.py`, `patches/qwen4_exp.py`). Cuts resident footprint to **40.7 GB** (-4.5 GB) and slashes LPDDR5X bandwidth on GB10 (273 GB/s).
2. **Curriculum `top-8 -> top-6 -> top-5 -> top-4` FSDP2 KL-QAT (`scripts/train_qat_kl.py`):** Warm-starting each sparsity step from the previous stage's `best_overlay.safetensors` on 8x B200s (FP32 master weights, pure forward-KL, replicated `lm_head` with `ReduceOp.AVG`, `fla-core` Triton GDN) cuts active routed MoE reads by **50%** while beating BF16 on `arith` and `eval_quality`.
3. **Balanced On-Policy 5-Layer DFlash2 Retraining (`bal_top4_s500_a100`):** Generated 37,396 true on-policy rollouts (17.6M tokens, 0 errors, 60% non-thinking prose/chat/tables/JSON/code + 40% thinking) directly from `target_c_nvfp4_qat_top4` and trained 1 epoch via disaggregated SpecForge Mooncake (`lr=1e-5`, `chat_template: qwen3-thinking`). Early checkpoint `step500` beat the full-epoch checkpoint and every weight blend live on GB10.
4. **64K Marlin Vocab-Shortlist Draft `lm_head` (`patches/dflash_shortlist.py`):** Pre-captures a 65,536-row Marlin W4A16 shortlist (99.47% token coverage) inside `prepare_nvfp4_lm_head` before CUDA graph capture. Shrinks the draft `lm_head` GEMM and `radix_topk` by 3.8x while keeping full-248K target verification 100% lossless (`+5.0 tok/s` suite, `+12.6 tok/s` `t0/off`).
5. **Single-GPU `NV_MEGA` Runtime + Marlin Draft + P-Core Pinning:** `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1` alone (DSpark fused accept tail, deferred draft KV, draft prep fork) adds **+14.9 tok/s** on `t0/off` (`178.1 -> 193.0`). Marlin W4A16 draft linears (`18.2 us` vs `29.5 us` CuTe-DSL at `M=8`) and pinning to the 10 Cortex-X925 P-cores (`--cpuset-cpus="5-9,15-19"`) eliminate E-core dispatch jitter.

---

## Running It

Pre-built weights (~44.7 GB: NVFP4 KL-QAT target, 5-layer DFlash2 drafter, and packed 268 MB 64K shortlist) are hosted on Hugging Face at [`piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark`](https://huggingface.co/piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark). Only Docker with GPU container runtime support is required on the Spark host; [`scripts/serve.sh`](scripts/serve.sh) auto-downloads the bundle on first run and starts an OpenAI-compatible server on port `8000`:

```bash
git clone https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang.git
cd qwen4-35b-dgx-spark-sglang

# Default: 1.03M lossless BF16 KV on port 8000
./scripts/serve.sh

# Optional: 2.04M FP8 KV or 3.45M FP4 KV
KV_DTYPE=fp8_e4m3 CONTEXT_LEN=2000000 ./scripts/serve.sh
KV_DTYPE=fp4_e4m3_block16 CONTEXT_LEN=3400000 ./scripts/serve.sh
```

Wait until `http://127.0.0.1:8000/health` returns `200`, then query `http://127.0.0.1:8000/v1/chat/completions` with `"model": "Qwen4-35B-A3B-Spark"`.

To reproduce the training from scratch (8x B200):
1. Run curriculum KL-QAT (`top-8 -> top-6 -> top-5 -> top-4`) with [`scripts/train_qat_kl.py`](scripts/train_qat_kl.py) against `Qwen/Qwen4-35B-A3B` on 8x B200s (passing `NCCL_NVLS_ENABLE=0` if NVLS multicast is broken).
2. Export the quantized mixed-precision checkpoint with [`scripts/export_mixed_ckpt.py`](scripts/export_mixed_ckpt.py) (`--profile target_c_nvfp4 --top-k 4`).
3. Generate balanced 60/40 prompts with [`scripts/prep_balanced_prompts.py`](scripts/prep_balanced_prompts.py), collect on-policy rollouts from the exported `top-4` target, and train 1 epoch of SpecForge DFlash2 (`chat_template: qwen3-thinking`, `lr=1e-5`, export `step500`).

## What Was Not Checked

- **Second independent DGX Spark unit:** Cold-clone `./scripts/serve.sh` (unauthenticated download -> boot -> `1.03M` BF16 KV -> live `/v1/chat/completions` at `262.9 tok/s`) was verified on the benchmark DGX Spark; a second independent Spark machine has not been tested.
- **Prefill above 32K (64K, 128K, 256K, 1M) and needle-in-a-haystack above 24K:** KV allocation was verified at `1,033,536` (BF16), `2,037,376` (FP8), and `3,451,904` (FP4) tokens at boot, and `eval_quality` tested 24K multi-hop recall, but 64K to 1M prefill/recall benchmarks were not run.
- **High-concurrency sweeps above `x4` (`x8`, `x16`):** Only `x1` and `x4` concurrency were benchmarked on Spark.
- **Vision / multimodal requests:** Text, code, math, JSON, reasoning, and tool-calling were verified; image inputs were not tested.

## Evidence and Files

| Path | Description |
|---|---|
| [`PINS.md`](PINS.md) | Exact Docker digest, Hugging Face snapshot SHAs, driver, kernel, and CPU pinning |
| [`results/summary.json`](results/summary.json) | Machine-readable data backing every chart and table in this README |
| [`results/raw/`](results/raw/) | Raw SGLang benchmark and quality logs (baseline, champion BF16/FP8/FP4, ablations, B200 `arith`/`eval_quality`) |
| [`patches/`](patches/) | 6 mounted SGLang Python patches (`dflash_shortlist.py`, `dflash_worker_v2.py`, `qwen3_5.py`, `fp8_utils.py`, `hyperconnection.py`, `qwen4_exp.py`) |
| [`scripts/serve.sh`](scripts/serve.sh) | Parameterized 1x DGX Spark Docker launch script |
| [`scripts/`](scripts/) | FSDP2 KL-QAT trainer (`train_qat_kl.py`), ModelOpt NVFP4 exporters (`export_mixed_ckpt.py`, `export_full_topk_v2.py`), prompt builder, and DFlash2 blender |
| [`tools/make_assets.py`](tools/make_assets.py) | Stdlib-only SVG chart/banner generator (edit [`assets/theme.json`](assets/theme.json) and re-run) |
