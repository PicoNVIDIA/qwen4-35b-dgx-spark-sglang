# Pinned Versions and Environment

Every benchmark in `results/` was collected against these exact artifacts and machine versions.

## Serving Runtime (1x DGX Spark)

| Component | Pin |
|---|---|
| Container image | `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (`lmsysorg/sglang:qwen4`, built `2026-12-04T00:20:05Z`) |
| GPU | 1x GB10 (SM121), 128 GB unified LPDDR5X |
| CPU pinning | `--cpuset-cpus="5-9,15-19"` (10x Cortex-X925 @ 3.9 GHz P-cores; cores 0-4 and 10-14 are Cortex-A725 @ 2.8 GHz) |
| Driver | `580.142` |
| Kernel | `Linux 6.17.0` |

## Upstream Model Revisions

| Model | Hugging Face Revision |
|---|---|
| `Qwen/Qwen4-35B-A3B` (BF16 teacher) | `849378c8db0d4537b7c6731738147378729d8920` |
| `RadixArk/Qwen4-35B-A3B-NVFP4` (base NVFP4 MoE checkpoint) | `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| `RadixArk/Qwen4-35B-A3B-Dflash2` (base 5-layer DFlash2 drafter) | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Training Hardware (Distillation and Drafter Retraining)

- 8x B200 (183 GB HBM3e per GPU) for FSDP2 KL-QAT curriculum (`top-8 -> top-6 -> top-5 -> top-4`) and disaggregated 4-capture + 4-trainer SpecForge Mooncake DFlash2 retraining on 37,396 balanced on-policy rollouts.
- Serving runs exclusively on a single DGX Spark (1x GB10).
