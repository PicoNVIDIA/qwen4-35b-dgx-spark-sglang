#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export SGLang-ready ModelOpt MIXED_PRECISION checkpoints for Qwen4-35B-A3B.

Profiles:
  - target_a_mxfp8 : NVFP4 routed MoE + MXFP8 (GDN, QSA, shared_expert, HC lowrank, lm_head, PLE proj) + FP8 PLE
  - target_b_hybrid: NVFP4 routed MoE + W4A16_NVFP4 (lm_head, shared_expert, HC lowrank) + MXFP8 (GDN, QSA, PLE proj) + FP8 PLE
  - target_c_nvfp4 : NVFP4 routed MoE + W4A16_NVFP4 (all dense linears + lm_head + HC lowrank) + FP8 PLE

Can start from RadixArk/Qwen4-35B-A3B-NVFP4 (symlinks unchanged shards in <30s!)
and optionally overlay trained BF16 dense / routed weights from a Stage 2/3 QAT checkpoint,
plus optionally set num_experts_per_tok (8, 6, or 4).
"""
import argparse
import glob
import json
import math
import os
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# NVFP4 E2M1 grid values (positive magnitudes)
E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)

def quantize_mxfp8(w_bf16: torch.Tensor):
    """Exact MXFP8 1x32 UE8M0 quantization matching SGLang Fp8LinearMethod (use_mxfp8=True)."""
    w = w_bf16.float()
    n, k = w.shape
    assert k % 32 == 0, f"MXFP8 requires K%32==0, got {w.shape}"
    blocks = w.view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)  # [N, K//32]
    # Power-of-two scale >= amax / 448.0 (ceil log2)
    raw = torch.clamp(amax / 448.0, min=2.0 ** -126)
    exp = torch.ceil(torch.log2(raw)).clamp(-126, 127)
    ue8m0 = (exp.to(torch.int32) + 127).to(torch.uint8)
    scale = torch.pow(2.0, exp).unsqueeze(-1)  # [N, K//32, 1]
    q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(n, k)
    # Verify reconstruction error
    dq = q.float().view(n, k // 32, 32) * scale
    rel_err = (dq.view(n, k) - w).norm() / (w.norm() + 1e-12)
    return q.contiguous(), ue8m0.contiguous(), float(rel_err)

def quantize_nvfp4_w4a16(w_bf16: torch.Tensor, shared_amax: float = None):
    """Exact ModelOpt NVFP4 1x16 E2M1 + FP8 E4M3 block scale + F32 weight_scale_2."""
    w = w_bf16.float()
    n, k = w.shape
    assert k % 16 == 0, f"NVFP4 requires K%16==0, got {w.shape}"
    amax_global = float(shared_amax if shared_amax is not None else w.abs().amax().item())
    s2 = max(amax_global / (448.0 * 6.0), 1e-12)
    blocks = w.view(n, k // 16, 16)
    b_amax = blocks.abs().amax(dim=-1)  # [N, K//16]
    s1_fp8 = (b_amax / (6.0 * s2)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    eff_scale = (s1_fp8.float() * s2).clamp(min=1e-12).unsqueeze(-1)  # [N, K//16, 1]
    scaled = blocks / eff_scale
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    # Bucketize into 0..7 E2M1 codes
    code = torch.bucketize(mag, E2M1_MIDS.to(mag.device)).to(torch.uint8)
    nibble = (sign << 3) | code  # [N, K//16, 16]
    nibble = nibble.view(n, k)
    # Pack two 4-bit nibbles per uint8: low nibble = even col, high nibble = odd col
    packed = (nibble[:, 0::2] | (nibble[:, 1::2] << 4)).contiguous()
    # Verify reconstruction
    vals = E2M1_VALS.to(mag.device)[code.long()] * torch.where(sign.bool(), -1.0, 1.0)
    dq = (vals * eff_scale).view(n, k)
    rel_err = (dq - w).norm() / (w.norm() + 1e-12)
    return packed, s1_fp8.contiguous(), torch.tensor(s2, dtype=torch.float32), float(rel_err)

def classify_module(prefix: str, profile: str):
    """Return 'MXFP8', 'W4A16_NVFP4', or None (keep BF16) for a dense linear prefix."""
    # Never quantize sensitive gates, alpha/beta, conv1d, norms, block_inject, embed, visual, mtp, indexer
    skip_sub = (
        "visual.", "mtp.", "embed_tokens", ".mlp.gate", "shared_expert_gate",
        "in_proj_a", "in_proj_b", "conv1d", "block_inject_weight",
        "hc_norm", "norm", "indexer.", "A_log", "dt_bias", "rotary_emb",
        "mlp.experts.", "ple_embedding.ngram_embedding",
    )
    if any(s in prefix for s in skip_sub):
        return None

    is_lm_head = (prefix == "lm_head")
    is_shared = (".mlp.shared_expert." in prefix and prefix.endswith(("_proj",)))
    is_hc_lr = ("input_mix_weight_down" in prefix or "input_mix_weight_up" in prefix)
    is_gdn = (".linear_attn." in prefix and any(prefix.endswith(x) for x in ("in_proj_qkv", "in_proj_z", "out_proj")))
    is_qsa = (".self_attn." in prefix and any(prefix.endswith(x) for x in ("q_proj", "k_proj", "v_proj", "o_proj")))
    is_ple_proj = (".ple." in prefix and any(prefix.endswith(x) for x in ("key_proj", "value_proj")))

    if profile == "target_a_mxfp8":
        if is_lm_head or is_shared or is_hc_lr or is_gdn or is_qsa or is_ple_proj:
            return "MXFP8"
    elif profile == "target_b_hybrid":
        if is_lm_head or is_shared or is_hc_lr:
            return "W4A16_NVFP4"
        if is_gdn or is_qsa or is_ple_proj:
            return "MXFP8"
    elif profile == "target_c_nvfp4":
        if is_lm_head or is_shared or is_hc_lr or is_gdn or is_qsa or is_ple_proj:
            return "W4A16_NVFP4"
    return None

def fused_group_key(prefix: str):
    """Group sibling weights that SGLang fuses into one linear so W4A16_NVFP4 shares weight_scale_2."""
    for suffix, grp in [
        (".q_proj", ".qkv_proj"), (".k_proj", ".qkv_proj"), (".v_proj", ".qkv_proj"),
        (".gate_proj", ".gate_up_proj"), (".up_proj", ".gate_up_proj"),
        (".in_proj_qkv", ".in_proj_qkvz"), (".in_proj_z", ".in_proj_qkvz"),
    ]:
        if prefix.endswith(suffix):
            return prefix[:-len(suffix)] + grp
    return prefix

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-nvfp4", required=True, help="Path to RadixArk/Qwen4-35B-A3B-NVFP4 snapshot")
    ap.add_argument("--overlay-pt", default="", help="Optional .pt/.safetensors dir with trained BF16 weights to overlay")
    ap.add_argument("--profile", required=True, choices=["target_a_mxfp8", "target_b_hybrid", "target_c_nvfp4"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.abspath(args.base_nvfp4)

    # Copy small config/tokenizer files
    for fn in os.listdir(base):
        src = os.path.join(base, fn)
        dst = os.path.join(args.out_dir, fn)
        if fn.endswith(".safetensors") or fn in ("model.safetensors.index.json", "hf_quant_config.json", "config.json"):
            continue
        if os.path.isfile(src):
            shutil.copy2(src, dst)

    # Load config.json and update num_experts_per_tok if requested
    cfg = json.load(open(os.path.join(base, "config.json")))
    if "text_config" in cfg:
        cfg["text_config"]["num_experts_per_tok"] = args.top_k
    else:
        cfg["num_experts_per_tok"] = args.top_k

    # Load optional overlay state dict (from QAT training)
    overlay = {}
    if args.overlay_pt:
        if os.path.isdir(args.overlay_pt):
            for sf in sorted(glob.glob(os.path.join(args.overlay_pt, "*.safetensors"))):
                with safe_open(sf, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        overlay[k] = f.get_tensor(k)
        else:
            overlay = torch.load(args.overlay_pt, map_location="cpu", weights_only=True)
        print(f"Loaded overlay weights: {len(overlay)} tensors", flush=True)

    base_idx = json.load(open(os.path.join(base, "model.safetensors.index.json")))
    wmap = dict(base_idx["weight_map"])
    qcfg = json.load(open(os.path.join(base, "hf_quant_config.json")))
    qlayers = dict(qcfg["quantization"]["quantized_layers"])
    exclude = list(qcfg["quantization"].get("exclude_modules", []))

    # Identify all dense weights to quantize
    to_quant = {}  # weight_key -> (prefix, algo)
    for k in list(wmap.keys()):
        if not k.endswith(".weight"):
            continue
        prefix = k[:-len(".weight")]
        algo = classify_module(prefix, args.profile)
        if algo is not None:
            to_quant[k] = (prefix, algo)

    print(f"Profile={args.profile} top_k={args.top_k}: quantizing {len(to_quant)} dense tensors", flush=True)

    # Identify which base shards contain ANY tensor we are replacing (or overlay routed experts)
    shards_touched = set()
    for k in to_quant:
        shards_touched.add(wmap[k])
    # Also check overlay keys that aren't in to_quant (e.g., trained routers/norms/shared gates/experts)
    overlay_extra = {}
    for k, v in overlay.items():
        if k in wmap and k not in to_quant:
            shards_touched.add(wmap[k])
            overlay_extra[k] = v

    # Symlink untouched base shards (zero copy, instant!)
    all_shards = sorted(set(wmap.values()))
    for sh in all_shards:
        if sh not in shards_touched:
            dst = os.path.join(args.out_dir, sh)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(os.path.join(base, sh), dst)

    # Load all target weights first to compute shared amax for fused W4A16_NVFP4 groups
    raw_weights = {}
    shard_tensors = {}
    for sh in sorted(shards_touched):
        shard_tensors[sh] = {}
        with safe_open(os.path.join(base, sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in to_quant:
                    raw_weights[k] = overlay.get(k, f.get_tensor(k))
                elif k in overlay_extra:
                    shard_tensors[sh][k] = overlay_extra[k]
                else:
                    shard_tensors[sh][k] = f.get_tensor(k)

    # Compute shared amax per fused group for W4A16_NVFP4
    grp_amax = {}
    for k, (prefix, algo) in to_quant.items():
        if algo == "W4A16_NVFP4":
            gk = fused_group_key(prefix)
            am = float(raw_weights[k].float().abs().amax().item())
            grp_amax[gk] = max(grp_amax.get(gk, 0.0), am)

    # Quantize all dense weights and put into one clean dense shard
    dense_shard_name = "model-dense-quant.safetensors"
    dense_tensors = {}
    errs = {"MXFP8": [], "W4A16_NVFP4": []}
    quant_prefixes = set()

    for k, (prefix, algo) in sorted(to_quant.items()):
        w = raw_weights[k]
        if algo == "MXFP8":
            q, s_u8, rel = quantize_mxfp8(w)
            dense_tensors[f"{prefix}.weight"] = q
            dense_tensors[f"{prefix}.weight_scale_inv"] = s_u8
            wmap[f"{prefix}.weight"] = dense_shard_name
            wmap[f"{prefix}.weight_scale_inv"] = dense_shard_name
            qlayers[prefix] = {"quant_algo": "MXFP8", "group_size": 32}
            errs["MXFP8"].append(rel)
        elif algo == "W4A16_NVFP4":
            gk = fused_group_key(prefix)
            q, s1, s2, rel = quantize_nvfp4_w4a16(w, shared_amax=grp_amax[gk])
            dense_tensors[f"{prefix}.weight"] = q
            dense_tensors[f"{prefix}.weight_scale"] = s1
            dense_tensors[f"{prefix}.weight_scale_2"] = s2
            wmap[f"{prefix}.weight"] = dense_shard_name
            wmap[f"{prefix}.weight_scale"] = dense_shard_name
            wmap[f"{prefix}.weight_scale_2"] = dense_shard_name
            qlayers[prefix] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
            errs["W4A16_NVFP4"].append(rel)
        quant_prefixes.add(prefix)

    # Rewrite only the touched base shards (without the moved dense weights)
    for sh, td in shard_tensors.items():
        if td:
            save_file(td, os.path.join(args.out_dir, sh))
        else:
            # All tensors in this shard moved to dense_shard_name
            pass
    save_file(dense_tensors, os.path.join(args.out_dir, dense_shard_name))

    # Update exclude_modules: remove any pattern matching a quantized prefix
    import fnmatch
    new_exclude = []
    for pat in exclude:
        # Check if pat would exclude any newly quantized module
        # Strip model.language_model. for matching too
        hits = False
        for qp in quant_prefixes:
            cands = [qp]
            if qp.startswith("model.language_model."):
                cands.append("model." + qp[len("model.language_model."):])
                cands.append(qp[len("model.language_model."):])
            if any(fnmatch.fnmatch(c, pat) or c == pat for c in cands):
                hits = True
                break
        if not hits:
            new_exclude.append(pat)

    # Also register fused parent prefixes in quantized_layers so SGLang's _resolve_quant_algo hits directly!
    fused_parents = {}
    for k, (prefix, algo) in to_quant.items():
        gk = fused_group_key(prefix)
        if gk != prefix:
            fused_parents[gk] = qlayers[prefix]
    qlayers.update(fused_parents)

    qcfg["quantization"]["quantized_layers"] = qlayers
    qcfg["quantization"]["exclude_modules"] = new_exclude

    # Sync config.json quantization_config if present
    with open(os.path.join(args.out_dir, "hf_quant_config.json"), "w") as f:
        json.dump(qcfg, f, indent=2)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": base_idx.get("metadata", {}), "weight_map": wmap}, f, indent=2)

    dt = time.time() - t0
    print(f"Exported {args.out_dir} in {dt:.1f}s (touched {len(shards_touched)}/{len(all_shards)} shards)")
    for algo, el in errs.items():
        if el:
            print(f"  {algo:12s}: count={len(el):3d}, mean_rel_err={sum(el)/len(el):.5f}, max_rel_err={max(el):.5f}")

if __name__ == "__main__":
    main()
