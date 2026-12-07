#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated ModelOpt MIXED_PRECISION + Full-Expert NVFP4 exporter for Qwen4-35B-A3B.

Re-quantizes trained dense linears + all 40x256 routed MoE experts (gate_up_proj, down_proj)
from --mode full_topk best_overlay.safetensors into exact ModelOpt NVFP4 while preserving
RadixArk calibrated input_scale and sharing weight_scale_2 across gate_proj/up_proj per expert.
"""
import argparse
import fnmatch
import json
import os
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def quantize_nvfp4_batch(w_bf16: torch.Tensor, shared_amax: torch.Tensor = None):
    w = w_bf16.float()
    lead = w.shape[:-2]
    n, k = w.shape[-2], w.shape[-1]
    assert k % 16 == 0, f"NVFP4 requires K%16==0, got {w.shape}"
    amax = w.abs().amax(dim=(-2, -1)) if shared_amax is None else shared_amax.float().to(w.device)
    s2 = (amax / (448.0 * 6.0)).clamp(min=1e-12)
    blocks = w.reshape(*lead, n, k // 16, 16)
    b_amax = blocks.abs().amax(dim=-1)
    s2_exp = s2.unsqueeze(-1).unsqueeze(-1)
    s1_fp8 = (b_amax / (6.0 * s2_exp)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    eff_scale = (s1_fp8.float() * s2_exp).clamp(min=1e-12).unsqueeze(-1)
    scaled = blocks / eff_scale
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    mids = E2M1_MIDS.to(mag.device)
    vals_tbl = E2M1_VALS.to(mag.device)
    code = torch.bucketize(mag, mids).to(torch.uint8)
    nibble = ((sign << 3) | code).reshape(*lead, n, k)
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).contiguous()
    dq = (vals_tbl[code.long()] * torch.where(sign.bool(), -1.0, 1.0) * eff_scale).reshape(*lead, n, k)
    rel_err = float(((dq - w).norm() / (w.norm() + 1e-12)).item())
    return packed.cpu(), s1_fp8.contiguous().cpu(), s2.float().cpu(), rel_err


def classify_module(prefix: str, profile: str):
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
    if profile == "target_c_nvfp4":
        if is_lm_head or is_shared or is_hc_lr or is_gdn or is_qsa or is_ple_proj:
            return "W4A16_NVFP4"
    return None


def fused_group_key(prefix: str):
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
    ap.add_argument("--base-nvfp4", required=True)
    ap.add_argument("--overlay-pt", required=True)
    ap.add_argument("--profile", default="target_c_nvfp4")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Exporting full-topk checkpoint on device={device}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.abspath(args.base_nvfp4)

    for fn in os.listdir(base):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            continue
        src = os.path.join(base, fn)
        dst = os.path.join(args.out_dir, fn)
        if os.path.isfile(src):
            shutil.copy2(src, dst)

    cfg = json.load(open(os.path.join(base, "config.json")))
    if "text_config" in cfg:
        cfg["text_config"]["num_experts_per_tok"] = args.top_k
    else:
        cfg["num_experts_per_tok"] = args.top_k

    base_idx = json.load(open(os.path.join(base, "model.safetensors.index.json")))
    wmap = dict(base_idx["weight_map"])
    qcfg = json.load(open(os.path.join(base, "hf_quant_config.json")))
    qlayers = dict(qcfg["quantization"]["quantized_layers"])
    exclude = list(qcfg["quantization"].get("exclude_modules", []))

    with safe_open(args.overlay_pt, framework="pt", device="cpu") as ovf:
        ov_keys = set(ovf.keys())
        expert_layers = sorted(
            int(k.split(".layers.")[1].split(".")[0])
            for k in ov_keys
            if k.endswith(".mlp.experts.gate_up_proj") and k.startswith("model.language_model.layers.")
        )
        print(f"Overlay has {len(ov_keys)} tensors ({len(expert_layers)} full-expert MoE layers)", flush=True)
        dense_ov = {k: ovf.get_tensor(k) for k in ov_keys if ".mlp.experts." not in k}

    to_quant = {}
    for k in list(wmap.keys()):
        if not k.endswith(".weight"):
            continue
        prefix = k[:-len(".weight")]
        algo = classify_module(prefix, args.profile)
        if algo is not None:
            to_quant[k] = (prefix, algo)

    shards_touched = set()
    for k in to_quant:
        shards_touched.add(wmap[k])
    overlay_extra = {}
    for k, v in dense_ov.items():
        if k in wmap and k not in to_quant:
            shards_touched.add(wmap[k])
            overlay_extra[k] = v

    if expert_layers:
        el_set = set(expert_layers)
        for k, sh in wmap.items():
            if ".mlp.experts." in k and k.startswith("model.language_model.layers."):
                L = int(k.split(".layers.")[1].split(".")[0])
                if L in el_set:
                    shards_touched.add(sh)

    all_shards = sorted(set(wmap.values()))
    for sh in all_shards:
        if sh not in shards_touched:
            dst = os.path.join(args.out_dir, sh)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(os.path.join(base, sh), dst)

    raw_weights = {}
    shard_tensors = {}
    for sh in sorted(shards_touched):
        shard_tensors[sh] = {}
        with safe_open(os.path.join(base, sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in to_quant:
                    raw_weights[k] = dense_ov.get(k, f.get_tensor(k))
                elif k in overlay_extra:
                    shard_tensors[sh][k] = overlay_extra[k]
                else:
                    shard_tensors[sh][k] = f.get_tensor(k)

    grp_amax = {}
    for k, (prefix, algo) in to_quant.items():
        gk = fused_group_key(prefix)
        am = float(raw_weights[k].float().abs().amax().item())
        grp_amax[gk] = max(grp_amax.get(gk, 0.0), am)

    dense_shard_name = "model-dense-quant.safetensors"
    dense_tensors = {}
    dense_errs = []
    quant_prefixes = set()
    for k, (prefix, algo) in to_quant.items():
        gk = fused_group_key(prefix)
        q, s1, s2, rel = quantize_nvfp4_batch(
            raw_weights[k].to(device), shared_amax=torch.tensor(grp_amax[gk], device=device)
        )
        dense_tensors[f"{prefix}.weight"] = q
        dense_tensors[f"{prefix}.weight_scale"] = s1
        dense_tensors[f"{prefix}.weight_scale_2"] = s2
        wmap[f"{prefix}.weight"] = dense_shard_name
        wmap[f"{prefix}.weight_scale"] = dense_shard_name
        wmap[f"{prefix}.weight_scale_2"] = dense_shard_name
        qlayers[prefix] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        dense_errs.append(rel)
        quant_prefixes.add(prefix)
    del raw_weights, dense_ov

    exp_errs = []
    if expert_layers:
        with safe_open(args.overlay_pt, framework="pt", device="cpu") as ovf:
            for L in expert_layers:
                gu = ovf.get_tensor(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj").to(device)
                dn = ovf.get_tensor(f"model.language_model.layers.{L}.mlp.experts.down_proj").to(device)
                E, twoN, K = gu.shape
                N = twoN // 2
                gate = gu[:, :N, :]
                up = gu[:, N:, :]
                gu_amax = torch.maximum(gate.abs().amax(dim=(-2, -1)), up.abs().amax(dim=(-2, -1)))
                gq, gs1, gs2, gerr = quantize_nvfp4_batch(gate, shared_amax=gu_amax)
                uq, us1, us2, uerr = quantize_nvfp4_batch(up, shared_amax=gu_amax)
                dq, ds1, ds2, derr = quantize_nvfp4_batch(dn)
                exp_errs.extend([gerr, uerr, derr])
                del gu, dn, gate, up
                for e in range(E):
                    for pname, pq, ps1, ps2 in (
                        ("gate_proj", gq[e], gs1[e], gs2[e]),
                        ("up_proj", uq[e], us1[e], us2[e]),
                        ("down_proj", dq[e], ds1[e], ds2[e]),
                    ):
                        base_p = f"model.language_model.layers.{L}.mlp.experts.{e}.{pname}"
                        shard_tensors[wmap[f"{base_p}.weight"]][f"{base_p}.weight"] = pq.contiguous()
                        shard_tensors[wmap[f"{base_p}.weight_scale"]][f"{base_p}.weight_scale"] = ps1.contiguous()
                        shard_tensors[wmap[f"{base_p}.weight_scale_2"]][f"{base_p}.weight_scale_2"] = ps2.reshape(())
                if (L + 1) % 10 == 0 or L == expert_layers[-1]:
                    print(f"  Re-quantized MoE experts through layer {L+1}/{len(expert_layers)} (mean_err={sum(exp_errs)/len(exp_errs):.5f})", flush=True)

    for sh, td in shard_tensors.items():
        if td:
            save_file(td, os.path.join(args.out_dir, sh))
    save_file(dense_tensors, os.path.join(args.out_dir, dense_shard_name))

    new_exclude = []
    for pat in exclude:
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

    for k, (prefix, algo) in to_quant.items():
        gk = fused_group_key(prefix)
        if gk != prefix:
            qlayers[gk] = qlayers[prefix]

    qcfg["quantization"]["quantized_layers"] = qlayers
    qcfg["quantization"]["exclude_modules"] = new_exclude

    with open(os.path.join(args.out_dir, "hf_quant_config.json"), "w") as f:
        json.dump(qcfg, f, indent=2)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": base_idx.get("metadata", {}), "weight_map": wmap}, f, indent=2)

    dt = time.time() - t0
    print(f"Exported FULL-TOPK {args.out_dir} in {dt:.1f}s (dense_err={sum(dense_errs)/len(dense_errs):.5f}, exp_err={sum(exp_errs)/max(1,len(exp_errs)):.5f})", flush=True)


if __name__ == "__main__":
    main()
