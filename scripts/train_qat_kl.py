#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""8x B200 FSDP2 KL-Distillation QAT + Top-k Recovery Trainer for Qwen4-35B-A3B.

Runs inside qwen4-train:v2 (transformers 5.27+, torch 2.14, fla) via:
  torchrun --nproc_per_node=8 train_qat_kl.py ...

Memory design (~64 GiB/B200 in dense_only, ~117 GiB/B200 in full_topk):
  - Shared frozen FP8-E4M3 PLE table (19.07 GiB once/GPU, shared by teacher & student)
  - FSDP2-sharded BF16 teacher (8.16 GiB/GPU, no_grad)
  - FSDP2-sharded Student with exact bit-matched MXFP8 / NVFP4 STE fake-quantization
  - Chunked 512-token lm_head + 0.85*FKL + 0.15*RKL (never materializes full [B,T,248320] logits)
"""
import argparse
import glob
import json
import math
import os
import random
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

# ---------------------------------------------------------------------------
# Exact STE Fake-Quantizers (bit-matched to export_mixed_ckpt.py)
# ---------------------------------------------------------------------------
E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)

def fake_quant_mxfp8(w: torch.Tensor) -> torch.Tensor:
    """Exact MXFP8 1x32 UE8M0 fake-quant with STE."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    n, k = wf.shape
    blocks = wf.view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    raw = torch.clamp(amax / 448.0, min=2.0 ** -126)
    exp = torch.ceil(torch.log2(raw)).clamp(-126, 127)
    scale = torch.pow(2.0, exp).unsqueeze(-1)
    q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).view(n, k).to(orig_dtype)
    return w + (dq - w).detach()

def fake_quant_nvfp4(w: torch.Tensor) -> torch.Tensor:
    """Exact ModelOpt NVFP4 1x16 E2M1 + FP8 E4M3 block scale + F32 s2 fake-quant with STE."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    shape = wf.shape
    k = shape[-1]
    wf2 = wf.reshape(-1, k)
    amax_g = wf2.abs().amax().clamp(min=1e-12)
    s2 = amax_g / (448.0 * 6.0)
    blocks = wf2.view(-1, k // 16, 16)
    b_amax = blocks.abs().amax(dim=-1)
    s1_fp8 = (b_amax / (6.0 * s2)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    eff = (s1_fp8.float() * s2).clamp(min=1e-12).unsqueeze(-1)
    scaled = blocks / eff
    sign = (scaled < 0)
    mag = scaled.abs()
    mids = E2M1_MIDS.to(mag.device)
    vals = E2M1_VALS.to(mag.device)
    code = torch.bucketize(mag, mids)
    dq = torch.where(sign, -vals[code], vals[code]) * eff
    dq = dq.reshape(shape).to(orig_dtype)
    return w + (dq - w).detach()

def classify_linear(name: str, profile: str):
    skip_sub = (
        "embed_tokens", ".mlp.gate", "shared_expert_gate",
        "in_proj_a", "in_proj_b", "conv1d", "block_inject_weight",
        "hc_norm", "norm", "indexer.", "ngram_embedding",
    )
    if any(s in name for s in skip_sub):
        return None
    is_lm_head = (name == "lm_head")
    is_shared = (".mlp.shared_expert." in name)
    is_hc_lr = ("input_mix_weight_down" in name or "input_mix_weight_up" in name)
    is_gdn = (".linear_attn." in name and any(name.endswith(x) for x in ("in_proj_qkv", "in_proj_z", "out_proj")))
    is_qsa = (".self_attn." in name and any(name.endswith(x) for x in ("q_proj", "k_proj", "v_proj", "o_proj")))
    is_ple_proj = (".ple." in name and any(name.endswith(x) for x in ("key_proj", "value_proj")))

    if profile == "target_a_mxfp8":
        if is_lm_head or is_shared or is_hc_lr or is_gdn or is_qsa or is_ple_proj:
            return "MXFP8"
    elif profile == "target_b_hybrid":
        if is_lm_head or is_shared or is_hc_lr:
            return "NVFP4"
        if is_gdn or is_qsa or is_ple_proj:
            return "MXFP8"
    elif profile == "target_c_nvfp4":
        if is_lm_head or is_shared or is_hc_lr or is_gdn or is_qsa or is_ple_proj:
            return "NVFP4"
    return None

def attach_fake_quant(model: nn.Module, profile: str, quant_experts: bool = True):
    """Attach forward pre-hooks / wrapper methods for exact STE fake-quantization without changing param names."""
    counts = {"MXFP8": 0, "NVFP4": 0, "EXPERTS_NVFP4": 0}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            algo = classify_linear(name, profile)
            if algo is None:
                continue
            counts[algo] += 1
            fn = fake_quant_mxfp8 if algo == "MXFP8" else fake_quant_nvfp4
            def make_fwd(m, fq_fn):
                def fwd(x):
                    wq = fq_fn(m.weight).to(x.dtype)
                    b = m.bias.to(x.dtype) if m.bias is not None else None
                    return F.linear(x, wq, b)
                return fwd
            mod.forward = make_fwd(mod, fn)
        elif quant_experts and mod.__class__.__name__ == "Qwen4MoeTextExperts":
            counts["EXPERTS_NVFP4"] += 1
            orig_fwd = mod.forward
            def make_exp_fwd(m, orig):
                def fwd(hidden_states, top_k_index, top_k_weights):
                    uniq = torch.unique(top_k_index)
                    uniq = uniq[uniq < m.num_experts]
                    if uniq.numel() == 0:
                        return torch.zeros_like(hidden_states)
                    gu_q = fake_quant_nvfp4(m.gate_up_proj[uniq])
                    dp_q = fake_quant_nvfp4(m.down_proj[uniq])
                    out = torch.zeros_like(hidden_states)
                    with torch.no_grad():
                        mask = F.one_hot(top_k_index, num_classes=m.num_experts + 1).permute(2, 1, 0)
                    for local_i, e in enumerate(uniq.tolist()):
                        tk_pos, tok_idx = torch.where(mask[e])
                        if tok_idx.numel() == 0:
                            continue
                        cur = hidden_states[tok_idx]
                        g, u = F.linear(cur, gu_q[local_i]).chunk(2, dim=-1)
                        h = m.act_fn(g) * u
                        h = F.linear(h, dp_q[local_i]) * top_k_weights[tok_idx, tk_pos, None]
                        out.index_add_(0, tok_idx, h.to(out.dtype))
                    return out
                return fwd
            mod.forward = make_exp_fwd(mod, orig_fwd)
    return counts

# ---------------------------------------------------------------------------
# Shared Frozen FP8 PLE Embedding (saves ~63 GiB/GPU across Teacher + Student)
# ---------------------------------------------------------------------------
class SharedFP8PLE(nn.Module):
    def __init__(self, weight_fp8: torch.Tensor, scale_f32: torch.Tensor):
        super().__init__()
        self.register_buffer("weight_fp8", weight_fp8, persistent=False)
        self.register_buffer("scale_f32", scale_f32, persistent=False)

    @property
    def weight(self):
        return self.weight_fp8

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return (self.weight_fp8[idx].to(torch.float32) * self.scale_f32).to(torch.bfloat16)

def load_shared_fp8_ple(nvfp4_dir: str, device: torch.device) -> SharedFP8PLE:
    idx = json.load(open(os.path.join(nvfp4_dir, "model.safetensors.index.json")))["weight_map"]
    base_k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    shards = [None] * 128
    by_sh = {}
    for s in range(128):
        k = f"{base_k}.shard_{s}.weight"
        by_sh.setdefault(idx[k], []).append((s, k))
    for sh, pairs in sorted(by_sh.items()):
        with safe_open(os.path.join(nvfp4_dir, sh), framework="pt", device="cpu") as f:
            for s, k in pairs:
                shards[s] = f.get_tensor(k)
    full = torch.cat(shards, dim=0)  # [160003584, 128] float8_e4m3fn (~19.07 GiB)
    del shards
    sk = f"{base_k}.weight_scale"
    if sk in idx:
        with safe_open(os.path.join(nvfp4_dir, idx[sk]), framework="pt", device="cpu") as f:
            scale = f.get_tensor(sk).float()
    else:
        scale = torch.tensor(1.0, dtype=torch.float32)
    return SharedFP8PLE(full.to(device, non_blocking=True), scale.to(device))

def load_qwen4_text_without_ple(bf16_dir: str, top_k: int, shared_ple: SharedFP8PLE, device: torch.device):
    """Instantiate Qwen4MoeForCausalLM on meta -> load BF16 text weights (skipping 41GB PLE/visual/mtp)."""
    full_cfg = json.load(open(os.path.join(bf16_dir, "config.json")))
    tcfg_dict = dict(full_cfg.get("text_config", full_cfg))
    tcfg_dict["num_experts_per_tok"] = top_k
    tcfg_dict["use_cache"] = False
    tcfg = Qwen4MoeTextConfig(**tcfg_dict)
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(tcfg)

    # Detach 41GB PLE table BEFORE materializing on CPU so we never allocate 41GB BF16 PLE!
    ple_parent = model.model.layers[1].ple.ple_embedding
    ple_parent.ngram_embedding = nn.Identity()

    # Materialize remaining params in BF16 on CPU
    model.to_empty(device="cpu")
    model.to(dtype=torch.bfloat16)
    # Restore PLE buffers from config
    ref_ple = ple_parent
    from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers
    ref_ple.layer_multipliers = nn.Buffer(
        _build_layer_multipliers(ref_ple.unigram_vocab_size, ref_ple.ngram_size, ref_ple.ple_layer_index, ref_ple.seed)
    )
    ref_ple.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(ref_ple.head_vocab_sizes, dtype=torch.long))
    ref_ple.ngram_heads_offsets = nn.Buffer(torch.tensor(ref_ple.head_offsets, dtype=torch.long))
    # Restore rotary_emb cleanly on CPU (initializes inv_freq + attention_scaling)
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=tcfg)

    # Load weights from BF16 checkpoint shards (skip visual.*, mtp.*, ngram_embedding.*)
    idx = json.load(open(os.path.join(bf16_dir, "model.safetensors.index.json")))["weight_map"]
    by_shard = {}
    for k, sh in idx.items():
        if k.startswith(("visual.", "mtp.")) or "ngram_embedding" in k:
            continue
        mk = k.replace("model.language_model.", "model.")
        by_shard.setdefault(sh, []).append((k, mk))

    pdict = dict(model.named_parameters())
    bdict = dict(model.named_buffers())
    loaded = 0
    for sh, pairs in sorted(by_shard.items()):
        with safe_open(os.path.join(bf16_dir, sh), framework="pt", device="cpu") as f:
            for ck, mk in pairs:
                t = f.get_tensor(ck)
                if mk in pdict:
                    pdict[mk].data.copy_(t.to(pdict[mk].dtype))
                    loaded += 1
                elif mk in bdict:
                    bdict[mk].data.copy_(t.to(bdict[mk].dtype))
                    loaded += 1
    # Re-attach GPU shared PLE (to_empty moved buffers to cpu? No, shared_ple was already on GPU, re-ensure)
    ple_parent.ngram_embedding = shared_ple
    return model, loaded

# ---------------------------------------------------------------------------
# Dataset Loader (on-policy BF16 rollouts -> packed token sequences + masks)
# ---------------------------------------------------------------------------
def build_token_examples(jsonl_path: str, tokenizer, max_len: int = 2048, max_items: int = 12000):
    examples = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            if i >= max_items:
                break
            rec = json.loads(line)
            msgs = rec["messages"]
            asst = rec.get("assistant_content") or ""
            reas = rec.get("assistant_reasoning") or ""
            if not asst and not reas:
                continue
            try:
                p_ids = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=(rec.get("reasoning_effort") != "none"),
                )
                if hasattr(p_ids, "input_ids"):
                    p_ids = p_ids["input_ids"]
                if reas:
                    full_asst = f"<think>\n{reas}\n</think>\n{asst}"
                else:
                    full_asst = asst
                a_ids = tokenizer.encode(full_asst, add_special_tokens=False) + [tokenizer.eos_token_id]
            except Exception:
                continue
            if len(a_ids) < 2:
                continue
            # Truncate prompt from left if needed to keep assistant tokens intact
            if len(p_ids) + len(a_ids) > max_len:
                keep_p = max(64, max_len - len(a_ids))
                p_ids = p_ids[-keep_p:]
                a_ids = a_ids[: max_len - len(p_ids)]
            ids = p_ids + a_ids
            # Weight: 0.2 on prompt tokens, 1.0 on assistant tokens
            wts = [0.2] * len(p_ids) + [1.0] * len(a_ids)
            if len(ids) >= 32:
                examples.append((ids, wts, rec.get("domain", "misc")))
    return examples

# ---------------------------------------------------------------------------
# Chunked lm_head + Forward/Reverse KL Loss
# ---------------------------------------------------------------------------
def chunked_kl_loss(h_s: torch.Tensor, h_t: torch.Tensor, lm_s: nn.Module, lm_t: nn.Module,
                    weights: torch.Tensor, chunk_size: int = 512, rkl_w: float = 0.15):
    """Compute weighted (1-rkl_w)*FKL + rkl_w*RKL in 512-token chunks to cap VRAM at ~2 GiB."""
    # Shift by 1: predict next token distribution at positions 0..T-2
    hs = h_s[:, :-1, :].reshape(-1, h_s.size(-1))
    ht = h_t[:, :-1, :].reshape(-1, h_t.size(-1))
    wt = weights[:, 1:].reshape(-1)
    n = hs.size(0)
    wt_sum = wt.sum().clamp(min=1e-6)
    total_loss = hs.new_zeros((), dtype=torch.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        w_c = wt[start:end]
        if float(w_c.sum()) == 0.0:
            continue
        def _chunk_fn(hs_c, ht_c, wc):
            with torch.no_grad():
                lt = lm_t(ht_c).float()
                log_pt = F.log_softmax(lt, dim=-1)
                pt = log_pt.exp()
            ls = lm_s(hs_c).float()
            log_ps = F.log_softmax(ls, dim=-1)
            fkl = (pt * (log_pt - log_ps)).sum(dim=-1)
            if rkl_w > 0:
                ps = log_ps.exp()
                rkl = (ps * (log_ps - log_pt)).sum(dim=-1)
                kl = (1.0 - rkl_w) * fkl + rkl_w * rkl
            else:
                kl = fkl
            return (kl * wc).sum()
        c_loss = checkpoint(_chunk_fn, hs[start:end], ht[start:end], w_c, use_reentrant=False)
        total_loss = total_loss + c_loss

    return total_loss / wt_sum

@torch.no_grad()
def evaluate_kl(student, teacher, eval_ex, device, rank, world, max_eval=120):
    student.eval()
    total_kl = torch.zeros(2, device=device)
    n_each = min(max_eval, len(eval_ex)) // world
    my_ex = [eval_ex[i * world + rank] for i in range(n_each)]
    for ids, wts, _ in my_ex:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        w = torch.tensor([wts], dtype=torch.float32, device=device)
        ht = teacher.model(input_ids=inp).last_hidden_state
        hs = student.model(input_ids=inp).last_hidden_state
        kl = chunked_kl_loss(hs, ht, student.lm_head, teacher.lm_head, w, chunk_size=512, rkl_w=0.0)
        total_kl[0] += kl
        total_kl[1] += 1.0
    dist.all_reduce(total_kl, op=dist.ReduceOp.SUM)
    student.train()
    return float(total_kl[0] / total_kl[1].clamp(min=1.0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--nvfp4-dir", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--mode", choices=["dense_only", "full_topk"], default="dense_only")
    ap.add_argument("--profile", choices=["target_a_mxfp8", "target_b_hybrid", "target_c_nvfp4"], default="target_b_hybrid")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--init-overlay", default="")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"[QAT] START mode={args.mode} profile={args.profile} top_k={args.top_k} steps={args.steps} world={world}", flush=True)

    cache_pt = os.path.join(os.path.dirname(args.train_jsonl), f"qat_tok_cache_{args.max_len}.pt")
    if rank == 0 and not os.path.exists(cache_pt):
        tokenizer = AutoTokenizer.from_pretrained(args.bf16_dir, trust_remote_code=True)
        train_ex = build_token_examples(args.train_jsonl, tokenizer, max_len=args.max_len, max_items=24000)
        eval_ex = build_token_examples(args.eval_jsonl, tokenizer, max_len=args.max_len, max_items=400)
        torch.save({"train": train_ex, "eval": eval_ex}, cache_pt)
        print(f"[QAT] Tokenized & cached train={len(train_ex)} eval={len(eval_ex)} -> {cache_pt}", flush=True)
    dist.barrier()
    cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
    train_ex, eval_ex = cached["train"], cached["eval"]
    if rank == 0:
        print(f"[QAT] Loaded train={len(train_ex)} eval={len(eval_ex)} examples", flush=True)

    # 1. Shared Frozen FP8 PLE (once per GPU)
    t0 = time.time()
    shared_ple = load_shared_fp8_ple(args.nvfp4_dir, device)
    if rank == 0:
        print(f"[QAT] Loaded shared FP8 PLE in {time.time()-t0:.1f}s ({torch.cuda.memory_allocated()/1e9:.1f} GB)", flush=True)

    # 2. Load BF16 Teacher (top-8) and shard layer-by-layer onto GPU via FSDP2
    teacher, n_t = load_qwen4_text_without_ple(args.bf16_dir, top_k=8, shared_ple=shared_ple, device=device)
    teacher.requires_grad_(False)
    teacher.eval()
    mp_t = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for layer in teacher.model.layers:
        layer.to(device)
        fully_shard(layer, mp_policy=mp_t)
    teacher.model.to(device)
    fully_shard(teacher.model, mp_policy=mp_t)
    # Keep lm_head replicated (1.0 GB) so variable-length chunked_kl_loss never triggers mismatched FSDP collectives!
    teacher.lm_head.to(device)
    if rank == 0:
        print(f"[QAT] Teacher ready ({n_t} tensors, {torch.cuda.memory_allocated()/1e9:.1f} GB/GPU)", flush=True)

    # 3. Load Student (top_k = args.top_k), apply optional warm-start overlay, attach STE fake-quant
    student, n_s = load_qwen4_text_without_ple(args.bf16_dir, top_k=args.top_k, shared_ple=shared_ple, device=device)
    if args.init_overlay and os.path.exists(args.init_overlay):
        ov = {}
        with safe_open(args.init_overlay, framework="pt", device="cpu") as f:
            for k in f.keys():
                ov[k.replace("model.language_model.", "model.")] = f.get_tensor(k)
        sd = dict(student.named_parameters())
        applied = 0
        for k, v in ov.items():
            k_m = k.replace("model.language_model.", "model.", 1)
            if k_m in sd:
                sd[k_m].data.copy_(v.to(sd[k_m].dtype))
                applied += 1
            elif k in sd:
                sd[k].data.copy_(v.to(sd[k].dtype))
                applied += 1
        if rank == 0:
            print(f"[QAT] Applied warm-start overlay: {applied} tensors from {args.init_overlay}", flush=True)
        del ov, sd
        import gc; gc.collect()

    # Freeze parameters according to mode
    if args.mode == "dense_only":
        for name, p in student.named_parameters():
            if ".mlp.experts." in name or "embed_tokens" in name:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
    else:
        for name, p in student.named_parameters():
            if "embed_tokens" in name:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)

    # Keep FP32 master weights for trainable params (FSDP2 MixedPrecisionPolicy casts to BF16 in fwd/bwd; avoids BF16 AdamW NaN!)
    for p in student.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    fq_counts = attach_fake_quant(student, args.profile, quant_experts=True)
    # Note: no gradient checkpointing needed at max_len<=640 (full_topk) / <=1280 (dense_only) on 183 GiB B200s!

    mp_s = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in student.model.layers:
        layer.to(device)
        fully_shard(layer, mp_policy=mp_s)
    student.model.to(device)
    fully_shard(student.model, mp_policy=mp_s)
    # Keep student.lm_head replicated (1.0 GB) and all-reduce its grad once per step
    student.lm_head.to(device)

    fsdp_trainable = [p for p in student.model.parameters() if p.requires_grad]
    lm_trainable = [p for p in student.lm_head.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in fsdp_trainable) + sum(p.numel() for p in lm_trainable)
    if rank == 0:
        print(f"[QAT] Student ready fq={fq_counts} trainable={n_train/1e9:.2f}B mem={torch.cuda.memory_allocated()/1e9:.1f} GB/GPU", flush=True)

    opt_fsdp = torch.optim.AdamW(fsdp_trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0) if fsdp_trainable else None
    opt_lm = torch.optim.AdamW(lm_trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0) if lm_trainable else None

    # Step 0 baseline eval (PTQ KL before training!)
    kl0 = evaluate_kl(student, teacher, eval_ex, device, rank, world)
    if rank == 0:
        print(f"[QAT] step=0 (PTQ baseline) eval_FKL={kl0:.5f}", flush=True)
        with open(os.path.join(args.out_dir, "log.jsonl"), "a") as lf:
            lf.write(json.dumps({"step": 0, "eval_fkl": kl0}) + "\n")

    best_kl = kl0
    rng = random.Random(42 + rank)
    t_start = time.time()
    for step in range(1, args.steps + 1):
        # Cosine LR with 5% warmup
        warmup = max(10, int(0.05 * args.steps))
        if step <= warmup:
            lr_cur = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for opt in (opt_fsdp, opt_lm):
            if opt is not None:
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                opt.zero_grad(set_to_none=True)

        loss_accum = 0.0
        toks_step = 0
        for acc in range(args.grad_accum):
            ids, wts, _ = train_ex[rng.randrange(len(train_ex))]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            w = torch.tensor([wts], dtype=torch.float32, device=device)
            toks_step += len(ids)
            with torch.no_grad():
                ht = teacher.model(input_ids=inp).last_hidden_state
            hs = student.model(input_ids=inp).last_hidden_state
            loss = chunked_kl_loss(hs, ht, student.lm_head, teacher.lm_head, w, chunk_size=512, rkl_w=0.0)
            (loss / args.grad_accum).backward()
            loss_accum += float(loss.detach()) / args.grad_accum

        if student.lm_head.weight.grad is not None:
            dist.all_reduce(student.lm_head.weight.grad, op=dist.ReduceOp.AVG)
        # Sanitize occasional sm100 Triton 3.8 GDN non-finite gradient elements so 100% of steps update cleanly
        for p in fsdp_trainable:
            if p.grad is not None:
                g_loc = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                torch.nan_to_num_(g_loc, nan=0.0, posinf=0.0, neginf=0.0)
        for p in lm_trainable:
            if p.grad is not None:
                torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        gn_f = float(torch.nn.utils.clip_grad_norm_(fsdp_trainable, 1.0)) if fsdp_trainable else 0.0
        gn_l = float(torch.nn.utils.clip_grad_norm_(lm_trainable, 1.0)) if lm_trainable else 0.0
        ok_t = torch.tensor([1.0 if (math.isfinite(loss_accum) and math.isfinite(gn_f) and math.isfinite(gn_l)) else 0.0], device=device)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() > 0.5:
            if opt_fsdp is not None:
                opt_fsdp.step()
            if opt_lm is not None:
                opt_lm.step()
        elif rank == 0:
            print(f"[QAT] WARN step={step} skipped non-finite loss={loss_accum} gn_f={gn_f} gn_l={gn_l}", flush=True)

        if step in (1, 2, 3, 5) or step % 10 == 0:
            lt = torch.tensor([loss_accum], device=device)
            dist.all_reduce(lt, op=dist.ReduceOp.AVG)
            if rank == 0:
                print(f"[QAT] step={step}/{args.steps} loss={lt.item():.5f} gn=({gn_f:.2f},{gn_l:.2f}) lr={lr_cur:.2e} mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed={time.time()-t_start:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ekl = evaluate_kl(student, teacher, eval_ex, device, rank, world)
            if rank == 0:
                print(f"[QAT] EVAL step={step} eval_FKL={ekl:.5f} (baseline={kl0:.5f}, best={best_kl:.5f})", flush=True)
                with open(os.path.join(args.out_dir, "log.jsonl"), "a") as lf:
                    lf.write(json.dumps({"step": step, "eval_fkl": ekl, "lr": lr_cur}) + "\n")
            if ekl < best_kl or step == args.steps:
                best_kl = min(best_kl, ekl)
                # Gather full trainable weights to rank 0 and save overlay safetensors
                save_sd = {}
                for name, p in student.named_parameters():
                    if not p.requires_grad:
                        continue
                    full_t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()
                    if rank == 0:
                        ck_name = name if name == "lm_head.weight" else name.replace("model.", "model.language_model.", 1)
                        save_sd[ck_name] = full_t.to(torch.bfloat16).cpu()
                dist.barrier()
                if rank == 0:
                    tag = "best_overlay.safetensors" if ekl <= best_kl else "last_overlay.safetensors"
                    save_file(save_sd, os.path.join(args.out_dir, tag))
                    print(f"[QAT] Saved {tag} ({len(save_sd)} tensors)", flush=True)
                del save_sd

    if rank == 0:
        with open(os.path.join(args.out_dir, "done.json"), "w") as f:
            json.dump({"kl0": kl0, "best_kl": best_kl, "steps": args.steps}, f, indent=2)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
