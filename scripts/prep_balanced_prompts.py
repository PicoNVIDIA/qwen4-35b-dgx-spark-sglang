#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a 40,000-prompt balanced dataset (60% non-thinking prose/narrative/chat/structured/code/JSON,
40% thinking reasoning/math/code/tools) from offline HF datasets for Stage 4B on-policy DFlash2."""
import glob, json, os, random
import pyarrow.parquet as pq

HF_HUB = "/hf/hub"
OUT = "/work/data/prompts_balanced_40k.jsonl"
rng = random.Random(2026)

def take_parquet_prompts(pattern, max_n, extract_fn):
    files = sorted(glob.glob(pattern))
    out = []
    for f in files:
        tbl = pq.read_table(f)
        cols = tbl.column_names
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            p = extract_fn(r, cols)
            if p and 16 <= len(p) <= 2200:
                out.append(p)
                if len(out) >= max_n:
                    return out
    return out

def from_messages(r, cols):
    msgs = r.get("messages") or r.get("conversations")
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            role = m.get("role") or m.get("from") or ""
            if role in ("user", "human"):
                c = m.get("content") or m.get("value") or ""
                if isinstance(c, str) and c.strip():
                    return c.strip()
    if isinstance(r.get("prompt"), str) and r["prompt"].strip():
        return r["prompt"].strip()
    if isinstance(r.get("text"), str) and r.get("role") == "prompter":
        return r["text"].strip()
    return None

buckets = {}

# 1. ultrachat_200k (heavy prose / narrative / explanations / writing / summarization)
buckets["ultrachat"] = take_parquet_prompts(
    f"{HF_HUB}/datasets--HuggingFaceH4--ultrachat_200k/snapshots/*/data/train_sft-*.parquet",
    11000, from_messages,
)
# 2. oasst2 (conversational prose / explanations / creative)
buckets["oasst2"] = take_parquet_prompts(
    f"{HF_HUB}/datasets--OpenAssistant--oasst2/snapshots/*/data/train-*.parquet",
    4000, from_messages,
)
# 3. tulu-3-sft-mixture (structured tables / JSON / instructions / code / math)
buckets["tulu3"] = take_parquet_prompts(
    f"{HF_HUB}/datasets--allenai--tulu-3-sft-mixture/snapshots/*/data/train-*.parquet",
    11000, from_messages,
)
# 4. open-perfectblend (balanced code / math / prose / structured)
buckets["perfectblend"] = take_parquet_prompts(
    f"{HF_HUB}/datasets--mlabonne--open-perfectblend/snapshots/*/data/train-*.parquet",
    9000, from_messages,
)
# 5. hermes-agent-reasoning-traces (agentic tool calls + multi-step reasoning)
buckets["hermes_traces"] = take_parquet_prompts(
    f"{HF_HUB}/datasets--lambda--hermes-agent-reasoning-traces/snapshots/*/data/train-*.parquet",
    5000, from_messages,
)
# 6. ShareGPT_Vicuna_unfiltered (natural chat / narrative / creative prose)
sg_files = sorted(glob.glob(f"{HF_HUB}/datasets--anon8231489123--ShareGPT_Vicuna_unfiltered/snapshots/*/*.json"))
sg_prompts = []
if sg_files:
    data = json.load(open(sg_files[0]))
    rng.shuffle(data)
    for r in data:
        p = from_messages(r, [])
        if p and 16 <= len(p) <= 2200:
            sg_prompts.append(p)
            if len(sg_prompts) >= 5000:
                break
buckets["sharegpt"] = sg_prompts

for k, v in buckets.items():
    print(f"Loaded bucket {k:14s}: {len(v)}", flush=True)

# Assemble 40,000 deduplicated prompts with explicit thinking / non-thinking mix:
#   60% enable_thinking=False (24,000) -> heavily boosts prose/narrative/chat/structured/code/JSON!
#   40% enable_thinking=True  (16,000) -> preserves & boosts t1/low & t1/high reasoning!
seen = set()
records = []

def add_from(src_name, n_target, thinking_frac):
    items = list(buckets.get(src_name, []))
    rng.shuffle(items)
    added = 0
    for p in items:
        key = p[:160]
        if key in seen:
            continue
        seen.add(key)
        think = (rng.random() < thinking_frac)
        records.append({"prompt": p, "source": src_name, "enable_thinking": think})
        added += 1
        if added >= n_target:
            break
    print(f"Added {added:5d} from {src_name:14s} (think_frac={thinking_frac:.2f})", flush=True)

add_from("ultrachat",     10000, 0.20)
add_from("sharegpt",       4500, 0.20)
add_from("oasst2",         3500, 0.25)
add_from("tulu3",          9500, 0.45)
add_from("perfectblend",   8000, 0.60)
add_from("hermes_traces",  4500, 0.70)

rng.shuffle(records)
with open(OUT, "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

n_think = sum(1 for r in records if r["enable_thinking"])
print(f"Wrote {len(records)} balanced prompts -> {OUT} (non-thinking={len(records)-n_think}, thinking={n_think})", flush=True)
