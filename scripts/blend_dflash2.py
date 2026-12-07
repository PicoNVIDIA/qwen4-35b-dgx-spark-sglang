#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create blended DFlash2 checkpoints: w = shipped + alpha * (tuned - shipped)."""
import argparse
import os
import shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shipped-dir", required=True)
    ap.add_argument("--tuned-dir", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in os.listdir(args.shipped_dir):
        if fn.endswith(".safetensors"):
            continue
        src = os.path.join(args.shipped_dir, fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out_dir, fn))

    ship_sf = os.path.join(args.shipped_dir, "model.safetensors")
    tuned_sf = os.path.join(args.tuned_dir, "model.safetensors")
    sd_s, sd_t = {}, {}
    with safe_open(ship_sf, framework="pt", device="cpu") as f:
        for k in f.keys():
            sd_s[k] = f.get_tensor(k)
    with safe_open(tuned_sf, framework="pt", device="cpu") as f:
        for k in f.keys():
            sd_t[k] = f.get_tensor(k)

    out_sd = {}
    matched = 0
    for k, ws in sd_s.items():
        if k in sd_t and sd_t[k].shape == ws.shape:
            blended = ws.float() + args.alpha * (sd_t[k].float() - ws.float())
            out_sd[k] = blended.to(ws.dtype).contiguous()
            matched += 1
        else:
            out_sd[k] = ws
    save_file(out_sd, os.path.join(args.out_dir, "model.safetensors"))
    print(f"Blended alpha={args.alpha:.2f} ({matched}/{len(sd_s)} tensors) -> {args.out_dir}", flush=True)

if __name__ == "__main__":
    main()
