#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render SVG banner, charts, and local HTML preview from results/summary.json and assets/theme.json.

    python3 tools/make_assets.py

Standard library only. Edit assets/theme.json to restyle and re-run.
"""
import html
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
T = json.loads((ROOT / "assets" / "theme.json").read_text())
S = json.loads((ROOT / "results" / "summary.json").read_text())
FONT = T["font"]


def esc(s):
    return html.escape(str(s), quote=True)


def text(x, y, s, size=16, fill=None, weight=400, anchor="start", spacing=0):
    sp = f' letter-spacing="{spacing}"' if spacing else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill or T["text"]}" text-anchor="{anchor}"{sp}>{esc(s)}</text>'
    )


def frame(w, h, body):
    r = T["radius"]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">\n'
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="{r}" fill="{T["panel"]}" stroke="{T["panel_border"]}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def banner():
    b = T["banner"]
    w, h, r = 1280, 412, T["radius"]
    warn_h = 48
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'<defs><clipPath id="c"><rect width="{w}" height="{h}" rx="{r}"/></clipPath>'
        f'<linearGradient id="g" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{T["accent_dim"]}"/>'
        f'<stop offset="1" stop-color="{T["accent"]}"/></linearGradient></defs>',
        f'<g clip-path="url(#c)"><rect width="{w}" height="{h}" fill="{T["bg"]}"/>',
    ]
    # Subtle geometric accent on right below warning bar
    for i in range(6):
        x = 950 + i * 60
        op = 0.16 + 0.10 * i
        out.append(
            f'<polygon points="{x},{warn_h} {x + 32},{warn_h} {x - 76},{warn_h + 210} {x - 108},{warn_h + 210}" '
            f'fill="url(#g)" opacity="{op:.2f}"/>'
        )
    # Full-width red research warning banner at top
    out.append(f'<rect x="0" y="0" width="{w}" height="{warn_h}" fill="{T["danger_bg"]}"/>')
    out.append(f'<line x1="0" y1="{warn_h}" x2="{w}" y2="{warn_h}" stroke="{T["danger_border"]}" stroke-width="2"/>')
    out.append(text(w / 2, 31, b["warning"], 20, T["danger_text"], 800, "middle", spacing=2.5))
    # Left accent bar below warning
    out.append(f'<rect x="0" y="{warn_h}" width="10" height="{h - warn_h}" fill="{T["accent"]}"/>')
    out.append(text(58, warn_h + 48, b["kicker"], 15, T["accent"], 700, spacing=2.2))
    out.append(text(56, warn_h + 124, b["title"], 64, T["text"], 800))
    out.append(text(58, warn_h + 166, b["subtitle"], 22, T["muted"], 400))

    tiles = b["tiles"]
    gap, x0, y0, th = 18, 58, warn_h + 206, 120
    tw = (w - 2 * x0 - gap * (len(tiles) - 1)) / len(tiles)
    for i, t in enumerate(tiles):
        x = x0 + i * (tw + gap)
        out.append(
            f'<rect x="{x:.1f}" y="{y0}" width="{tw:.1f}" height="{th}" rx="10" '
            f'fill="{T["panel"]}" stroke="{T["panel_border"]}"/>'
        )
        out.append(text(x + 22, y0 + 58, t["big"], 44, T["accent"], 800))
        out.append(text(x + 22, y0 + 94, t["small"], 16, T["muted"], 500))
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def chart_workloads():
    rows = S["workloads"]
    w, top, rh = 1040, 122, 36
    h = top + rh * len(rows) + 46
    x0, x1 = 230, 860
    vmax = 285.0
    out = [
        text(36, 46, "Decode throughput by workload (1x DGX Spark, 1.03M lossless BF16 KV)", 24, T["text"], 700),
        text(36, 74, "Greedy single-stream decode (tok/s), mean of 2 runs per prompt. All 16/16 checks pass.", 15, T["muted"]),
        f'<rect x="36" y="90" width="16" height="10" rx="2" fill="{T["accent"]}"/>',
        text(58, 99, "This build (168.0 tok/s mean)", 13, T["text"]),
        f'<rect x="290" y="90" width="16" height="10" rx="2" fill="{T["baseline"]}"/>',
        text(312, 99, "Baseline SGLang (94.7 tok/s mean)", 13, T["muted"]),
    ]
    for k, r in enumerate(rows):
        y = top + k * rh
        out.append(text(x0 - 14, y + 21, r["name"], 14, T["text"], 500, "end"))
        out.append(f'<rect x="{x0}" y="{y + 5}" width="{x1 - x0}" height="22" rx="4" fill="{T["grid"]}" opacity="0.5"/>')
        wc = (x1 - x0) * r["champion"] / vmax
        wb = (x1 - x0) * r["baseline"] / vmax
        out.append(f'<rect x="{x0}" y="{y + 5}" width="{wc:.1f}" height="22" rx="4" fill="{T["accent"]}"/>')
        out.append(f'<rect x="{x0}" y="{y + 11}" width="{wb:.1f}" height="10" rx="2" fill="{T["baseline"]}"/>')
        gain = (r["champion"] / r["baseline"] - 1.0) * 100.0
        out.append(text(x1 + 12, y + 21, f'{r["champion"]:.1f}  (+{gain:.0f}%)', 14, T["accent_bright"], 700))
    out.append(text(36, h - 16, "Source: results/raw/spark_p6_mega_only_bf16kv_suite.log vs results/raw/spark_baseline_suite.log", 13, T["muted"]))
    return frame(w, h, out)


def chart_kv_prefill():
    w, h = 1040, 390
    out = [
        text(36, 46, "Cold prefill throughput (2K to 32K) and KV cache modes", 24, T["text"], 700),
        text(36, 74, "Left: cold prompt prefill on 1x DGX Spark (unique prefix per run, zero radix cache hits). Right: allocated KV tokens.", 15, T["muted"]),
    ]
    # Left panel: prefill grouped bars
    lx0, ly0, lw, lh = 36, 102, 490, 244
    out.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="10" fill="{T["bg"]}" stroke="{T["panel_border"]}"/>')
    out.append(text(lx0 + 20, ly0 + 30, "Cold prefill speed (tok/s)", 16, T["text"], 700))
    out.append(f'<rect x="{lx0 + 240}" y="{ly0 + 18}" width="12" height="10" rx="2" fill="{T["accent"]}"/>')
    out.append(text(lx0 + 258, ly0 + 27, "BF16 KV", 12, T["text"]))
    out.append(f'<rect x="{lx0 + 335}" y="{ly0 + 18}" width="12" height="10" rx="2" fill="{T["secondary"]}"/>')
    out.append(text(lx0 + 353, ly0 + 27, "FP8 KV", 12, T["text"]))

    pf = S["prefill"]
    pmax = 4600.0
    base_y = ly0 + 204
    chart_h = 140
    for i, p in enumerate(pf):
        cx = lx0 + 95 + i * 150
        hb = chart_h * p["bf16_tps"] / pmax
        hf = chart_h * p["fp8_tps"] / pmax
        out.append(f'<rect x="{cx - 42}" y="{base_y - hb:.1f}" width="38" height="{hb:.1f}" rx="4" fill="{T["accent"]}"/>')
        out.append(text(cx - 23, base_y - hb - 6, f'{int(round(p["bf16_tps"])):,}', 12, T["accent_bright"], 700, "middle"))
        out.append(f'<rect x="{cx + 4}" y="{base_y - hf:.1f}" width="38" height="{hf:.1f}" rx="4" fill="{T["secondary"]}"/>')
        out.append(text(cx + 23, base_y - hf - 6, f'{int(round(p["fp8_tps"])):,}', 12, T["secondary"], 700, "middle"))
        out.append(text(cx, base_y + 22, f'{p["ctx"]} ({p["bf16_s"]:.1f}s)', 13, T["muted"], 500, "middle"))

    # Right panel: KV modes comparison
    rx0, ry0, rw, rh_box = 548, 102, 456, 244
    out.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh_box}" rx="10" fill="{T["bg"]}" stroke="{T["panel_border"]}"/>')
    out.append(text(rx0 + 20, ry0 + 30, "KV cache capacity vs decode speed", 16, T["text"], 700))
    kv_max = 3600000.0
    for i, m in enumerate(S["kv_modes"]):
        y = ry0 + 62 + i * 58
        col = T["series"].get(m["id"], T["accent"])
        out.append(text(rx0 + 20, y + 12, m["label"], 14, T["text"], 700))
        out.append(text(rx0 + rw - 20, y + 12, f'{m["kv_label"]} tok  |  {m["suite"]:.1f} suite / {m["t0_off"]:.1f} t0', 13, col, 700, "end"))
        bw = (rw - 40) * m["kv_tokens"] / kv_max
        out.append(f'<rect x="{rx0 + 20}" y="{y + 22}" width="{rw - 40}" height="16" rx="4" fill="{T["grid"]}"/>')
        out.append(f'<rect x="{rx0 + 20}" y="{y + 22}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>')
    out.append(text(36, h - 16, "Memory budget: --mem-fraction-static 0.74, ~40.7 GB model weights on 128 GB unified memory.", 13, T["muted"]))
    return frame(w, h, out)


def build_preview(svgs):
    css = (
        f"body{{margin:0;background:{T['bg']};color:{T['text']};font-family:{FONT}}}"
        f".w{{max-width:980px;margin:0 auto;padding:24px 20px 60px}}"
        f"svg{{width:100%;height:auto;display:block;margin:0 0 18px}}"
        f"h2{{font-size:20px;border-bottom:1px solid {T['panel_border']};padding-bottom:6px;margin:28px 0 14px}}"
    )
    return (
        f"<!doctype html><meta charset='utf-8'><title>Qwen4-35B DGX Spark Repo Preview</title><style>{css}</style>"
        f"<div class='w'>{svgs['banner']}<h2>Per-Workload Decode</h2>"
        f"{svgs['work']}<h2>Prefill and KV Cache Modes</h2>{svgs['kv']}</div>\n"
    )


def main():
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    svgs = {
        "banner": banner(),
        "work": chart_workloads(),
        "kv": chart_kv_prefill(),
    }
    (assets / "banner.svg").write_text(svgs["banner"])
    (assets / "chart-workloads.svg").write_text(svgs["work"])
    (assets / "chart-kv-prefill.svg").write_text(svgs["kv"])
    (assets / "preview.html").write_text(build_preview(svgs))
    print("Generated banner.svg, chart-workloads.svg, chart-kv-prefill.svg, preview.html")


if __name__ == "__main__":
    main()
