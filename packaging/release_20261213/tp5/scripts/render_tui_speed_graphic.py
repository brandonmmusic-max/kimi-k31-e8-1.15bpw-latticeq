#!/usr/bin/env python3
"""Render a Rich-TUI-style pitch-black terminal speed dashboard PNG for Kimi-K3.1-Pro E8 1.15bpw (gb202-tp5-202612131435)."""

import json
import os
import shutil
from PIL import Image, ImageDraw, ImageFont

S = 2  # 2x supersampling: 4800x2700 -> LANCZOS downsample to 2400x1350
W, H = 2400 * S, 1350 * S

OUT_PATH = "/home/brandonmusic/KLC_SANDBOXES/kimi31-flare-release-20261213/cards/assets/flare_kimi31_speed_tui.png"
ARTIFACT_PATH = "/home/brandonmusic/KLC_SANDBOXES/antigravity-20261120/home/.gemini/antigravity-cli/brain/fde8af65-3de5-4918-8574-0e2f86077e0a/flare_kimi31_speed_tui.png"

FONT_DIR = "/usr/share/fonts/opentype/fira"
F_MONO_REG = f"{FONT_DIR}/FiraMono-Regular.otf"
F_MONO_MED = f"{FONT_DIR}/FiraMono-Medium.otf"
F_MONO_BOLD = f"{FONT_DIR}/FiraMono-Bold.otf"


def fnt(path, size):
    return ImageFont.truetype(path, int(size * S))


def px(v):
    return int(round(v * S))


BLACK = (4, 6, 8)
PANEL_BG = (8, 12, 14)
ROW_ALT = (12, 18, 16)

GREEN_BRIGHT = (57, 255, 132)
GREEN = (34, 211, 102)
GREEN_DIM = (22, 110, 62)
GREEN_TRACK = (16, 42, 26)
WHITE = (244, 248, 250)
GRAY_200 = (210, 220, 226)
GRAY_400 = (140, 156, 166)
GRAY_600 = (78, 92, 102)
CYAN = (34, 211, 238)
MAGENTA = (217, 70, 239)
AMBER = (250, 204, 21)


def tw(draw, text, font_obj):
    bb = draw.textbbox((0, 0), text, font=font_obj)
    return (bb[2] - bb[0]) / S


def draw_text(draw, x, y, text, font_obj, fill, anchor="la"):
    draw.text((px(x), px(y)), text, font=font_obj, fill=fill, anchor=anchor)


def draw_tui_box(draw, x0, y0, x1, y1, title, border_col, title_col, radius=10, fill=PANEL_BG):
    draw.rounded_rectangle(
        [px(x0), px(y0), px(x1), px(y1)],
        radius=px(radius),
        fill=fill,
        outline=border_col,
        width=px(1.8),
    )
    if title:
        ft = fnt(F_MONO_BOLD, 16.5)
        lbl = f" {title} "
        lw = tw(draw, lbl, ft)
        cx = (x0 + x1) / 2.0
        draw.rectangle([px(cx - lw / 2 - 4), px(y0 - 12), px(cx + lw / 2 + 4), px(y0 + 12)], fill=BLACK)
        draw_text(draw, cx, y0, lbl, ft, title_col, anchor="mm")


def draw_tui_bar(draw, x0, y0, x1, y1, frac, fill_col, track_col=GREEN_TRACK, segments=22):
    total_w = x1 - x0
    gap = 3.0
    seg_w = (total_w - gap * (segments - 1)) / segments
    filled = max(1, min(segments, int(round(frac * segments))))
    for i in range(segments):
        sx0 = x0 + i * (seg_w + gap)
        sx1 = sx0 + seg_w
        col = fill_col if i < filled else track_col
        draw.rounded_rectangle([px(sx0), px(y0), px(sx1), px(y1)], radius=px(2), fill=col)


def main():
    auto_dir = "/media/brandonmusic/data/kimi31-e8-lil-main-20261213/bench/autotune-202612131435"
    d_dec = json.load(open(f"{auto_dir}/step1_decode_c1_c8.json"))
    d_pre = json.load(open(f"{auto_dir}/step1_prefill_8k_128k.json"))
    d_tet = json.load(open(f"{auto_dir}/step2_tetris_no_think.json"))
    s512 = json.load(open("/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/summary_512k.json"))
    s1m = json.load(open("/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/summary_1m.json"))

    dec_by_c = {int(r["concurrency"]): float(r["aggregate_tps"]) for r in d_dec["results"]}
    p8 = d_pre["prefill"]["8192"]
    p64 = d_pre["prefill"]["65536"]
    p128 = d_pre["prefill"]["131072"]

    pre_512_mean = sum(r["prefill_tok_s"] for r in s512["results"]) / len(s512["results"])
    ttft_512_mean = sum(r["ttft_s"] for r in s512["results"]) / len(s512["results"])
    dec_512_mean = sum(r["decode_tok_s"] for r in s512["results"]) / len(s512["results"])
    dec_512_peak = max(r["decode_tok_s"] for r in s512["results"])

    pre_1m_mean = sum(r["prefill_tok_s"] for r in s1m["results"]) / len(s1m["results"])
    ttft_1m_mean = sum(r["ttft_s"] for r in s1m["results"]) / len(s1m["results"])
    dec_1m_mean = sum(r["decode_tok_s"] for r in s1m["results"]) / len(s1m["results"])
    dec_1m_peak = max(r["decode_tok_s"] for r in s1m["results"])

    img = Image.new("RGB", (W, H), BLACK)
    draw = ImageDraw.Draw(img)
    M = 34

    # 1. TOP RICH TUI HEADER BAR
    draw.rounded_rectangle([px(M), px(22), px(2400 - M), px(74)], radius=px(8), fill=(10, 18, 14), outline=GREEN, width=px(2.0))
    fx = M + 18
    f_hdr_b = fnt(F_MONO_BOLD, 17.0)
    f_hdr = fnt(F_MONO_REG, 16.0)
    segs = [
        ("FLARE Benchmark", GREEN_BRIGHT, f_hdr_b),
        ("  |  ", GRAY_600, f_hdr),
        ("Kimi-K3.1-Pro-E8-1.15bpw", WHITE, f_hdr_b),
        (" (gb202-tp5-202612131435)", GRAY_400, f_hdr),
        ("  |  ", GRAY_600, f_hdr),
        ("5x RTX PRO 6000 SM120", CYAN, f_hdr_b),
        ("  |  ", GRAY_600, f_hdr),
        ("KV: 1,128,320 GPU + 112 GiB ZKV1 RAM", AMBER, f_hdr_b),
    ]
    for txt, col, fo in segs:
        draw_text(draw, fx, 48, txt, fo, col, anchor="lm")
        fx += tw(draw, txt, fo)

    # 2. UPPER STATUS ROW
    top_y0, top_y1 = 96, 304
    mid_x = 1200

    draw_tui_box(draw, M, top_y0, mid_x - 14, top_y1, "Package & Serving Topology", CYAN, CYAN)
    cfg_rows = [
        ("model_repo", "brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw  (revision: gb202)", WHITE),
        ("architecture", "2.8T total · 2.72T routed · 82,432 experts · 0 pruned", GREEN_BRIGHT),
        ("precision", "1.148 bpw E8 -> FP4 routed · mixed_nvfp4_mxfp8 dense", GRAY_200),
        ("vram_budget", "430.1 GiB fixed GPU · 0.0 GiB weight offload · TP=5/DCP=5", CYAN),
        ("sampling", "temperature = 1.0 · top_p = 0.95 · DFlash2 W=8 · autotuned", GRAY_200),
    ]
    f_k = fnt(F_MONO_BOLD, 15.5)
    f_v = fnt(F_MONO_REG, 15.5)
    for i, (k, v, vc) in enumerate(cfg_rows):
        ry = top_y0 + 34 + i * 34
        draw_text(draw, M + 22, ry, k, f_k, GREEN, anchor="lm")
        draw_text(draw, M + 188, ry, v, f_v, vc, anchor="lm")

    draw_tui_box(draw, mid_x + 14, top_y0, 2400 - M, top_y1, "Headline Peaks & Verified Soak", MAGENTA, MAGENTA)
    stat_rows = [
        ("peak_cold_prefill", f"{p64['client_tok_per_sec']:,.0f} tok/s @ 64k   ({p128['client_tok_per_sec']:,.0f} @ 128k · {pre_1m_mean:,.0f} @ 1.032M)", GREEN_BRIGHT),
        ("peak_decode_agg", f"{dec_by_c[8]:.1f} tok/s @ C=8  ({d_tet['best_gen_tok_s']:.1f} C=1 code · 20.4/32.9/48.4 ms/step)", GREEN_BRIGHT),
        ("needle_through_1m", "20 / 20 PASS  (10/10 @ 256k · 5/5 @ 512k · 5/5 @ 1.032M)", AMBER),
        ("zkv1_ram_restore", "691.9 ms TTFT @ 123k evicted  (2.52 GiB @ 13.12 GB/s CPU)", CYAN),
        ("power_&_clocks", "300/450/300/300/450 W · +6000 mem · +250/+150 GPC · 0 errs", WHITE),
    ]
    for i, (k, v, vc) in enumerate(stat_rows):
        ry = top_y0 + 34 + i * 34
        draw_text(draw, mid_x + 36, ry, k, f_k, MAGENTA, anchor="lm")
        draw_text(draw, mid_x + 236, ry, v, f_v, vc, anchor="lm")

    # 3. MAIN BODY
    main_y0, main_y1 = 330, 1256
    split_x = 1172

    # LEFT PANEL: COLD PREFILL SPEED
    draw_tui_box(draw, M, main_y0, split_x - 14, main_y1, "Cold Prefill Speed (C=1, Pure-VRAM TP=5)", WHITE, WHITE)
    tx0, tx1 = M + 22, split_x - 36
    ty0 = main_y0 + 34
    draw.rounded_rectangle([px(tx0), px(ty0), px(tx1), px(ty0 + 46)], radius=px(4), fill=(18, 12, 24), outline=MAGENTA, width=px(1.5))

    f_th = fnt(F_MONO_BOLD, 16)
    f_td = fnt(F_MONO_REG, 16)

    c_ctx = tx0 + 18
    c_tok = tx0 + 250
    c_ttft = tx0 + 390
    c_tps = tx0 + 560
    c_bar0 = tx0 + 594
    c_bar1 = tx1 - 18

    draw_text(draw, c_ctx, ty0 + 23, "Context", f_th, WHITE, anchor="lm")
    draw_text(draw, c_tok, ty0 + 23, "Cold Tokens", f_th, WHITE, anchor="rm")
    draw_text(draw, c_ttft, ty0 + 23, "TTFT", f_th, WHITE, anchor="rm")
    draw_text(draw, c_tps, ty0 + 23, "tok/s", f_th, GREEN_BRIGHT, anchor="rm")
    draw_text(draw, c_bar0, ty0 + 23, f"Throughput (vs {p64['client_tok_per_sec']:,.0f} peak)", f_th, GRAY_200, anchor="lm")

    prefill_rows = [
        ("8k", f"{int(p8['prompt_tokens']):,}", f"{p8['client_ttft_seconds']:.2f}s", p8["client_tok_per_sec"], "llm-bench N=3", GREEN),
        ("64k", f"{int(p64['prompt_tokens']):,}", f"{p64['client_ttft_seconds']:.2f}s", p64["client_tok_per_sec"], "PEAK", GREEN_BRIGHT),
        ("128k", f"{int(p128['prompt_tokens']):,}", f"{p128['client_ttft_seconds']:.2f}s", p128["client_tok_per_sec"], "llm-bench", GREEN_BRIGHT),
        ("133k", "133,139", "47.43s", 2807.0, "doc scout (Dec 9)", GREEN),
        ("512k", "524,214", f"{ttft_512_mean:.1f}s", pre_512_mean, "5/5 PASS (Dec 9)", GREEN),
        ("1.032M", "1,032,134", f"{ttft_1m_mean:.1f}s", pre_1m_mean, "5/5 PASS (Dec 9)", CYAN),
    ]

    row_h = 84
    table_bot = ty0 + 52 + len(prefill_rows) * row_h
    draw.rounded_rectangle([px(tx0), px(ty0 + 46), px(tx1), px(table_bot + 6)], radius=px(4), fill=(6, 9, 11), outline=MAGENTA, width=px(1.5))

    max_pre = float(p64["client_tok_per_sec"])
    for idx, (ctx, toks, ttft_s, tps, tag, col) in enumerate(prefill_rows):
        ry0 = ty0 + 52 + idx * row_h
        ry_mid = ry0 + row_h / 2.0
        if idx % 2 == 1:
            draw.rectangle([px(tx0 + 2), px(ry0), px(tx1 - 2), px(ry0 + row_h)], fill=ROW_ALT)
        draw_text(draw, c_ctx, ry_mid - 10, ctx, fnt(F_MONO_BOLD, 19), CYAN if ctx != "64k" else AMBER, anchor="lm")
        draw_text(draw, c_ctx, ry_mid + 16, tag, fnt(F_MONO_REG, 12.5), GRAY_400, anchor="lm")
        draw_text(draw, c_tok, ry_mid, toks, f_td, WHITE, anchor="rm")
        draw_text(draw, c_ttft, ry_mid, ttft_s, f_td, GRAY_200, anchor="rm")
        draw_text(draw, c_tps, ry_mid, f"{tps:,.0f}", fnt(F_MONO_BOLD, 21), col, anchor="rm")
        draw_tui_bar(draw, c_bar0, ry_mid - 12, c_bar1, ry_mid + 12, tps / max_pre, col, segments=22)

    note_y0 = table_bot + 26
    note_y1 = main_y1 - 24
    draw_tui_box(draw, tx0, note_y0, tx1, note_y1, "Prefill Engine & Tier-2 Host KV Notes", GREEN_DIM, GREEN, radius=6, fill=(7, 13, 10))
    notes_left = [
        ("Row-sharded prefill", "3,840-tok chunk over i8_ring CE DMA; full b12x autotune (9,498 trials)"),
        ("99.80% DSA pruning", "1.032M needle holds 2,098 tok/s cold prefill & 100% verbatim recall across 5 depths"),
        ("123k ZKV1 restore", "691.9 ms end-to-end TTFT (~130 ms net restore vs 561.7 ms VRAM hit; 13.12 GB/s CPU)"),
        ("PCIe avg rx/tx", "64.4 / 63.1 GB/s observed @ 128k (NVreg_EnablePCIERelaxedOrderingMode=1, RO=1)"),
    ]
    for i, (nk, nv) in enumerate(notes_left):
        ry = note_y0 + 38 + i * 50
        draw_text(draw, tx0 + 18, ry, f"> {nk}:", fnt(F_MONO_BOLD, 14.5), GREEN_BRIGHT, anchor="lm")
        draw_text(draw, tx0 + 238, ry, nv, fnt(F_MONO_REG, 14), GRAY_200, anchor="lm")

    # RIGHT PANEL: DECODE THROUGHPUT
    draw_tui_box(draw, split_x + 14, main_y0, 2400 - M, main_y1, "Decode Throughput (DFlash2 W=8, Pure-VRAM TP=5)", WHITE, WHITE)
    dx0, dx1 = split_x + 36, 2400 - M - 22

    dy0 = main_y0 + 34
    draw.rounded_rectangle([px(dx0), px(dy0), px(dx1), px(dy0 + 44)], radius=px(4), fill=(10, 22, 14), outline=GREEN, width=px(1.5))
    draw_text(draw, dx0 + 18, dy0 + 22, "Sustained Decode Matrix (ctx=0, llm-inference-bench v0.9.2)", f_th, GREEN_BRIGHT, anchor="lm")
    draw_text(draw, dx1 - 18, dy0 + 22, "Agg tok/s  (Per-Req)", f_th, WHITE, anchor="rm")

    dec_rows = [
        ("C = 1", dec_by_c[1], dec_by_c[1] / 1.0, GREEN),
        ("C = 2", dec_by_c[2], dec_by_c[2] / 2.0, GREEN),
        ("C = 4", dec_by_c[4], dec_by_c[4] / 4.0, GREEN),
        ("C = 8", dec_by_c[8], dec_by_c[8] / 8.0, GREEN_BRIGHT),
    ]
    d_row_h = 68
    d_bot = dy0 + 48 + len(dec_rows) * d_row_h
    draw.rounded_rectangle([px(dx0), px(dy0 + 44), px(dx1), px(d_bot + 6)], radius=px(4), fill=(6, 10, 8), outline=GREEN, width=px(1.5))

    max_dec = 335.0
    for idx, (clbl, agg, per_req, col) in enumerate(dec_rows):
        ry0 = dy0 + 48 + idx * d_row_h
        ry_mid = ry0 + d_row_h / 2.0
        if idx % 2 == 1:
            draw.rectangle([px(dx0 + 2), px(ry0), px(dx1 - 2), px(ry0 + d_row_h)], fill=ROW_ALT)
        draw_text(draw, dx0 + 20, ry_mid, clbl, fnt(F_MONO_BOLD, 19), AMBER if clbl == "C = 8" else CYAN, anchor="lm")
        draw_tui_bar(draw, dx0 + 145, ry_mid - 12, dx0 + 790, ry_mid + 12, agg / max_dec, col, segments=26)
        draw_text(draw, dx1 - 165, ry_mid, f"{agg:5.1f} tok/s", fnt(F_MONO_BOLD, 21), col, anchor="rm")
        draw_text(draw, dx1 - 18, ry_mid, f"({per_req:5.1f}/req)", fnt(F_MONO_REG, 15), GRAY_400, anchor="rm")

    wy0 = d_bot + 26
    draw.rounded_rectangle([px(dx0), px(wy0), px(dx1), px(wy0 + 44)], radius=px(4), fill=(10, 20, 24), outline=CYAN, width=px(1.5))
    draw_text(draw, dx0 + 18, wy0 + 22, "Real-Workload & Long-Context Decode (Default Sampling)", f_th, CYAN, anchor="lm")
    draw_text(draw, dx1 - 18, wy0 + 22, "Aggregate / Per-Req tok/s", f_th, WHITE, anchor="rm")

    work_rows = [
        ("HTML Tetris Codegen (C=1)", f"{d_tet['median_gen_tok_s']:.1f} med / {d_tet['best_gen_tok_s']:.1f} best", d_tet["best_gen_tok_s"], "thinking=none · 5/5 valid HTML · 0 CJK (Dec 13)", AMBER),
        ("MMLU-Pro Steady-State (C=8)", "287.3 agg  (41.8/req)", 287.3, "85.5% (171/200) · 79.5% DFlash2 (same weights)", GREEN_BRIGHT),
        ("512k Needle Decode (C=1, 5x)", f"{dec_512_mean:.1f} mean / {dec_512_peak:.1f} peak", dec_512_mean, "5/5 exact recall @ 524,281 tok (same weights)", GREEN),
        ("1.032M Needle Decode (C=1, 5x)", f"{dec_1m_mean:.1f} mean / {dec_1m_peak:.1f} peak", dec_1m_mean, "5/5 exact recall @ 1,032,201 tok (same weights)", CYAN),
        ("LAVD 20.5k Context (C=5, 5x)", "319.2 agg  (73.9/req)", 319.2, "20/20 EXACT cum. · 88.3% DFlash2 (same weights)", GREEN_BRIGHT),
        ("Estonia 133k Needle (C=5, 5x)", "265.0 agg  (66.8/req)", 265.0, "20/20 PASS cum. · 87.2% DFlash2 (same weights)", GREEN),
        ("Hotel-Lights Logic (C=5, 5x)", "270.7 agg  (59.7/req)", 270.7, "20/20 EXACT cum. · 79.7% DFlash2 (same weights)", GREEN),
    ]
    w_row_h = 68
    w_bot = wy0 + 48 + len(work_rows) * w_row_h
    draw.rounded_rectangle([px(dx0), px(wy0 + 44), px(dx1), px(w_bot + 6)], radius=px(4), fill=(6, 10, 12), outline=CYAN, width=px(1.5))

    for idx, (wname, wval, wnum, wnote, col) in enumerate(work_rows):
        ry0 = wy0 + 48 + idx * w_row_h
        ry_mid = ry0 + w_row_h / 2.0
        if idx % 2 == 1:
            draw.rectangle([px(dx0 + 2), px(ry0), px(dx1 - 2), px(ry0 + w_row_h)], fill=ROW_ALT)
        draw_text(draw, dx0 + 20, ry_mid - 10, wname, fnt(F_MONO_BOLD, 16), WHITE, anchor="lm")
        draw_text(draw, dx0 + 20, ry_mid + 15, wnote, fnt(F_MONO_REG, 12.8), GRAY_400, anchor="lm")
        draw_tui_bar(draw, dx0 + 440, ry_mid - 10, dx0 + 755, ry_mid + 10, wnum / max_dec, col, segments=18)
        draw_text(draw, dx1 - 18, ry_mid, wval, fnt(F_MONO_BOLD, 17.5), col, anchor="rm")

    # 4. BOTTOM FOOTER BAR
    fy0, fy1 = 1278, 1326
    draw.rounded_rectangle([px(M), px(fy0), px(2400 - M), px(fy1)], radius=px(8), fill=(10, 18, 14), outline=GREEN, width=px(1.8))
    draw_text(draw, M + 18, (fy0 + fy1) / 2, "[", fnt(F_MONO_BOLD, 18), WHITE, anchor="lm")
    draw_tui_bar(draw, M + 36, fy0 + 13, M + 290, fy1 - 13, 1.0, GREEN_BRIGHT, segments=18)
    draw_text(draw, M + 298, (fy0 + fy1) / 2, "]", fnt(F_MONO_BOLD, 18), WHITE, anchor="lm")

    foot_txt = "VERIFIED  |  GSM8K 97.0% · MMLU-Pro 85.5% · BFCL 82.3% NL / 62.0% MT · KLD (eq-11): 8K 0.3941 (0.0495 asst) / 2K 0.2885 (0.0739 asst)"
    draw_text(draw, M + 324, (fy0 + fy1) / 2, foot_txt, fnt(F_MONO_BOLD, 13.6), WHITE, anchor="lm")
    draw_text(draw, 2400 - M - 18, (fy0 + fy1) / 2, "Hyperflare Autotuned · TP=5 Pure-VRAM", fnt(F_MONO_BOLD, 13.6), GREEN_BRIGHT, anchor="rm")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    final_img = img.resize((2400, 1350), Image.Resampling.LANCZOS)
    final_img.save(OUT_PATH, "PNG", optimize=True)
    shutil.copy2(OUT_PATH, ARTIFACT_PATH)
    print(f"Saved {OUT_PATH} ({final_img.size}, {os.path.getsize(OUT_PATH):,} bytes)")
    print(f"Copied to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
