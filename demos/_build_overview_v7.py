"""Overview page v3: the v7 10-sample batch.

Columns: normal ref | anomaly (hero) | anomaly (side view) | mask.
Rows: the 4 KEPT samples + the 6 DISCARDED ones (evidence, greyed
captions with the gate that rejected them). Reads loop_summary.csv +
iteration_log.json so captions are derived, not hand-written.

Run after demo06 batch:
    python demos/_build_overview_v7.py
"""
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

BATCH = os.path.join(ROOT, "output", "m3_loop_v7_batch10")
OUT = os.path.join(BATCH, "overview_v7_batch10.png")

try:
    FONT_B = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 20)
    FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    FONT_S = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
except OSError:
    FONT_B = FONT = FONT_S = ImageFont.load_default()

COL_W, IMG_H = 262, 262
HDR_H, CAP_H, ROW_GAP = 96, 96, 18
MARGIN = 18

rows = []
with open(os.path.join(BATCH, "loop_summary.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append(r)
rows.sort(key=lambda r: (r["kept"] != "True", r["sample_id"]))


def caps_for(r):
    """(caption lines, is_kept) derived from CSV + iteration log."""
    sid = r["sample_id"]
    kept = r["kept"] == "True"
    lines = [sid.replace("_severe", "")]
    base = (BATCH if kept
            else os.path.join(BATCH, "_discarded"))
    lg = os.path.join(base, sid, "iteration_log.json")
    detail = ""
    if os.path.exists(lg):
        try:
            log = json.load(open(lg, encoding="utf-8"))
            last = next((l for l in reversed(log)
                         if l.get("outcome")), None)
            if last:
                g = (last["outcome"] or {}).get("gates") or {}
                rep = (last["outcome"] or {}).get("report") or {}
                fails = [k for k, v in g.items()
                         if not str(k).startswith("_") and not v]
                fell = rep.get("piece_fell_mm") or []
                fell_s = f"fell={max(fell):.0f}mm" if fell else "fell=0"
                detail = (f"{fell_s} tipped={rep.get('tipped')} "
                          f"reject={'+'.join(fails) if fails else '-'}")
        except Exception:  # noqa: BLE001
            pass
    ops = (r.get("llm_calls") or "").replace("'", "").replace("[", "") \
        .replace("]", "").replace(",", "->")
    lines.append(ops)
    lines.append(detail or ("KEPT 6 gates all pass" if kept
                            else r.get("reason", "")))
    return lines, kept


n = len(rows)
W = MARGIN * 2 + COL_W * 4 + 26 * 3
H = HDR_H + n * (IMG_H + CAP_H + ROW_GAP) + 12
page = Image.new("RGB", (W, H), "#f7f8fa")
d = ImageDraw.Draw(page)

d.text((W // 2, 22), "异常生成 v7 批量回归 —— 10 样本（severe / 迭代≤3）",
       font=FONT_B, fill="#1a1a2e", anchor="ma")
d.text((W // 2, 54),
       "上=保留样本（4/10）｜下=弃样（移入 _discarded/，注明拒收 gate）"
       "    各列：正常对照 / 异常(settled) / 侧视 / 异常区域 mask",
       font=FONT_S, fill="#555", anchor="ma")

missing = 0
for i, r in enumerate(rows):
    sid = r["sample_id"]
    kept = r["kept"] == "True"
    base = (BATCH if kept else os.path.join(BATCH, "_discarded"))
    sd = os.path.join(base, sid)
    y = HDR_H + i * (IMG_H + CAP_H + ROW_GAP)
    cells = [
        (os.path.join(sd, "renders_normal", "hero.png"), "正常对照"),
        (os.path.join(sd, "renders", "hero.png"), "异常（settled）"),
        (os.path.join(sd, "renders", "view_01.png"), "异常（侧视）"),
        (os.path.join(sd, "renders", "masks", "hero.png"), "异常 mask"),
    ]
    caps, _ = caps_for(r)
    for j, (path, label) in enumerate(cells):
        x = MARGIN + j * (COL_W + 26)
        if os.path.exists(path):
            im = Image.open(path).convert("RGB").resize((COL_W, IMG_H))
        else:
            im = Image.new("RGB", (COL_W, IMG_H), "#e8e8ec")
            missing += 1
        d.rectangle([x - 4, y - 4, x + COL_W + 4, y + IMG_H + 4],
                    fill="#ffffff",
                    outline=("#4a9a6a" if kept else "#b06060"
                             if j else "#d5d8e0"),
                    width=2 if kept else 1)
        page.paste(im, (x, y))
        d.text((x + COL_W // 2, y + IMG_H + 3), label, font=FONT_S,
               fill="#4a9a6a" if kept else "#888", anchor="ma")
    # row caption panel
    cy = y + IMG_H + 22
    d.rectangle([MARGIN - 4, cy - 2, W - MARGIN + 4, cy + CAP_H - 18],
                fill=("#eef7f0" if kept else "#f6eeee"),
                outline=("#9acdb0" if kept else "#d8b0b0"))
    for k, cap in enumerate(caps):
        d.text((MARGIN + 6, cy + 4 + k * 21), cap, font=FONT,
               fill=("#1d6a3d" if kept and k == 0 else
                     "#8a3d3d" if not kept and k == 0 else "#333"))

page.save(OUT)
print("saved:", OUT, page.size)
if missing:
    print(f"missing cells: {missing}")
