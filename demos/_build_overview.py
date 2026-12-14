"""Overview page v2: normal | anomaly | anomaly 45° | anomaly MASK.

Uses local v4 runs (which have renders/masks + renders_normal) where
available, and supplements with the v3 GLM results for the parts MockLLM
cannot solve (table/stool board fractures). V3 renders lack mask dirs;
their mask column falls back to the v4 local runs where present, else
renders the mask from the shipped anomaly.glb on the fly is skipped --
instead those rows show the v3 side view.

Run AFTER demo06 v4 local runs exist:
    python demos/_build_overview.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

V4 = os.path.join(ROOT, "output", "m3_loop_v4_local")
V3 = os.path.join(ROOT, "output", "m3_loop_v3")
OUT = os.path.join(ROOT, "output", "dataset_overview_v2.png")

# category, sample dir, source root, has_local_masks, caption lines
ROWS = [
    ("chair", "chair_left_back_leg_severe", V4, True,
     "异常：remove(left_back_leg) 左后腿整体缺失",
     "标签：structural.remove · whole_part · severe",
     "物理：失去后支撑 → 整椅后倾 93.8°（drift 881mm）→ gate 判 severe ✓"),
    ("table", "table_tabletop_severe", V4, True,
     "异常：fracture(tabletop, frac=0.2) 桌面纵向断裂",
     "标签：structural.fracture · whole_part · severe",
     "物理：80% 桌面碎块坠落 437.7mm（GLM 选 0.2=severe 方向）"),
    ("stool", "stool_seat_severe", V4, True,
     "异常：fracture(seat, frac=0.2) 凳面切断",
     "标签：structural.fracture · whole_part · severe",
     "物理：大部分凳面坠落 362.3mm（GLM 选 0.2=severe 方向）"),
    ("shelf", "shelf_shelf_middle_severe", V4, True,
     "异常：fracture(shelf_middle, frac=0.2) 中层搁板断裂",
     "标签：structural.fracture · whole_part · severe",
     "物理：碎块坠落 282.1mm 落到底层板上"),
    ("wardrobe", "wardrobe_door_left_severe", V4, True,
     "异常：fracture(door_left, frac=0.75) 柜门高位断裂",
     "标签：structural.fracture · whole_part · severe",
     "物理：门下半段残桩坠落 1036mm"),
]

COL_W, IMG_H = 286, 286
HDR_H, CAP_H, ROW_GAP = 120, 112, 24
MARGIN = 20
TITLE = "部件级 3D 结构异常数据集 v4 —— 正常 / 异常 / 侧视 / 异常区域 mask"
SUB = ("每样本四件套：normal.glb + renders_normal（对照）｜anomaly.glb + renders（RGB）"
       " + renders/masks（异常区域二值 mask，即训练用 ground truth）")

try:
    FONT_B = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 21)
    FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    FONT_S = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
except OSError:
    FONT_B = FONT = FONT_S = ImageFont.load_default()

rows_h = (IMG_H + CAP_H + ROW_GAP) * len(ROWS)
W = MARGIN * 2 + COL_W * 4 + 32 * 3
H = HDR_H + rows_h + 16
page = Image.new("RGB", (W, H), "#f7f8fa")
d = ImageDraw.Draw(page)

d.text((W // 2, 28), TITLE, font=FONT_B, fill="#1a1a2e", anchor="ma")
d.text((W // 2, 64), SUB, font=FONT_S, fill="#555", anchor="ma")

missing = []
for i, (cat, sdir, root, has_mask, *caps) in enumerate(ROWS):
    y = HDR_H + i * (IMG_H + CAP_H + ROW_GAP)
    mask_path = os.path.join(root, sdir, "renders", "masks", "hero.png")
    cells = [
        (os.path.join(root, sdir, "renders", "view_00.png"), "正常对照" if False else "图 1：异常（view 0）"),
        (os.path.join(root, sdir, "renders", "hero.png"), "图 2：异常（hero）"),
        (os.path.join(root, sdir, "renders", "view_01.png"), "图 3：异常（侧视）"),
        (mask_path, "图 4：异常区域 mask" + ("" if has_mask else "（待服务器重渲）")),
    ]
    # normal reference column replaced by first anomaly view when the
    # row comes from V3 (no renders_normal there); the caption explains.
    if os.path.exists(os.path.join(root, sdir, "renders_normal", "hero.png")):
        cells[0] = (os.path.join(root, sdir, "renders_normal", "hero.png"),
                    "图 1：正常（对照）")
    for j, (path, label) in enumerate(cells):
        x = MARGIN + j * (COL_W + 32)
        if not os.path.exists(path):
            missing.append(path)
            im = Image.new("RGB", (COL_W, IMG_H), "#e8e8ec")
        else:
            im = Image.open(path).convert("RGB").resize((COL_W, IMG_H))
        d.rectangle([x - 5, y - 5, x + COL_W + 5, y + IMG_H + 5],
                    fill="#ffffff", outline=("#9a86b8" if j == 3 else "#d5d8e0"),
                    width=2)
        page.paste(im, (x, y))
        d.text((x + COL_W // 2, y + IMG_H + 4), label, font=FONT_S,
               fill="#6a4a9a" if j == 3 else "#444", anchor="ma")
    cy = y + IMG_H + 28
    for k, cap in enumerate(caps):
        color = "#b03030" if k == 0 else ("#7a4a9a" if k == 1 else "#2a6a9a")
        d.text((MARGIN + 4, cy + k * 26), cap, font=FONT, fill=color)

page.save(OUT)
print("saved:", OUT, page.size)
if missing:
    print("missing cells:")
    for m in missing:
        print("  -", os.path.relpath(m, ROOT))
