"""Offline unit test for samples/_cuts.py (no sand3d/mujoco needed).

Run locally BEFORE pushing (user rule: local validation minimal but
real; geometry/physics regression stays on the server).

Checks:
  T1 volume conservation <1% for every (shape x anchor x depth) combo
  T2 fragment naming <part>__fNN, never _stump/_piece
  T3 reproducibility: same seed -> identical blocks
  T4 damage_area_ratio in [0, 1] and monotonic-ish with extent
  T5 rect/corner notch = exactly 2 kept blocks; edge = 1-2
  T6 ring/disc partial keeps a slab (no through-hole)
  T7 grid shapes never emit empty block lists
  T8 custom-block validation accepts sane / rejects junk
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from samples import _cuts

FAIL = 0


def check(cond, label):
    global FAIL
    if cond:
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}")


print("== T1/T2/T7: all shape x anchor x depth combos, conservation ==")
table_top = ("tabletop", 900, 600, 35, 0, 0, 720, "horizontal")
door = ("door_left", 475, 20, 1750, -126.25, 265, 25, "vertical")
combos = []
for shape in ("rect", "disc", "ring", "strip", "irregular"):
    for anchor in ("corner", "edge", "center", "random"):
        for depth in ("through", "partial"):
            combos.append({"shape": shape, "anchor": anchor,
                           "extent": 0.08, "aspect": 1.0,
                           "depth": depth, "seed": 42})
bad = 0
for p in combos:
    for (nm, w, d, h, x, y, z0, o) in (table_top, door):
        blocks, meta = _cuts.plan_cut(nm, w, d, h, x, y, z0, o, p)
        ok = (meta["conservation_error"] < 0.01
              and len(blocks) > 0
              and all(b["name"].startswith(nm + "__f") for b in blocks)
              and not any(b["name"].endswith(("_stump", "_piece"))
                          for b in blocks)
              and 0.0 <= meta["damage_area_ratio"] <= 1.0)
        if not ok:
            bad += 1
            print(f"    bad: {nm} {p} -> err={meta['conservation_error']} "
                  f"n={len(blocks)} ratio={meta['damage_area_ratio']}")
check(bad == 0, f"{len(combos) * 2} combos: conservation + naming + ratio")

print("== T3: reproducibility (same seed -> identical blocks) ==")
a = _cuts.plan_cut(*table_top, {"shape": "irregular", "anchor": "center",
                                "extent": 0.3, "aspect": 2.0, "seed": 7})
b = _cuts.plan_cut(*table_top, {"shape": "irregular", "anchor": "center",
                                "extent": 0.3, "aspect": 2.0, "seed": 7})
check(a[0] == b[0] and a[1] == b[1], "irregular seed=7 reproducible")
a = _cuts.plan_cut(*door, {"shape": "disc", "anchor": "random",
                           "extent": 0.06, "seed": 99})
b = _cuts.plan_cut(*door, {"shape": "disc", "anchor": "random",
                           "extent": 0.06, "seed": 99})
check(a[0] == b[0], "disc random seed=99 reproducible")

print("== T4: damage_area_ratio grows with extent (rect corner) ==")
ratios = []
for e in (0.02, 0.08, 0.15, 0.3, 0.6):
    _, meta = _cuts.plan_cut(*table_top,
                             {"shape": "rect", "anchor": "corner",
                              "extent": e, "seed": 1})
    ratios.append(meta["damage_area_ratio"])
check(ratios == sorted(ratios) and ratios[-1] > 0.5,
      f"monotonic: {[round(r, 3) for r in ratios]}")

print("== T5: rect corner = 2 kept blocks; edge = 1-2 kept ==")
blocks, meta = _cuts.plan_cut(*table_top,
                              {"shape": "rect", "anchor": "corner",
                               "extent": 0.08, "seed": 0})
check(len(blocks) == 2, f"rect corner -> 2 blocks, got {len(blocks)}")
blocks, meta = _cuts.plan_cut(*table_top,
                              {"shape": "rect", "anchor": "edge",
                               "extent": 0.08, "seed": 0})
check(len(blocks) in (1, 2), f"rect edge -> 1-2 blocks, got {len(blocks)}")

print("== T6: partial depth keeps a slab (material loss ~ half) ==")
_, m_through = _cuts.plan_cut(*table_top, {"shape": "rect", "anchor": "corner",
                                           "extent": 0.08, "depth": "through"})
_, m_partial = _cuts.plan_cut(*table_top, {"shape": "rect", "anchor": "corner",
                                           "extent": 0.08, "depth": "partial"})
check(abs(m_partial["damage_area_ratio"] * 2
          - m_through["damage_area_ratio"]) < 1e-6,
      f"partial ratio == through/2 ({m_partial['damage_area_ratio']:.4f} "
      f"vs {m_through['damage_area_ratio']:.4f})")

print("== T8: custom-block validation ==")
blocks, meta = _cuts.validate_blocks(
    "tabletop", [{"w": 800, "d": 500, "h": 35, "x": 0, "y": 0, "z": 720}],
    900, 600, 35, 0, 0, 720, "horizontal")
check(len(blocks) == 1 and blocks[0]["name"] == "tabletop__f00",
      "custom sane blocks accepted, renamed __fNN")
for bad_blocks, why in (
        ([], "empty"),
        ([{"w": 10, "d": 10, "h": 10, "x": 0, "y": 0}], "missing z"),
        ([{"w": 10, "d": 10, "h": -1, "x": 0, "y": 0, "z": 0}], "neg size"),
        ([{"w": 900, "d": 600, "h": 5000, "x": 0, "y": 0, "z": 0}], "giant"),
        ([{"w": 10, "d": 10, "h": 10, "x": 5000, "y": 0, "z": 0}], "remote"),
        ([{"w": 10, "d": 10, "h": 10, "x": 0, "y": 0, "z": 0}] * 50, "too many")):
    try:
        _cuts.validate_blocks("p", bad_blocks, 900, 600, 35, 0, 0, 0,
                              "horizontal")
        check(False, f"custom junk rejected ({why})")
    except ValueError:
        check(True, f"custom junk rejected ({why})")

print("== T9: severity bands sanity ==")
check(_cuts.bands_of_ratio(0.06) == ["mild", "moderate"]
      and _cuts.bands_of_ratio(0.20) == ["moderate", "severe"]
      and _cuts.bands_of_ratio(0.12) == ["moderate"],
      "band lookup correct")

print("== T10: vertical panel emit puts blocks inside part bbox ==")
blocks, meta = _cuts.plan_cut(*door, {"shape": "rect", "anchor": "corner",
                                      "extent": 0.1, "seed": 0})
inside = all(-363.75 <= b["x"] - b["w"] / 2 and b["x"] + b["w"] / 2 <= 111.25
             and 25 <= b["z"] and b["z"] + b["h"] <= 1775
             and 255 <= b["y"] - b["d"] / 2 and b["y"] + b["d"] / 2 <= 275
             for b in blocks)
check(inside, f"all {len(blocks)} blocks inside door bbox")

print()
if FAIL:
    print(f"FAILED: {FAIL} checks")
    sys.exit(1)
print("ALL CHECKS PASSED")
