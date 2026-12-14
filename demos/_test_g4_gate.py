"""Offline regression for the G4_no_floating gate (task: "anything
physically implausible gets deleted").

Runs on already-generated settled GLBs under output/ -- no MuJoCo, no
LLM, no Blender. Cases:
  * wardrobe door fracture 0.75: the welded upper door slab hangs in
    mid-air (only an edge patch against the side panel) -> MUST FAIL
  * shelf middle fracture 0.2: stump slot-welded into the back board,
    freed shard rests on the shelf below -> MUST PASS
  * chair back-leg fracture: object tipped over (gate exempts welded
    segments when the whole object lies down) -> MUST PASS
  * 8 normal settled samples -> MUST PASS (no false positives)

Usage:  python demos/_test_g4_gate.py
"""
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anomalib3d import physics as phys          # noqa: E402
from anomalib3d.loop import evaluate_gates      # noqa: E402


@dataclass
class _Spec:
    part: str = ""
    severity: str = "severe"
    mode: str = "structural"


def _rows(path, free_parts):
    parts = phys.load_glb_parts(path)
    sup = phys._settled_support_map(path)
    rows = []
    for p in parts:
        b = p["mesh"].bounds
        t = sup.get(p["name"], [])
        rows.append({
            "name": p["name"],
            "piece": p["name"] in free_parts,
            "final_bottom_z_mm": b[0][2] * 1000.0,
            "settled_touches": [n for n, s in t],
            "settled_touch_z": {n: bool(s) for n, s in t},
        })
    return rows


def _check(label, path, damaged, frees, expect, tipped=False):
    rows = _rows(path, frees)
    report = {"tipped": tipped, "converged": True, "com_drift_xy_mm": 50.0,
              "parts": rows, "piece_fell_mm": [100.0],
              "max_part_displacement_mm": 100.0}
    g = evaluate_gates(report, _Spec(part=damaged or ""))
    g4 = g["G4_no_floating"]
    verdict = "OK" if g4 == expect else "FAIL"
    print(f"[{verdict}] {label}: G4={g4} floaters={g['_floaters']}")
    return g4 == expect


def main():
    root = os.path.join(os.path.dirname(__file__), "..", "output")
    cases = [
        ("wardrobe door_left 0.75 (MUST FAIL G4)",
         "_fr_door/iter_settled.glb", "door_left", {"door_left_stump"},
         False, False),
        ("shelf shelf_middle 0.2 (must pass)",
         "m3_loop_v5_local/shelf_shelf_middle_severe/iter_0_settled.glb",
         "shelf_middle", {"shelf_middle_piece"}, True, False),
        ("chair back-leg fracture, tipped (must pass)",
         "m3_loop_v5_local/chair_left_back_leg_severe/iter_0_settled.glb",
         "left_back_leg", set(), True, True),
    ]
    for f in sorted(os.listdir(os.path.join(root, "_g4_test"))):
        if f.endswith("_settled.glb"):
            cases.append((f"normal {f} (must pass)",
                         f"_g4_test/{f}", None, set(), True, False))

    missing = [c[1] for c in cases
               if not os.path.exists(os.path.join(root, c[1]))]
    if missing:
        print(f"SKIP {len(missing)} missing artifacts: {missing}")
    results = [_check(l, os.path.join(root, p), d, f_, e, t)
              for l, p, d, f_, e, t in cases
              if os.path.exists(os.path.join(root, p))]
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
