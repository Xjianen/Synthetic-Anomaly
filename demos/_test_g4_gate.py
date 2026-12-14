"""Offline regression for the G4_no_floating gate + G5_still_standing.

Acceptance criteria (user, 2026-12-14 evening):
  * a wardrobe door whose upper slab still touches the cabinet side
    panel is LEGAL (doors hang on side attachments) -> G4 passes
  * anything with NO contact at all, hovering in mid-air -> G4 fails
  * the OBJECT itself toppling over is the WRONG anomaly (a fallen
    chair is not "a chair missing a leg") -> G5 fails, sample rejected
  * a freed shard resting on a lower shelf / on legs is legal
  * normal samples: everything passes

Runs on already-generated settled GLBs under output/ -- no MuJoCo, no
LLM, no Blender.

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


def _rows(path):
    parts = phys.load_glb_parts(path)
    sup = phys._settled_support_map(path)
    rows = []
    for p in parts:
        b = p["mesh"].bounds
        t = sup.get(p["name"], [])
        rows.append({
            "name": p["name"],
            "final_bottom_z_mm": b[0][2] * 1000.0,
            "settled_touches": [n for n, s in t],
            "settled_touch_z": {n: bool(s) for n, s in t},
        })
    return rows


def _report(rows, tipped=False):
    return {"tipped": tipped, "converged": True, "com_drift_xy_mm": 5.0,
            "parts": rows, "piece_fell_mm": [100.0],
            "max_part_displacement_mm": 100.0,
            "orphan_parts": []}


def _check(label, g, expect_g4, expect_g5=None):
    ok = g["G4_no_floating"] == expect_g4
    if expect_g5 is not None:
        ok = ok and g["G5_still_standing"] == expect_g5
    print(f"[{'OK' if ok else '!!'}] {label}: "
          f"G4={g['G4_no_floating']} floaters={g['_floaters']} "
          f"G5={g['G5_still_standing']}")
    return ok


def main():
    root = os.path.join(os.path.dirname(__file__), "..", "output")
    results = []

    # 1) wardrobe door fracture: door hangs on the side panel -- the
    #    USER's verdict is KEEP (doors hang on side attachments)
    p = os.path.join(root, "_fr_door/iter_settled.glb")
    if os.path.exists(p):
        results.append(_check(
            "wardrobe door 0.75 (user verdict: KEEP -- legal hang)",
            evaluate_gates(_report(_rows(p)), _Spec(part="door_left")),
            expect_g4=True, expect_g5=True))

    # 2) shelf middle fracture: stump slot-welded, shard on lower shelf
    p = os.path.join(root, "m3_loop_v5_local/shelf_shelf_middle_severe/"
                    "iter_0_settled.glb")
    if os.path.exists(p):
        results.append(_check(
            "shelf middle fracture (stump welded, shard on shelf)",
            evaluate_gates(_report(_rows(p)), _Spec(part="shelf_middle")),
            expect_g4=True, expect_g5=True))

    # 3) synthetic TRUE floater: a part hovering with zero contacts
    fake = [{"name": "ghost_slab",
             "final_bottom_z_mm": 500.0,
             "settled_touches": [], "settled_touch_z": {}}]
    results.append(_check(
        "synthetic hover 500mm, zero contacts (MUST FAIL G4)",
        evaluate_gates(_report(fake), _Spec(part="ghost_slab")),
        expect_g4=False, expect_g5=True))

    # 4) synthetic TIP: the object toppled -- wrong anomaly, G5 fails
    fake2 = [{"name": "seat",
              "final_bottom_z_mm": 0.0,
              "settled_touches": ["leg"], "settled_touch_z": {}}]
    results.append(_check(
        "synthetic tipped object (MUST FAIL G5)",
        evaluate_gates(_report(fake2, tipped=True), _Spec(part="seat")),
        expect_g4=True, expect_g5=False))

    # 5) all normal settled samples: nothing floats, nothing tips
    g4dir = os.path.join(root, "_g4_test")
    for f in sorted(os.listdir(g4dir)) if os.path.isdir(g4dir) else []:
        if f.endswith("_settled.glb"):
            results.append(_check(
                f"normal {f} (all pass)",
                evaluate_gates(
                    _report(_rows(os.path.join(g4dir, f))), _Spec()),
                expect_g4=True, expect_g5=True))

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
