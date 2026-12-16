"""Calibration scan (v0.4, R5): extent sweep per (category, part).

For every (category, part) pair the scan builds cut variants across the
extent range 0.02..0.60, settles each, and records tilt / drift /
piece_fell / damage_area_ratio / gates. Output: calibration/<cat>__<part>.json
(one row per extent), which the loop's suggested_next reads to pick
candidates from the FEASIBLE band (gate-passing extents) before burning
LLM iterations.

Run ON THE SERVER (needs sand3d + mujoco):
    python scripts/scan_extent.py --categories table shelf \\
        --parts table:tabletop shelf:shelf_middle \\
        --extents 0.02 0.05 0.08 0.15 0.25 0.40 0.60

Default grid covers the mild/moderate/severe band boundaries. The
report also marks, per extent, whether each severity target would pass
(G2/G6 view), so --severity auto runs can pick extents with known
physics up front.

Table_left_front_leg infeasibility proof (task deliverable #2) is also
emitted when the pair is scanned: a flat through-cut on a vertical
load-bearing leg either (a) frees a stump that stands still (no
consequence -> G2 severe fails) or (b) removes so much that the table
tips (G5 fails). The scan data itself IS the proof.
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from anomalib3d import physics as phys  # noqa: E402
from anomalib3d.loop import evaluate_gates, AnomalySpec  # noqa: E402
from samples import zoo  # noqa: E402

DEFAULT_EXTENTS = (0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.20, 0.30,
                   0.40, 0.50, 0.60)


def scan_one(category, part, extents, out_dir, severity="moderate",
             depth="through", shape="rect", anchor="corner", seed=1):
    dims = zoo.part_dims(category, part)
    rows = []
    for ex in extents:
        profile = {"shape": shape, "anchor": anchor, "extent": ex,
                   "aspect": 1.0, "depth": depth, "seed": seed}
        s3d.empty_scene()
        zoo.CUT_META.clear()
        try:
            obj = zoo.BUILDERS[category](cuts={part: profile})
        except Exception as e:  # noqa: BLE001
            rows.append({"extent": ex, "error": f"{type(e).__name__}: {e}"})
            continue
        wd = os.path.join(out_dir, f"{category}__{part}", f"ex{ex}")
        os.makedirs(wd, exist_ok=True)
        glb = os.path.join(wd, "variant.glb")
        s3d.export(obj, glb)
        try:
            report = phys.settle(glb, os.path.join(wd, "meshes"))
        except Exception as e:  # noqa: BLE001
            rows.append({"extent": ex, "error": f"settle: {type(e).__name__}: {e}"})
            continue
        meta = zoo.CUT_META.get(part) or {}
        report["damage_area_ratio"] = meta.get("damage_area_ratio")
        # gate view per severity target
        per_sev = {}
        for sev in ("mild", "moderate", "severe"):
            spec = AnomalySpec(part=part, mode="structural", severity=sev,
                               parts=zoo.part_names(category),
                               category=category)
            g = evaluate_gates(report, spec)
            per_sev[sev] = {k: v for k, v in g.items()
                            if not k.startswith("_")}
        rows.append({
            "extent": ex,
            "damage_area_ratio": report.get("damage_area_ratio"),
            "tipped": report.get("tipped"),
            "tilt_deg": report.get("tilt_deg"),
            "com_drift_xy_mm": report.get("com_drift_xy_mm"),
            "piece_fell_mm": report.get("piece_fell_mm"),
            "orphan_parts": report.get("orphan_parts"),
            "g2_channel": None,          # filled below from gates
            "gates_by_severity": per_sev,
            "fragments": meta.get("fragments"),
        })
        # stamp the channel actually used by the scan severity
        spec_scan = AnomalySpec(part=part, mode="structural",
                                severity=severity,
                                parts=zoo.part_names(category),
                                category=category)
        rows[-1]["g2_channel"] = evaluate_gates(
            report, spec_scan).get("_g2_channel")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--categories", nargs="*", default=[])
    ap.add_argument("--parts", nargs="*", default=[],
                    help="'category:part' tokens; bare part names "
                         "expand across --categories")
    ap.add_argument("--extents", nargs="*", type=float,
                    default=list(DEFAULT_EXTENTS))
    ap.add_argument("--severity", default="moderate")
    ap.add_argument("--depth", default="through",
                    choices=("through", "partial"))
    ap.add_argument("--out", default="calibration")
    args = ap.parse_args()

    # job assembly (same token grammar as demo06)
    jobs = []
    for token in args.parts:
        if ":" in token:
            cat, p = token.split(":", 1)
            if cat not in zoo.CATALOG:
                sys.exit(f"unknown category '{cat}'")
            jobs.append((cat, p))
        else:
            for cat in args.categories:
                jobs.append((cat, token))
    if not jobs:
        # default: one representative part per category (all 10)
        demo_part = {"chair": "seat", "table": "tabletop",
                     "stool": "seat", "shelf": "shelf_middle",
                     "wardrobe": "door_left", "bed": "mattress",
                     "desk": "desktop", "cabinet": "door_left",
                     "bench": "bench_top", "nightstand": "drawer_front"}
        cats = args.categories or list(zoo.CATALOG)
        jobs = [(c, demo_part[c]) for c in cats]

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for cat, part in jobs:
        print(f"[scan] {cat}.{part}: extents={args.extents}")
        rows = scan_one(cat, part, args.extents, args.out,
                        severity=args.severity, depth=args.depth)
        path = os.path.join(args.out, f"{cat}__{part}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"category": cat, "part": part,
                       "depth": args.depth, "rows": rows},
                      f, ensure_ascii=False, indent=2)
        # feasible bands per severity: extents where all gates pass
        bands = {}
        for sev in ("mild", "moderate", "severe"):
            ok = [r["extent"] for r in rows
                  if "error" not in r
                  and all(v for v in r["gates_by_severity"][sev].values())]
            bands[sev] = ok
        summary[f"{cat}__{part}"] = bands
        print(f"    -> {path}; feasible: "
              + ", ".join(f"{s}={b}" for s, b in bands.items()))

    with open(os.path.join(args.out, "index.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[scan] index -> {os.path.join(args.out, 'index.json')}")


if __name__ == "__main__":
    main()
