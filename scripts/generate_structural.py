"""Structural anomaly batch generator (M2 stage 1).

Generates a multi-category structural anomaly dataset:
remove + fracture on every (category, part) pair of the sample zoo,
with severity quantized into 3 levels. Every sample is SINGLE-ANOMALY
(one part x one operator x one severity) and lands with:

    output/structural/<category>_normal.glb          normal reference
    output/structural/<sample_id>/anomaly.glb        the damaged sample
    output/structural/<sample_id>/manifest.json      ground-truth label
                                                     + physics measurements
    output/structural/<sample_id>/physics.json       full settle report
    output/structural/<sample_id>/renders/*.png      Blender multi-view
    output/structural/summary.csv                    one row per sample

Severity mapping (frac = the fraction of the part's extent the stump
keeps -- see samples/_helpers.py for the weld/free semantics):

    severe   : fracture frac 0.25 | remove any
    moderate : fracture frac 0.50
    mild     : fracture frac 0.75

Usage (server):
    python scripts/generate_structural.py                 # all categories
    python scripts/generate_structural.py chair table     # subset
    python scripts/generate_structural.py --views 4 --render
    python scripts/generate_structural.py --no-physics    # geometry only
    python scripts/generate_structural.py --severities mild severe

Rendering needs Blender on PATH (or --blender /path/to/blender).
Physics needs mujoco + trimesh. Both stages fail LOUD, not silently:
a sample without a physics report or renders is marked in summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from anomalib3d.records import AnomalyRecord, SampleManifest  # noqa: E402
from anomalib3d import physics as phys  # noqa: E402
from samples import zoo  # noqa: E402
from samples.render_views import render_views, blender_available  # noqa: E402

# Fracture severity -> frac. NOTE the directions are OPPOSITE:
#  VERTICAL parts (legs, panels): frac = stump height fraction = cut
#    height. Cut HIGH (near the seat joint, frac=0.75) = the welded
#    remnant dangles high above the floor = SEVERE. Cut low = mild.
#  HORIZONTAL boards (seat, tabletop, shelves): frac = width fraction
#    the stump keeps. Keep LITTLE (frac=0.25) = most of the board
#    falls = SEVERE. Keep most = mild.
FRAC_VERTICAL = {"mild": 0.25, "moderate": 0.50, "severe": 0.75}
FRAC_HORIZONTAL = {"mild": 0.75, "moderate": 0.50, "severe": 0.25}
SEVERITY_NUM = {"mild": 0.3, "moderate": 0.5, "severe": 0.8}

# parts that make no sense to fracture vs remove, per category
NO_FRACTURE = {
    "chair": {"back_panel"},          # thin tilted panel; remove covers it
    "table": set(),
    "stool": set(),
    "shelf": {"back_board"},          # 5mm board
    "wardrobe": {"plinth"},           # remove = whole wardrobe drops 50mm
}


def _fresh_scene() -> None:
    """Official scene reset between variants.

    Replaces the hand-rolled bpy loop: without a full reset, in-process
    rebuilds rename meshes (seat.001, ..._stump.002) -- which broke the
    _stump/_piece free-body detection on the server batch (2026-12-12:
    fracture moderate/severe samples had their stumps WELDED back into
    the assembly because 'left_back_leg_stump.002' does not end with
    '_stump'). s3d.empty_scene() resets the bpy file AND sand3d's
    internal guard/unit state.
    """
    try:
        s3d.empty_scene()
    except AttributeError:                     # very old sand3d
        try:
            import bpy
            for ob in list(bpy.data.objects):
                if ob.users_scene:
                    bpy.data.objects.remove(ob, do_unlink=True)
        except Exception:  # noqa: BLE001
            pass


def _export_normal(category: str, out_root: str) -> str:
    glb = os.path.join(out_root, f"{category}_normal.glb")
    if not os.path.exists(glb):
        _fresh_scene()
        obj = zoo.BUILDERS[category]()
        s3d.export(obj, glb)
        print(f"  normal reference -> {glb}")
    return glb


def make_sample(category: str, part: str, mode: str, severity: str,
                out_root: str, run_physics: bool = True,
                render: bool = False, n_views: int = 4,
                blender_bin: str = "blender") -> dict:
    """Build ONE single-anomaly sample. Returns the summary row dict.

    mode=remove fixes severity := "severe" (the whole part is gone --
    one level only, one sample per part); fracture spans 3 levels.
    """
    if mode == "remove":
        severity = "severe"
    sample_id = f"{category}_{part}_{mode}"
    if mode == "fracture":
        sample_id += f"_{severity}"
    out_dir = os.path.join(out_root, sample_id)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # ---- build the edited variant (deterministic rebuild) ----
    _fresh_scene()
    fractures = {}
    without = set()
    if mode == "remove":
        without = {part}
    elif mode == "fracture":
        table = FRAC_VERTICAL if _is_vertical(category, part) \
            else FRAC_HORIZONTAL
        fractures = {part: table[severity]}
    else:
        raise ValueError(f"unknown mode {mode}")

    obj = zoo.BUILDERS[category](without=without, fractures=fractures)

    # part names actually present in the GLB (for the label's fragments)
    if mode == "fracture":
        fragments = [part, f"{part}_stump"] if _is_vertical(category, part) \
            else [part, f"{part}_piece"]
    else:
        fragments = [part]

    glb = os.path.join(out_dir, "anomaly.glb")
    s3d.export(obj, glb)

    # ---- ground-truth label ----
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=part,
        category=f"structural.{mode}",
        operator=mode,
        severity=SEVERITY_NUM[severity],
        extent="whole_part",
        physical_intent="settle",
        operator_args={
            "severity_label": severity,
            "rebuild": {"without": sorted(without),
                        "fractures": {k: v for k, v in fractures.items()}},
            "fragments": fragments,
            "category": category,
        },
    )

    # ---- physics ----
    report = {}
    phys_ok = False
    if run_physics:
        try:
            mesh_dir = os.path.join(out_dir, "meshes", "settle")
            report = phys.settle(glb, mesh_dir)
            phys.update_record_with_report(rec, report)
            with open(os.path.join(out_dir, "physics.json"), "w",
                      encoding="utf-8") as f:
                import json
                json.dump(report, f, ensure_ascii=False, indent=2)
            phys_ok = True
        except Exception as e:  # noqa: BLE001
            rec.status = "physics_failed"
            rec.notes = f"physics error: {type(e).__name__}: {e}"[:500]
            print(f"  !! physics failed for {sample_id}: {e}")

    # ---- renders ----
    renders = []
    render_ok = False
    if render:
        try:
            renders = render_views(glb, os.path.join(out_dir, "renders"),
                                   n_views, blender_bin)
            render_ok = bool(renders)
        except Exception as e:  # noqa: BLE001
            print(f"  !! render failed for {sample_id}: {e}")

    # ---- manifest (single-anomaly enforced at save) ----
    m = SampleManifest(
        sample_id=sample_id, records=[rec],
        source_program=f"samples/zoo.py#{category}",
        edited_program=f"samples/zoo.py#{category}"
                       f"(without={sorted(without)}, fractures={fractures})",
        physics_report={k: report.get(k) for k in
                        ("tilt_deg", "com_drift_xy_mm", "tipped",
                         "converged", "piece_fell_mm", "stump_stayed",
                         "max_part_displacement_mm")}
                        if report else {},
        artifacts={"glb": glb,
                   "renders": renders,
                   "physics_json": os.path.join(out_dir, "physics.json")
                   if phys_ok else "", },
    )
    m.save(os.path.join(out_dir, "manifest.json"))

    return {
        "sample_id": sample_id,
        "category": category,
        "part": part,
        "mode": mode,
        "severity": severity,
        "fragments": "|".join(fragments),
        "tilt_deg": report.get("tilt_deg", ""),
        "com_drift_xy_mm": report.get("com_drift_xy_mm", ""),
        "tipped": report.get("tipped", ""),
        "piece_fell_mm": ",".join(str(v) for v in
                                  report.get("piece_fell_mm", [])) or "",
        "stump_stayed": report.get("stump_stayed", ""),
        "converged": report.get("converged", ""),
        "physics_ok": phys_ok,
        "n_renders": len(renders),
        "render_ok": render_ok,
        "seconds": round(time.time() - t0, 1),
        "glb": glb,
        "manifest": os.path.join(out_dir, "manifest.json"),
    }


def _is_vertical(category: str, part: str) -> bool:
    """Vertical parts get stump cuts; horizontal boards lose a piece."""
    if part.endswith("_leg") or part.startswith(("side_panel", "body_",
                                                 "door_")):
        return True
    return part in ("back_panel",)          # chair back: vertical part


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("categories", nargs="*",
                    help="subset of: " + " ".join(zoo.CATALOG))
    ap.add_argument("--severities", nargs="*",
                    default=["mild", "moderate", "severe"],
                    choices=["mild", "moderate", "severe"])
    ap.add_argument("--modes", nargs="*", default=["remove", "fracture"],
                    choices=["remove", "fracture"])
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--render", action="store_true",
                    help="Blender multi-view renders (needs blender on PATH)")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--out", default="output/structural")
    args = ap.parse_args()

    cats = args.categories or list(zoo.CATALOG)
    for c in cats:
        if c not in zoo.CATALOG:
            sys.exit(f"unknown category '{c}'; choices: {zoo.CATALOG}")

    render = args.render
    if render and not blender_available(args.blender):
        print(f"[warn] blender not found at '{args.blender}' "
              f"-- renders will be skipped")
        render = False

    os.makedirs(args.out, exist_ok=True)
    rows = []
    jobs = []
    for cat in cats:
        _export_normal(cat, args.out)
        for part in zoo.part_names(cat):
            for mode in args.modes:
                if mode == "fracture" and part in NO_FRACTURE.get(cat, set()):
                    continue
                sevs = ["-"] if mode == "remove" else args.severities
                for sev in sevs:
                    jobs.append((cat, part, mode, sev))

    print(f"\n{len(jobs)} samples to generate "
          f"({len(cats)} categories, physics={'on' if not args.no_physics else 'OFF'}, "
          f"render={'on' if render else 'OFF'})\n")

    for i, (cat, part, mode, sev) in enumerate(jobs, 1):
        label = f"{cat}/{part}/{mode}/{sev}"
        print(f"[{i}/{len(jobs)}] {label}")
        try:
            row = make_sample(cat, part, mode, sev, args.out,
                      run_physics=not args.no_physics,
                      render=render, n_views=args.views,
                      blender_bin=args.blender)
            rows.append(row)
            print(f"    tilt={row['tilt_deg']}deg tipped={row['tipped']} "
                  f"fell={row['piece_fell_mm'] or '-'}mm "
                  f"stump_stayed={row['stump_stayed'] or '-'} "
                  f"({row['seconds']}s)")
        except Exception as e:  # noqa: BLE001
            rows.append({"sample_id": f"{cat}_{part}_{mode}_{sev}",
                         "category": cat, "part": part, "mode": mode,
                         "severity": sev, "error": f"{type(e).__name__}: {e}"})
            print(f"    !! FAILED: {type(e).__name__}: {e}")

    # ---- summary ----
    fields = ["sample_id", "category", "part", "mode", "severity",
              "fragments", "tilt_deg", "com_drift_xy_mm", "tipped",
              "piece_fell_mm", "stump_stayed", "converged", "physics_ok",
              "n_renders", "render_ok", "seconds", "glb", "manifest",
              "error"]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if "error" not in r)
    phys_ok = sum(1 for r in rows if r.get("physics_ok"))
    print(f"\nDone: {ok}/{len(rows)} samples "
          f"({phys_ok} with physics, "
          f"{sum(1 for r in rows if r.get('render_ok'))} with renders)")
    print(f"    -> {args.out}/summary.csv")


if __name__ == "__main__":
    main()
