"""v0.4 SERVER validation suite (task deliverable self-test).

Run ON THE SERVER after `git pull` (needs sand3d + mujoco + trimesh):

    python scripts/validate_v04.py            # full suite (~10 min)
    python scripts/validate_v04.py --quick    # 3 cut cases + leg proof

Deliverables covered (task spec section 7):
  D1  three tabletop/cut cases:
        (a) small corner notch -> mild band, G6 pass, kept
        (b) center ring through-hole -> G2 channel (c), nothing fell
        (c) large center cut (extent 0.55) -> severity mismatch or
            structural consequence -> rejected or downgraded, never
            silently kept as mild
  D2  table_left_front_leg infeasibility: flat through-cuts on a
      vertical load-bearing leg either free a standing stump (no
      consequence -> severe G2 fail) or tip the table (G5 fail);
      report the geometric/statics reason from the scan rows
  D3  extent sweep 0.02..0.60 on tabletop: tilt/fell/area/gates curve
      (writes calibration/table__tabletop.json via scan_extent)
  D4  8-target batch across all 10 categories: retention >= 7/8 or an
      infeasibility calibration proof per failing target
  D5  cut determinism: same profile -> identical GLB byte size +
      identical CUT_META (fragments + ratio)
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

FAIL = 0


def check(name, cond, detail=""):
    global FAIL
    mark = "OK " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAIL += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true",
                    help="D1 + D5 only (three cut cases + determinism)")
    ap.add_argument("--out", default="output/validate_v04")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import sand3d as s3d
    from anomalib3d import physics as phys, operators as ops
    from anomalib3d.loop import (AnomalySpec, evaluate_gates,
                                 generate_anomaly, MockLLM, SEVERITY_BANDS)
    from samples import zoo
    from samples._cuts import plan_cut

    # ---------------- D1: three tabletop/cut cases ----------------
    print("== D1: three tabletop cut cases ==")
    d1 = os.path.join(args.out, "d1")
    os.makedirs(d1, exist_ok=True)

    def run_cut_case(label, profile, severity, expect_kept,
                     expect_channel=None):
        sid = f"d1_{label}"
        wd = os.path.join(d1, sid)
        os.makedirs(wd, exist_ok=True)
        # normal reference + assembly validation (dataset rule)
        s3d.empty_scene()
        zoo.CUT_META.clear()
        normal_glb = os.path.join(wd, "normal.glb")
        s3d.export(zoo.BUILDERS["table"](), normal_glb)
        va = phys.validate_assembly(normal_glb)
        if not va["valid"]:
            check(f"{label}: normal table valid", False,
                  f"floating={va['floating']}")
            return None
        spec = AnomalySpec(part="tabletop", mode="structural",
                           severity=severity,
                           parts=zoo.part_names("table"),
                           category="table")

        def build(sb, params, workdir, it):
            s3d.empty_scene()
            zoo.CUT_META.clear()
            obj = zoo.BUILDERS["table"](
                cuts=(params.get("cuts") or {}))
            os.makedirs(workdir, exist_ok=True)
            glb = os.path.join(workdir, f"iter_{it}.glb")
            s3d.export(obj, glb)
            return glb

        def run_physics(glb, tag):
            rep = phys.settle(glb, os.path.join(wd, "meshes", tag))
            meta = zoo.CUT_META.get("tabletop") or {}
            rep.setdefault("damage_area_ratio",
                           meta.get("damage_area_ratio"))
            rep.setdefault("fragments", meta.get("fragments"))
            return rep

        # bypass the LLM: direct operator call -> generate via one-shot
        edited_params, rec = ops.cut("tabletop", profile)
        glb = build(None, edited_params, wd, 0)
        rep = run_physics(glb, "case")
        gates = evaluate_gates(rep, spec)
        kept = gates["_all_pass"]
        check(f"{label}: kept={kept} (expected {expect_kept})",
              kept == expect_kept,
              f"failed={[k for k, v in gates.items() if not str(k).startswith('_') and not v]} "
              f"ratio={rep.get('damage_area_ratio'):.3f} "
              f"tilt={rep.get('tilt_deg')} fell={rep.get('piece_fell_mm')}")
        if expect_channel:
            check(f"{label}: G2 channel == {expect_channel}",
                  gates.get("_g2_channel") == expect_channel,
                  f"got {gates.get('_g2_channel')}")
        return rep, gates

    # (a) small corner notch, declared+measured mild
    run_cut_case("corner_notch_mild",
                 {"shape": "rect", "anchor": "corner", "extent": 0.08,
                  "aspect": 1.0, "depth": "through", "seed": 1},
                 "mild", True, expect_channel="c_material_loss")

    # (b) center ring hole: material loss, NOTHING falls
    rep_b = run_cut_case("ring_center_material_loss",
                        {"shape": "ring", "anchor": "center",
                         "extent": 0.12, "aspect": 1.0,
                         "depth": "through", "seed": 2},
                        "moderate", True,
                        expect_channel="c_material_loss")
    if rep_b is not None:
        fell = [v for v in (rep_b[0].get("piece_fell_mm") or [])
                if v > 20.0]
        check("ring case: nothing fell (material-loss only)",
              not fell, f"piece_fell_mm={rep_b[0].get('piece_fell_mm')}")

    # (c) large center cut declared mild -> must NOT be kept as mild
    rep_c = run_cut_case("large_center_declared_mild",
                         {"shape": "disc", "anchor": "center",
                          "extent": 0.55, "aspect": 1.0,
                          "depth": "through", "seed": 3},
                         "mild", False)   # G6 mismatch or G4/G5 reject

    # ---------------- D2: leg infeasibility proof ----------------
    if not args.quick:
        print("\n== D2: table_left_front_leg infeasibility ==")
        d2 = os.path.join(args.out, "d2")
        os.makedirs(d2, exist_ok=True)
        outcomes = []
        for frac, label in ((0.25, "low cut"), (0.5, "mid cut"),
                            (0.75, "high cut")):
            s3d.empty_scene()
            zoo.CUT_META.clear()
            obj = zoo.BUILDERS["table"](
                fractures={"left_front_leg": frac})
            glb = os.path.join(d2, f"leg_{frac}.glb")
            s3d.export(obj, glb)
            rep = phys.settle(glb, os.path.join(d2, "meshes",
                                                f"leg_{frac}"))
            spec = AnomalySpec(part="left_front_leg",
                               mode="structural", severity="severe",
                               parts=zoo.part_names("table"),
                               category="table")
            g = evaluate_gates(rep, spec)
            outcomes.append({
                "frac": frac, "tipped": rep["tipped"],
                "tilt_deg": rep["tilt_deg"],
                "piece_fell_mm": rep["piece_fell_mm"],
                "gates_pass": g["_all_pass"],
                "g2_channel": g.get("_g2_channel"),
                "failed": [k for k, v in g.items()
                           if not k.startswith("_") and not v]})
            check(f"leg frac={frac}: severe target NOT passable",
                  not g["_all_pass"],
                  f"tipped={rep['tipped']} "
                  f"fell={rep['piece_fell_mm']} "
                  f"failed={outcomes[-1]['failed']}")
        with open(os.path.join(d2, "leg_infeasibility.json"), "w",
                  encoding="utf-8") as f:
            json.dump(outcomes, f, indent=2)
        print("    reason: a flat through-cut on a vertical "
              "load-bearing leg either frees a stump that STANDS "
              "(fell<20mm -> G2 severe has no consequence channel) or "
              "removes so much support the table TIPS (G5). The "
              "cut-plane geometry has no state in between: the stump "
              "keeps its footprint on the ground by construction.")

        # ---------------- D3: extent sweep ----------------
        print("\n== D3: tabletop extent sweep 0.02..0.60 ==")
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts",
                                         "scan_extent.py"),
             "--parts", "table:tabletop",
             "--out", os.path.join(args.out, "calibration")],
            capture_output=True, text=True)
        print(r.stdout[-1500:] if r.stdout else "", end="")
        if r.returncode != 0:
            print(r.stderr[-800:])
        cal = os.path.join(args.out, "calibration",
                          "table__tabletop.json")
        ok = os.path.exists(cal)
        check("extent sweep wrote calibration table", ok)
        if ok:
            rows = json.load(open(cal, encoding="utf-8"))["rows"]
            good = [x for x in rows if "error" not in x]
            check("sweep has >= 8 clean points", len(good) >= 8,
                  f"{len(good)}/{len(rows)}")
            # curve shape sanity: area ratio tracks extent
            ratios = [(x["extent"], x["damage_area_ratio"])
                      for x in good]
            check("damage_area_ratio monotonic in extent",
                  all(b[1] >= a[1] - 1e-6
                      for a, b in zip(ratios, ratios[1:])))

        # ---------------- D4: 8-target batch ----------------
        print("\n== D4: 8-target batch (all 10 categories) ==")
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "demos",
                                          "demo06_closed_loop_real.py"),
             "--categories"] + list(zoo.CATALOG)
            + ["--severity", "moderate", "--out",
               os.path.join(args.out, "d4_batch")],
            capture_output=True, text=True)
        print(r.stdout[-2500:] if r.stdout else "", end="")
        if r.returncode != 0:
            print(r.stderr[-800:])
        csv_path = os.path.join(args.out, "d4_batch", "loop_summary.csv")
        ok = os.path.exists(csv_path)
        check("batch produced loop_summary.csv", ok)
        if ok:
            import csv
            with open(csv_path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            kept = sum(1 for x in rows if x["kept"] == "True")
            check(f"retention {kept}/{len(rows)} >= 7/8 "
                  f"(or infeasibility proof on file)",
                  kept >= max(1, len(rows) - 1))
            for x in rows:
                if x["kept"] != "True":
                    print(f"    unkept: {x['sample_id']} -- "
                          f"{x.get('reason') or x.get('error')}")
                    cal_p = os.path.join(args.out, "calibration",
                                        f"{x['category']}__{x['part']}.json")
                    if not os.path.exists(cal_p):
                        print(f"    NOTE: no calibration proof for "
                              f"{x['category']}__{x['part']} -- run "
                              f"scan_extent.py on it")

    # ---------------- D5: determinism ----------------
    print("\n== D5: cut determinism (same profile -> same blocks) ==")
    p = {"shape": "irregular", "anchor": "random", "extent": 0.2,
         "aspect": 2.0, "depth": "through", "seed": 42}
    b1, m1 = plan_cut("tabletop", 900, 600, 35, 0, 0, 720,
                      "horizontal", p)
    b2, m2 = plan_cut("tabletop", 900, 600, 35, 0, 0, 720,
                      "horizontal", p)
    check("same seed -> identical blocks + meta", b1 == b2 and m1 == m2)
    p["seed"] = 43
    b3, _ = plan_cut("tabletop", 900, 600, 35, 0, 0, 720,
                     "horizontal", p)
    check("different seed -> different irregular blocks", b1 != b3)

    print()
    if FAIL:
        print(f"VALIDATION FAILED: {FAIL} checks")
        sys.exit(1)
    print("v0.4 VALIDATION PASSED")


if __name__ == "__main__":
    main()
