"""Human-readable run summary (2026-12-16 user feedback).

Answers, for one demo06 output root:
  1. WHICH samples are qualified / disqualified (and WHY, gate by gate)
  2. did the LLM actually run a chain of thought WITH parameter
     changes -- every iteration's operator/params/design-diff side by
     side, with the gate feedback that drove each change
  3. at WHICH iteration each kept sample became acceptable
  4. what is IN each sample directory (what every file means)

Usage:
    python scripts/summarize_run.py output/v04_real
    python scripts/summarize_run.py output/v04_real --verbose   # per-gate rows
    python scripts/summarize_run.py output/v04_real --markdown report.md
"""
import argparse
import csv
import glob
import json
import os
import sys

GATE_ORDER = ["G1_converged", "G2_consequence", "G3_no_artifact",
              "G4_no_floating", "G5_still_standing", "G6_area_consistency"]


def _fmt_params(p):
    if not p:
        return "{}"
    keys = ("shape", "anchor", "extent", "aspect", "depth", "seed",
            "frac", "offset", "source")
    picked = {k: p[k] for k in keys if k in p}
    return json.dumps(picked, ensure_ascii=False)


def _param_diff(old, new):
    """Which keys changed between two param dicts (the LLM's repair)."""
    keys = set(old) | set(new)
    ch = []
    for k in sorted(keys):
        a, b = old.get(k, None), new.get(k, None)
        if a != b:
            ch.append(f"{k}: {a} -> {b}")
    return "; ".join(ch) or "(no change)"


def summarize_sample_dir(d):
    """One sample dir -> the evidence dict (kept/discarded + trail)."""
    sid = os.path.basename(d)
    out = {"sample_id": sid, "dir": d, "files": {},
           "iterations": [], "kept": None, "accept_iter": None,
           "reason": "", "manifest": None}
    itlog = os.path.join(d, "iteration_log.json")
    if os.path.exists(itlog):
        with open(itlog, encoding="utf-8") as f:
            logs = json.load(f)
        prev_params = {}
        for i, l in enumerate(logs):
            call = l.get("call") or {}
            params = call.get("params") or {}
            gates = (l.get("outcome") or {}).get("gates") or {}
            report = (l.get("outcome") or {}).get("report") or {}
            row = {
                "iter": i,
                "operator": call.get("operator", "?"),
                "part": call.get("part", "?"),
                "params": _fmt_params(params),
                "param_change": _param_diff(prev_params, params)
                if prev_params else "(first call)",
                "design": (call.get("design") or {}),
                "reasoning": call.get("reasoning", ""),
                "failed_gates": [k for k in GATE_ORDER if gates.get(k) is False],
                "passed_gates": [k for k in GATE_ORDER if gates.get(k) is True],
                "why": {k: v for k, v in gates.items()
                        if k.startswith("_why")},
                "measured": {k: report.get(k) for k in
                             ("tilt_deg", "com_drift_xy_mm",
                              "piece_fell_mm", "damage_area_ratio",
                              "tipped")},
                "vision": report.get("_vision"),
                "error": l.get("error", ""),
                "accepted": l.get("accepted", False),
            }
            out["iterations"].append(row)
            prev_params = params
        final_acc = [i for i, l in enumerate(logs) if l.get("accepted")]
        out["accept_iter"] = final_acc[0] + 1 if final_acc else None
    man = os.path.join(d, "manifest.json")
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            out["manifest"] = json.load(f)
        out["kept"] = True
        rec = (out["manifest"].get("records") or [{}])[0]
        pr = out["manifest"].get("physics_report") or {}
        out["reason"] = (
            f"accepted at iteration {out['accept_iter']} "
            f"({rec.get('operator')} on {rec.get('part_name')}, "
            f"ratio={pr.get('damage_area_ratio')}, "
            f"severity {pr.get('severity_declared')}"
            + (f" -> measured {pr.get('severity_measured')}"
               if pr.get("severity_measured") and
               pr.get("severity_measured") != pr.get("severity_declared")
               else "")
            + ")")
    else:
        out["kept"] = False
        last_err = next((r["error"] for r in reversed(out["iterations"])
                         if r["error"]), "")
        last_fail = next((", ".join(r["failed_gates"])
                          for r in reversed(out["iterations"])
                          if r["failed_gates"]), "")
        out["reason"] = f"discarded: {last_err or last_fail or 'no manifest'}"
    # inventory
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isdir(p):
            n = len(glob.glob(os.path.join(p, "**", "*.png"),
                              recursive=True))
            out["files"][f + "/"] = f"{n} images" if n else "dir"
        else:
            out["files"][f] = f"{os.path.getsize(p)} B"
    return out


FILE_LEGEND = {
    "normal.glb": "undamaged reference (paired control for the dataset)",
    "anomaly.glb": "the ACCEPTED settled anomaly (final poses baked)",
    "iter_N.glb": "pre-settle variant of iteration N (as the operator built it)",
    "iter_N_settled.glb": "iteration N AFTER the MuJoCo settle (baked poses)",
    "itN_views/": "in-loop multi-view renders of iteration N: view_XX.png (RGB, turntable) + hero.png + masks/ (white-on-black anomaly mask per view)",
    "physics.json": "full physics report + gates of the accepted iteration",
    "manifest.json": "THE LABEL: operator, params, design block, gate report, severity declared vs measured (dataset entry -- present == qualified)",
    "iteration_log.json": "every LLM call (operator/params/design/reasoning) + physics outcome + gate verdict, per round",
    "prompt_itN.json": "--debug-prompt: the exact system/user message of round N",
    "meshes/": "MuJoCo OBJ assets (internal, per-iteration leak-free dirs)",
    "custom_ops/": "sandboxed LLM-authored operators (.py + sha256 .json)",
    "program_edit.py": "the source of the custom operator used by this sample",
    "renders/": "final RGB renders of the kept sample",
    "renders/masks/": "final anomaly masks of the kept sample",
    "renders_normal/": "renders of the normal reference",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="demo06 --out directory")
    ap.add_argument("--verbose", action="store_true",
                    help="show the per-gate table for every iteration")
    ap.add_argument("--markdown", default="",
                    help="also write the report to this .md file")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        sys.exit(f"no such directory: {args.root}")

    # sample dirs = subdirs with iteration_log.json (skip _discarded
    # is listed separately)
    sample_dirs = []
    for d in sorted(os.listdir(args.root)):
        p = os.path.join(args.root, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p,
                                                      "iteration_log.json")):
            sample_dirs.append(p)
    disc_root = os.path.join(args.root, "_discarded")
    disc_dirs = []
    if os.path.isdir(disc_root):
        disc_dirs = [os.path.join(disc_root, d)
                     for d in sorted(os.listdir(disc_root))
                     if os.path.isdir(os.path.join(disc_root, d))]

    lines = []
    lines.append(f"# Run report: {args.root}")
    lines.append(f"qualified samples: {len(sample_dirs)} -- "
                 f"discarded: {len(disc_dirs)} "
                 f"(retention "
                 f"{len(sample_dirs)}/{len(sample_dirs) + len(disc_dirs)}"
                 f" = {100.0 * len(sample_dirs) / max(1, len(sample_dirs) + len(disc_dirs)):.0f}%)\n")

    # ---- qualified ----
    lines.append("=" * 72)
    lines.append("QUALIFIED (manifest.json present -- these ARE the dataset)")
    lines.append("=" * 72)
    for d in sample_dirs:
        s = summarize_sample_dir(d)
        lines.append(f"\n  [KEEP] {s['sample_id']}")
        lines.append(f"    {s['reason']}")
        if s["accept_iter"]:
            lines.append(f"    became acceptable at iteration "
                         f"{s['accept_iter']}/{len(s['iterations'])}")
        # chain-of-thought evidence: what changed per round + why
        for r in s["iterations"]:
            dsg = r["design"] or {}
            size = (dsg.get("size_choice") or {})
            shape = (dsg.get("shape_choice") or {})
            lines.append(
                f"    it{r['iter']}: {r['operator']}({r['part']}, "
                f"{r['params']})  accepted={r['accepted']}")
            if r["iter"] > 0:
                lines.append(f"      param change: {r['param_change']}")
            if size or shape:
                lines.append(f"      design: band={size.get('band', '?')} "
                             f"shape={shape.get('shape', '?')}/"
                             f"{shape.get('anchor', '?')} "
                             f"rationale={(size.get('rationale') or '')[:70]}")
            if r["failed_gates"]:
                lines.append(f"      failed: {', '.join(r['failed_gates'])}"
                             + (f" -- {r['why']}" if r["why"] else ""))
            elif r["accepted"]:
                lines.append(f"      all gates pass"
                             + (f"; vision: "
                                f"{(r['vision'] or {}).get('reason', '')}"
                                if r["vision"] else ""))
            if r["error"]:
                lines.append(f"      error: {r['error'][:140]}")

    # ---- discarded ----
    if disc_dirs:
        lines.append("\n" + "=" * 72)
        lines.append("DISQUALIFIED (moved to _discarded/ with evidence)")
        lines.append("=" * 72)
        for d in disc_dirs:
            s = summarize_sample_dir(d)
            lines.append(f"\n  [REJECT] {s['sample_id']}")
            lines.append(f"    {s['reason']}")
            for r in s["iterations"][-2:]:
                lines.append(f"    it{r['iter']}: {r['operator']}("
                             f"{r['params']}) failed: "
                             f"{', '.join(r['failed_gates']) or r['error'][:80]}")

    # ---- csv cross-check ----
    csv_path = os.path.join(args.root, "loop_summary.csv")
    if os.path.exists(csv_path):
        lines.append("\n" + "=" * 72)
        lines.append("loop_summary.csv (machine-readable, all runs)")
        lines.append("=" * 72)
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mark = "KEEP " if row["kept"] == "True" else "REJ  "
                lines.append(f"  {mark}{row['sample_id']}: iters="
                             f"{row.get('iterations')} "
                             f"ratio={row.get('damage_area_ratio') or '-'} "
                             f"channel={row.get('g2_channel') or '-'} "
                             f"sev={row.get('severity')}"
                             + (f" -> {row['severity_measured']}"
                                if row.get("severity_measured") else ""))

    # ---- file legend ----
    lines.append("\n" + "=" * 72)
    lines.append("WHAT IS IN A SAMPLE DIRECTORY")
    lines.append("=" * 72)
    for k, v in FILE_LEGEND.items():
        lines.append(f"  {k:<22} {v}")

    txt = "\n".join(lines)
    print(txt)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print(f"\n[summarize] report written to {args.markdown}")


if __name__ == "__main__":
    main()
