"""demo06 -- the REAL closed loop, end to end, multi-category.

This is the pipe we promised:
  spec (category, part?, severity)
      -> LLM picks ONE operator + params        [MockLLM offline | GLM-4.6V]
      -> zoo rebuild -> GLB                     (sand3d, deterministic)
      -> physics settle                         (MuJoCo multi-body)
      -> gates G1/G2/G3                         (physics-honest)
      -> if fail: report -> back to the LLM     (adjust params/operator)
      -> pass -> manifest saved (single record)
      -> optional: Blender render of the kept sample

Difference vs demo05: the full zoo (5 categories), the fixed physics
library (anomalib3d.physics.settle), real LLM support, and per-spec
workdirs so nothing collides.

Usage (server):
    # offline, no LLM service needed (MockLLM -- deterministic):
    python demos/demo06_closed_loop_real.py

    # real LLM (GLM-4.6V on 172.31.226.66:8001):
    export ANOMALY_LLM_BASE_URL=http://172.31.226.66:8001/v1
    export ANOMALY_LLM_MODEL=glm-4.6v-106b-awq
    python demos/demo06_closed_loop_real.py --llm real

    # options:
    python demos/demo06_closed_loop_real.py --llm real --severe \
        --render --samples 8
"""
import argparse
import glob
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from anomalib3d.loop import (AnomalySpec, MockLLM,  # noqa: E402
                             OpenAICompatLLM, generate_anomaly)
from anomalib3d import physics as phys  # noqa: E402
from samples import zoo  # noqa: E402

# v0.4 four-axis guidance shown to the LLM (matches SYSTEM_PROMPT)
FRAC_GUIDE = ("Design axes: extent = defect area / part face area in "
              "[0.02,0.60]; severity bands on measured damage_area_ratio "
              "are mild [0,0.10], moderate [0.05,0.30], severe [0.15,0.60]. "
              "Prefer cut(part, shape, anchor, extent, aspect, depth, seed) "
              "for region defects; fracture's frac: vertical parts = cut "
              "height fraction from bottom (0.25 mild..0.75 severe), "
              "horizontal boards = width fraction kept by the supported "
              "side. Load-bearing parts (legs/side panels) are G5-tipping "
              "risks -- prefer non-load-bearing panels/doors/boards for "
              "material-loss defects.")


def build_variant(category: str):
    """Returns the build_variant callable the loop expects."""

    def _build(sample_builder, rebuild_params, workdir, it):
        s3d.empty_scene()
        from samples import zoo
        zoo.CUT_META.clear()          # stale meta from a previous build
        without = set(rebuild_params.get("without", []))
        shifts = {k: tuple(v) for k, v in
                  (rebuild_params.get("shifts") or {}).items()}
        fractures = {k: float(v) for k, v in
                     (rebuild_params.get("fractures") or {}).items()}
        cuts = {k: dict(v) for k, v in
                (rebuild_params.get("cuts") or {}).items()}
        if "custom_blocks" in rebuild_params:
            # R6 sandbox route: the part is replaced by validated
            # <part>__fNN blocks from the custom operator
            part, blocks = rebuild_params["custom_blocks"]
            without = without | {part}
            base = zoo.BUILDERS[category](without=without, shifts=shifts,
                                          fractures=fractures)
            obj = s3d.assembly(category, base,
                               *zoo.build_from_blocks(blocks))
        else:
            obj = zoo.BUILDERS[category](without=without, shifts=shifts,
                                         fractures=fractures, cuts=cuts)
        os.makedirs(workdir, exist_ok=True)
        glb = os.path.join(workdir, f"iter_{it}.glb")
        s3d.export(obj, glb)
        return glb

    return _build


def render_factory_for(sample_id: str, blender_bin: str,
                       n_views: int, category: str):
    """In-loop per-iteration renderer (2026-12-16 user rule): every
    settled iteration is rendered multi-view + mask BEFORE the gates
    and the VLM decision -- visual evidence joins the loop, not the
    post-mortem. Returns None when Blender is unavailable (physics-
    only mode, honest degradation)."""
    from samples.render_views import (render_views as _rv,
                                      blender_available)
    if not blender_available(blender_bin):
        print("  [loop-render] blender unavailable -> "
              "physics-only iteration evidence")
        return None

    def _render(glb, iter_dir):
        frags = None
        try:
            import trimesh
            scene = trimesh.load(glb, force="scene")
            names = [str(g) for g in scene.graph.nodes_geometry]
            fam = [n for n in names if "__f" in n or n.endswith(
                ("_stump", "_piece"))]
            frags = fam or None
        except Exception:  # noqa: BLE001
            pass
        rgb = _rv(glb, iter_dir, n_views, blender_bin, fragments=frags)
        masks = sorted(glob.glob(os.path.join(iter_dir, "masks",
                                              "*.png")))
        return rgb, masks

    return _render


def run_physics_factory(sample_dir: str):
    def _run(glb, tag):
        # unique mesh dir per iteration (OBJ-leak rule)
        return phys.settle(glb, os.path.join(sample_dir,
                                             "meshes", tag))

    return _run


def _calibration_hint(calibration_dir, category, part):
    """Feasible extents from the scan table -> a one-line prompt hint.

    Cuts LLM iterations by telling it, up front, which extents the
    calibration scan already proved gate-passing for this part.
    Returns "" when no table exists (first run on a new part).
    """
    if not calibration_dir:
        return ""
    path = os.path.join(calibration_dir,
                         f"{category}__{part}.json")
    if not os.path.exists(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            cal = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ""
    rows = cal.get("rows") or []
    bands = {}
    for sev in ("mild", "moderate", "severe"):
        ok = [r.get("extent") for r in rows
              if "error" not in r
              and isinstance(r.get("extent"), (int, float))
              and all(v for v in (r.get("gates_by_severity", {})
                                  .get(sev) or {}).values())]
        if ok:
            bands[sev] = sorted(set(ok))
    if not bands:
        return ""
    pretty = "; ".join(f"{s}: {b}" for s, b in bands.items())
    return (f" CALIBRATED feasible extents for this exact part "
            f"(scan-verified, prefer these): {pretty}.")


def run_one(category: str, part: str, severity: str, mode: str,
            llm, out_root: str, render: bool, n_views: int,
            blender_bin: str, sample_id: str = "",
            vision: bool = False, allow_code_edit: bool = False,
            allow_downgrade: bool = False, debug_prompt: bool = False,
            calibration_dir: str = "",
            loop_render: bool = False, blender: str = "blender",
            ) -> dict:
    """One closed-loop run. Returns a summary dict.

    severity="auto" expands into THREE runs (mild/moderate/severe) of
    the same target under the same normal reference (R5); every other
    value is a single run.
    """
    if severity == "auto":
        rows = []
        for sev in ("mild", "moderate", "severe"):
            sid = sample_id or f"{category}_{part}"
            rows.append(run_one(category, part, sev, mode, llm, out_root,
                                render, n_views, blender_bin,
                                sample_id=f"{sid}_{sev}",
                                vision=vision,
                                allow_code_edit=allow_code_edit,
                                allow_downgrade=allow_downgrade,
                                debug_prompt=debug_prompt,
                                calibration_dir=calibration_dir,
                                loop_render=loop_render,
                                blender=blender))
        return rows          # a family of three runs (main flattens)

    parts = zoo.part_names(category)
    if part not in parts:
        raise ValueError(f"part '{part}' not in {category} parts {parts}")

    sid = sample_id or f"{category}_{part}_{severity}"
    sample_dir = os.path.join(out_root, sid)
    os.makedirs(sample_dir, exist_ok=True)
    t0 = time.time()

    # ---- keep the NORMAL reference alongside the anomaly ----
    # (dataset coherence: each sample dir carries its own control)
    s3d.empty_scene()
    normal = zoo.BUILDERS[category]()
    normal_glb = os.path.join(sample_dir, "normal.glb")
    s3d.export(normal, normal_glb)

    # ---- sanity gate: the NORMAL sample must be a valid assembly ----
    # (catches geometry-authoring bugs like the floating back panel;
    # a broken normal is a broken dataset -> reject the whole job)
    va = phys.validate_assembly(normal_glb)
    if not va["valid"]:
        raise ValueError(f"normal {category} failed assembly validation: "
                         f"floating={va['floating']} -- job rejected")

    spec = AnomalySpec(
        part=part, mode=mode, severity=severity,
        parts=parts,
        category=category,          # v0.4: sandbox ctx + repair hints
        notes=FRAC_GUIDE + _calibration_hint(calibration_dir,
                                              category, part),
    )

    manifest, logs = generate_anomaly(
        sample_builder=lambda: None,
        build_variant=build_variant(category),
        run_physics=run_physics_factory(sample_dir),
        spec=spec,
        llm=llm,
        workdir=sample_dir,
        sample_id=sid,
        allow_code_edit=allow_code_edit,
        allow_downgrade=allow_downgrade,
        debug_prompt=debug_prompt,
        calibration_dir=calibration_dir or None,
        render_factory=(render_factory_for(sid, blender, n_views,
                                           category)
                        if (loop_render and render) else None),
        llm_review=bool(loop_render and vision and llm is not None
                        and hasattr(llm, "review_images")),
    )

    # dump the iteration log (the closed-loop evidence trail)
    # v0.4.2: llm_raw_reply/llm_thinking ride along (empty for
    # MockLLM) so the thinking chain is in ONE file per sample
    def _log_json(l):
        d = {"iteration": l.iteration, "call": l.call,
             "outcome": l.outcome, "accepted": l.accepted,
             "error": l.error}
        raw = getattr(l, "llm_raw_reply", "")
        think = getattr(l, "llm_thinking", "")
        if raw:
            d["llm_raw_reply"] = raw
        if think:
            d["llm_thinking"] = think
        return d

    with open(os.path.join(sample_dir, "iteration_log.json"), "w",
              encoding="utf-8") as f:
        json.dump([_log_json(l) for l in logs],
                  f, ensure_ascii=False, indent=2)

    row = {"sample_id": sid, "category": category, "part": part,
           "severity": severity, "mode": mode,
           "iterations": len(logs),
           "kept": manifest is not None,
           # v0.4.2 fix: a failed decide() round has NO operator;
           # plain None used to crash "->".join(...) downstream
           # (chair_seat in the v04_vis_v1 run)
           "llm_calls": [l.call.get("operator") or "(failed)"
                         for l in logs],
           "seconds": round(time.time() - t0, 1)}

    if manifest is None:
        # user rule: only gate-passing models are kept. Discarded
        # samples are moved OUT of the dataset root into _discarded/
        # (no bulk rmtree: sandbox/ops safety + the failure evidence
        # stays inspectable for tuning the gates). The CSV row records
        # the discard regardless.
        row["reason"] = "discarded (no iteration passed gates)"
        # render the LAST physics outcome as visual evidence of WHY the
        # gates rejected it (runs before the move; best-effort)
        if render:
            last = next((l for l in reversed(logs)
                         if (l.outcome or {}).get("report", {})
                         .get("settled_glb")), None)
            if last is not None:
                src = last.outcome["report"]["settled_glb"]
                ev = last.outcome["report"]
                try:
                    import shutil as _sh
                    _sh.copy(src, os.path.join(sample_dir,
                                               "anomaly.glb"))
                    from samples.render_views import render_views
                    render_views(os.path.join(sample_dir, "anomaly.glb"),
                                 os.path.join(sample_dir, "renders"),
                                 n_views, blender_bin)
                    row["evidence_rendered"] = True
                except Exception as e:  # noqa: BLE001
                    row["evidence_render_error"] = str(e)[:150]
        try:
            import shutil
            graveyard = os.path.join(out_root, "_discarded")
            os.makedirs(graveyard, exist_ok=True)
            dst = os.path.join(graveyard, sid)
            if os.path.exists(dst):
                shutil.rmtree(dst, ignore_errors=True)
            shutil.move(sample_dir, dst)
        except Exception as e:  # noqa: BLE001
            # even moving failed -- leave it, CSV still marks discarded
            row["discard_move_error"] = str(e)[:120]
        print(f"  [{sid}] DISCARDED after {len(logs)} iterations "
              f"(moved to _discarded/"
              f"{'+evidence' if row.get('evidence_rendered') else ''})")
        return row
    else:
        # final GLB = the accepted iteration's file
        final_it = max((l.iteration for l in logs if l.accepted), default=0)
        final_glb = os.path.join(sample_dir, "anomaly.glb")
        manifest.artifacts = {"glb": final_glb}

        # full physics report of the accepted iteration
        rep = logs[final_it].outcome.get("report", {})
        # physics.json (full report) -- rerun-free: settle already wrote
        # nothing; reconstruct from the report the loop kept
        with open(os.path.join(sample_dir, "physics.json"), "w",
                  encoding="utf-8") as f:
            json.dump(logs[final_it].outcome, f, ensure_ascii=False,
                      indent=2)

        # the SETTLED glb (final poses baked) is the render source: a
        # broken piece frozen mid-air looks like a normal object in
        # renders; the settled state shows the physical consequence
        # (tipped chair lies down, freed piece rests where it fell)
        settled_src = rep.get("settled_glb") or os.path.join(
            sample_dir, f"iter_{final_it}.glb")
        if os.path.exists(settled_src) and not os.path.exists(final_glb):
            import shutil
            shutil.copy(settled_src, final_glb)

        manifest.save(os.path.join(sample_dir, "manifest.json"))
        row["tipped"] = rep.get("tipped")
        row["tilt_deg"] = rep.get("tilt_deg")
        row["piece_fell_mm"] = rep.get("piece_fell_mm")
        row["damage_area_ratio"] = rep.get("damage_area_ratio")
        row["g2_channel"] = rep.get("g2_channel")
        row["severity_measured"] = \
            manifest.physics_report.get("severity_measured")
        if manifest.physics_report.get("downgraded_from"):
            row["downgraded_from"] = \
                manifest.physics_report["downgraded_from"]
            row["reason"] = (f"kept via severity downgrade "
                             f"{row['downgraded_from']} -> "
                             f"{row['severity_measured']} "
                             f"(--allow-downgrade)")
        print(f"  [{sid}] KEPT after {final_it + 1} iterations "
              f"({'->'.join(row['llm_calls'])}) "
              f"tipped={rep.get('tipped')} fell={rep.get('piece_fell_mm')} "
              f"area={rep.get('damage_area_ratio')}")

    # optional render: anomaly RGB+mask AND the normal reference
    if render:
        try:
            from samples.render_views import render_views
            if manifest:
                frags = manifest.records[0].operator_args.get("fragments")
                op = manifest.records[0].operator
                # RGB always shows the SETTLED anomaly (tipped object,
                # fallen pieces at rest). Mask source differs:
                #   fracture -> the anomaly glb itself (fragments exist)
                #   remove   -> the NORMAL glb (the part is gone; the
                #               mask marks "what should be here")
                render_views(os.path.join(sample_dir, "anomaly.glb"),
                             os.path.join(sample_dir, "renders"),
                             n_views, blender_bin, fragments=frags,
                             mask_glb=(normal_glb if op == "remove"
                                       else None))
                row["rendered"] = True
        except Exception as e:  # noqa: BLE001
            row["rendered"] = False
            row["render_error"] = str(e)[:200]
        # normal reference render (plain RGB, no mask pass)
        try:
            from samples.render_views import render_views
            render_views(normal_glb,
                         os.path.join(sample_dir, "renders_normal"),
                         n_views, blender_bin)
        except Exception as e:  # noqa: BLE001
            row["render_normal_error"] = str(e)[:200]

    # ---- vision recheck (soft gate): GLM-4.6V looks at the hero ----
    # render of the SETTLED anomaly and votes on physical plausibility
    # + anomaly visibility. A fail = discarded like any other gate
    # fail (user rule: only physically plausible results are kept).
    if vision and manifest is not None and row.get("rendered"):
        hero = os.path.join(sample_dir, "renders", "view_00.png")
        if os.path.exists(hero):
            try:
                verdict = llm.review_image(hero, {
                    "category": category, "part": part,
                    "operator": manifest.records[0].operator,
                    "severity": severity})
                row["vision"] = verdict
                if not (verdict.get("physically_plausible", True)
                        and verdict.get("anomaly_visible", True)):
                    row["kept"] = False
                    row["reason"] = (f"vision recheck failed: "
                                     f"{verdict.get('reason', '')[:120]}")
                    manifest = None
                    import shutil
                    graveyard = os.path.join(out_root, "_discarded")
                    os.makedirs(graveyard, exist_ok=True)
                    dst = os.path.join(graveyard, sid)
                    if os.path.exists(dst):
                        shutil.rmtree(dst, ignore_errors=True)
                    shutil.move(sample_dir, dst)
                    print(f"  [{sid}] DISCARDED by vision recheck "
                          f"(moved to _discarded/)")
            except Exception as e:  # noqa: BLE001
                # soft gate: infrastructure errors do not kill samples
                row["vision_error"] = str(e)[:200]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--llm", choices=("mock", "real"), default="mock")
    ap.add_argument("--categories", nargs="*",
                    default=["chair", "stool", "table"],
                    help="any of the 10 zoo categories: "
                         + ", ".join(zoo.CATALOG))
    ap.add_argument("--parts", nargs="*", default=[],
                    help="part names, or 'category:part' tokens for "
                         "cross-category batches (default: one demo "
                         "part per category)")
    ap.add_argument("--severity", default="moderate",
                    choices=("mild", "moderate", "severe", "auto"),
                    help="auto = generate the mild/moderate/severe "
                         "family for each target (R5)")
    ap.add_argument("--severe", action="store_true",
                    help=argparse.SUPPRESS)   # legacy alias: --severity severe
    ap.add_argument("--mode", default="structural",
                    help="spec.mode hint (structural default)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--vision", action="store_true",
                    help="GLM-4.6V vision recheck of the hero render "
                         "(needs --render and --llm real)")
    ap.add_argument("--allow-code-edit", action="store_true",
                    help="enable the R6 sandbox: the LLM may propose "
                         "temporary custom operators (AST-whitelisted, "
                         "2s timeout, saved under custom_ops/)")
    ap.add_argument("--allow-downgrade", action="store_true",
                    help="keep G6-only failures by relabeling to the "
                         "measured severity band (default off)")
    ap.add_argument("--debug-prompt", action="store_true",
                    help="dump each round's system/user message to "
                         "prompt_it<N>.json (R1)")
    ap.add_argument("--loop-render", action="store_true",
                    help="render every settled iteration (multi-view RGB "
                         "+ mask) INSIDE the loop and feed the VLM the "
                         "visual evidence each round (with --vision the "
                         "VLM verdict gates acceptance)")
    ap.add_argument("--show-thinking", action="store_true",
                    help="let the LLM reason openly (no thinking-disabled "
                         "hint); saves raw reply + reasoning chain to "
                         "reply_it<N>.json per round (env override: "
                         "ANOMALY_LLM_KEEP_THINKING=1)")
    ap.add_argument("--calibration", default="calibration",
                    help="calibration table dir from scan_extent.py "
                         "(default: ./calibration; empty string "
                         "disables the bridge)")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--out", default="output/m3_loop")
    ap.add_argument("--base-url", default=os.environ.get(
        "ANOMALY_LLM_BASE_URL", "http://172.31.226.66:8001/v1"))
    ap.add_argument("--model", default=os.environ.get(
        "ANOMALY_LLM_MODEL", "glm-4.6v-106b-awq"))
    args = ap.parse_args()

    severity = "severe" if args.severe else args.severity

    if args.llm == "real":
        llm = OpenAICompatLLM(base_url=args.base_url, model=args.model,
                              keep_thinking=bool(args.show_thinking))
        print(f"[demo06] REAL LLM: {args.model} @ {args.base_url}"
              + (" [thinking ENABLED, chain saved to reply_it<N>.json]"
                 if args.show_thinking else ""))
    else:
        llm = MockLLM()
        print("[demo06] MockLLM (offline, deterministic)")
    if args.loop_render:
        print("[demo06] IN-LOOP per-iteration rendering ENABLED "
              "(multi-view + mask fed to the VLM every round)")
    if args.allow_code_edit:
        print("[demo06] code-edit sandbox ENABLED (--allow-code-edit)")
    if args.allow_downgrade:
        print("[demo06] severity downgrade-keep ENABLED")
    if args.calibration and os.path.isdir(args.calibration):
        n = len([f for f in os.listdir(args.calibration)
                 if f.endswith(".json") and f != "index.json"])
        print(f"[demo06] calibration bridge ON: {n} tables in "
              f"{args.calibration}/")
    else:
        print("[demo06] calibration bridge OFF "
              "(no tables; run scripts/scan_extent.py first)")

    # default demo jobs: one interesting part per category
    demo_part = {"chair": "left_back_leg", "table": "tabletop",
                 "stool": "seat", "shelf": "shelf_middle",
                 "wardrobe": "door_left", "bed": "mattress",
                 "desk": "desktop", "cabinet": "door_left",
                 "bench": "bench_top", "nightstand": "drawer_front"}

    # --parts tokens:
    #   "category:part"  -> one explicit job (enables cross-category
    #                       batches, e.g. --parts chair:seat shelf_top)
    #   "part"           -> expanded for EVERY --categories entry
    #   (empty)          -> one demo part per --categories entry
    jobs = []
    for token in args.parts:
        if ":" in token:
            cat, p = token.split(":", 1)
            if cat not in zoo.CATALOG:
                sys.exit(f"unknown category '{cat}' in '{token}'; "
                         f"choices: {zoo.CATALOG}")
            jobs.append((cat, p))
        else:
            for cat in args.categories:
                if cat not in zoo.CATALOG:
                    sys.exit(f"unknown category '{cat}' in '{token}'; "
                             f"choices: {zoo.CATALOG}")
                jobs.append((cat, token))
    if not args.parts:
        for cat in args.categories:
            if cat not in zoo.CATALOG:
                sys.exit(f"unknown category '{cat}'; choices: {zoo.CATALOG}")
            jobs.append((cat, demo_part[cat]))

    print(f"[demo06] {len(jobs)} closed-loop runs "
          f"(severity={severity}, render={'on' if args.render else 'off'})\n")

    rows = []
    for cat, part in jobs:
        try:
            out = run_one(cat, part, severity, args.mode, llm,
                          args.out, args.render, args.views,
                          args.blender, vision=args.vision,
                          allow_code_edit=args.allow_code_edit,
                          allow_downgrade=args.allow_downgrade,
                          debug_prompt=args.debug_prompt,
                          calibration_dir=args.calibration,
                          loop_render=args.loop_render,
                          blender=args.blender)
            if isinstance(out, list):
                # severity=auto family: one row per sub-run
                rows.extend(out)
            else:
                rows.append(out)
        except Exception as e:  # noqa: BLE001
            rows.append({"sample_id": f"{cat}_{part}_{severity}",
                         "category": cat, "part": part, "kept": False,
                         "error": f"{type(e).__name__}: {e}"})
            print(f"  [{cat}/{part}] FAILED: {type(e).__name__}: {e}")

    # summary
    import csv
    fields = ["sample_id", "category", "part", "severity", "mode",
              "iterations", "kept", "llm_calls", "tipped", "tilt_deg",
              "piece_fell_mm", "damage_area_ratio", "g2_channel",
              "severity_measured", "downgraded_from", "rendered",
              "seconds", "reason", "render_error", "error"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "loop_summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    kept = sum(1 for r in rows if r.get("kept"))
    print(f"\n[demo06] kept {kept}/{len(rows)} samples -> {args.out}/")
    for r in rows:
        mark = "OK " if r.get("kept") else "!! "
        extra = ""
        if not r.get("kept"):
            extra = f" -- {r.get('reason') or r.get('error', '')}"
        elif r.get("downgraded_from"):
            extra = (f" -- downgraded {r['downgraded_from']} -> "
                     f"{r.get('severity_measured')}")
        print(f"  {mark}{r['sample_id']}: {r.get('llm_calls')} "
              f"({r.get('seconds', '?')}s){extra}")


if __name__ == "__main__":
    main()
