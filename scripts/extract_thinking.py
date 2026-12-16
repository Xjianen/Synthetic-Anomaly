#!/usr/bin/env python3
"""extract_thinking.py -- the LLM thinking-chain extractor (v0.4.2).

Answers, per sample per iteration, in ONE readable report:
  * WHAT the model was shown   (prompt_it{N}.json: system hint + spec
    + previous_report with gates feedback -- what the model SAW when
    it decided to repair)
  * WHAT the model said        (reply_it{N}.json: raw content +
    reasoning_content -- the actual thinking chain; --show-thinking
    runs also carry full open reasoning)
  * WHAT the model chose       (iteration_log.json call: operator /
    part / params / design block / reasoning field)
  * WHAT physics said back     (outcome: tipped, tilt, fell, ratio,
    failed gates, vision verdict, error)
  * WHEN it became acceptable  (accepted flag per round)

Works on BOTH:
  * v0.4.2+ runs  -- reply_it{N}.json files exist (raw + thinking)
  * legacy runs   -- prompt_it{N}.json only (v04_vis_v1 era); the
    report then says "raw reply not persisted (pre-v0.4.2 run)" and
    still shows the parsed call + repair chain.

Usage:
  python scripts/extract_thinking.py output/v04_vis_v1
  python scripts/extract_thinking.py output/v04_vis_v1 --out llm_trace.md
  python scripts/extract_thinking.py output/v04_vis_v1 --sample chair_seat_moderate
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# compact single-line params for the "what changed" diff
def _fmt_params(p):
    if not p:
        return "{}"
    return "{" + ", ".join(f"{k}={v!r}" for k, v in sorted(p.items())) + "}"


def _param_diff(old, new):
    """Which params changed between rounds -- direct evidence the model
    repaired its operator call."""
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k, "<absent>"), new.get(k, "<absent>")
        if a != b:
            out.append(f"{k}: {a!r} -> {b!r}")
    return out


def _gates_of(it):
    g = ((it.get("outcome") or {}).get("gates") or {})
    return g.get("failed") or [], g.get("passed") or []


def _measured_of(it):
    rep = (it.get("outcome") or {}).get("report") or {}
    keys = ("tipped", "tilt_deg", "com_drift_xy_mm", "piece_fell_mm",
            "damage_area_ratio", "g2_channel", "severity_measured")
    return {k: rep[k] for k in keys if rep.get(k) is not None}


def _vision_of(it):
    rep = (it.get("outcome") or {}).get("report") or {}
    return rep.get("_vision")


def _design_lines(d):
    if not d:
        return []
    lines = []
    rw = d.get("region_weight") or {}
    if rw:
        lines.append(f"  region_weight: role={rw.get('part_role')!r} "
                     f"load_bearing={rw.get('load_bearing')}")
        why = rw.get("why_this_part")
        if why:
            lines.append(f"    why this part: {why}")
    sc = d.get("size_choice") or {}
    if sc:
        lines.append(f"  size_choice: extent={sc.get('extent')} "
                     f"band={sc.get('band')}")
        r = sc.get("rationale")
        if r:
            lines.append(f"    rationale: {r}")
    sh = d.get("shape_choice") or {}
    if sh:
        lines.append(f"  shape_choice: {sh.get('shape')}/"
                     f"{sh.get('anchor')}/aspect={sh.get('aspect')}")
        r = sh.get("rationale")
        if r:
            lines.append(f"    rationale: {r}")
    st = d.get("strength_choice") or {}
    if st:
        lines.append(f"  strength_choice: depth={st.get('depth')}")
        r = st.get("rationale")
        if r:
            lines.append(f"    rationale: {r}")
    ep = d.get("expected_physics") or {}
    if ep:
        lines.append(f"  expected_physics: {json.dumps(ep, ensure_ascii=False)}")
    fb = d.get("fallback_if_fail")
    if fb:
        lines.append(f"  fallback_if_fail: {fb}")
    return lines


def _iter_block(sdir, it, prev_call):
    """One iteration's markdown block. Reads reply_it{N}.json when
    present (v0.4.2+), else notes the legacy limitation."""
    n = it.get("iteration", "?")
    call = it.get("call") or {}
    failed, passed = _gates_of(it)
    measured = _measured_of(it)
    vision = _vision_of(it)
    L = []
    L.append(f"### iteration {n}  --  "
             + ("**ACCEPTED**" if it.get("accepted")
                else ("(parse/LLM failure)" if not call else "rejected")))
    # ---- raw thinking chain ----
    reply_file = os.path.join(sdir, f"reply_it{n}.json")
    if os.path.exists(reply_file):
        try:
            r = json.load(open(reply_file, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            r = {"error": f"unreadable: {e}"}
        rc = (r.get("reasoning_content") or "").strip()
        raw = (r.get("raw_content") or "").strip()
        if rc:
            L.append(f"- thinking chain (reasoning_content, "
                     f"{len(rc)} chars):")
            L.append("")
            L.append("  ```")
            for ln in rc.splitlines():
                L.append("  " + ln)
            L.append("  ```")
        if raw:
            L.append(f"- raw reply (content, {len(raw)} chars):")
            L.append("")
            L.append("  ```")
            for ln in raw.splitlines():
                L.append("  " + ln)
            L.append("  ```")
        if r.get("error"):
            L.append(f"- ERROR captured with the reply: {r['error']}")
    else:
        # legacy run: maybe embedded by demo06 v0.4.2 writer
        raw = (it.get("llm_raw_reply") or "").strip()
        think = (it.get("llm_thinking") or "").strip()
        if think:
            L.append(f"- thinking chain (from iteration_log, {len(think)} chars):")
            L.append("")
            L.append("  ```")
            for ln in think.splitlines():
                L.append("  " + ln)
            L.append("  ```")
        if raw:
            L.append(f"- raw reply (from iteration_log, {len(raw)} chars):")
            L.append("")
            L.append("  ```")
            for ln in raw.splitlines():
                L.append("  " + ln)
            L.append("  ```")
        if not raw and not think:
            L.append("- raw reply: NOT PERSISTED (run predates v0.4.2; "
                     "rerun with the new demo06 to capture full thinking)")
    # ---- the decision ----
    if call:
        op, part = call.get("operator"), call.get("part")
        params = call.get("params") or {}
        L.append(f"- operator call: `{op}` on `{part}`")
        L.append(f"  params: {_fmt_params(params)}")
        if prev_call is not None and prev_call.get("params"):
            diff = _param_diff(prev_call.get("params") or {}, params)
            if diff:
                L.append(f"  param repair: {'; '.join(diff)}")
            elif prev_call.get("operator") == op \
                    and prev_call.get("part") == part:
                L.append("  param repair: (identical call -- repeat)")
        rs = call.get("reasoning")
        if rs:
            L.append(f"- model's stated reasoning: {rs}")
        d = call.get("design")
        if d:
            L.append("- design block (the four-axis plan):")
            L.extend(_design_lines(d))
    # ---- what physics said ----
    if it.get("error"):
        L.append(f"- loop error: {it['error'][:300]}")
    if measured:
        L.append(f"- measured physics: {json.dumps(measured, ensure_ascii=False)}")
        ratio = measured.get("damage_area_ratio")
        if ratio is not None:
            L.append(f"  (damage_area_ratio {ratio} "
                     f"= {ratio * 100:.0f}% of the part face)")
    if failed or passed:
        L.append(f"- FAILED gates: {failed if failed else '(none)'}")
        L.append(f"  passed: {passed}")
    if vision:
        L.append(f"- VLM visual verdict: {json.dumps(vision, ensure_ascii=False)}")
    # ---- what the model saw as feedback (prompt) ----
    pf = os.path.join(sdir, f"prompt_it{n}.json")
    if os.path.exists(pf):
        L.append(f"- full prompt this round: `prompt_it{n}.json`")
        try:
            p = json.load(open(pf, encoding="utf-8"))
            pr = (p.get("user") or {}).get("previous_report") or {}
            fb = pr.get("_gates") or {}
            if fb.get("failed_axis"):
                L.append(f"  fed-back failed_axis: {fb['failed_axis']}")
            if fb.get("hint"):
                L.append(f"  fed-back hint: {fb['hint']}")
            if fb.get("suggested_next"):
                L.append(f"  fed-back suggested_next: "
                         f"{json.dumps(fb['suggested_next'], ensure_ascii=False)}")
        except Exception:  # noqa: BLE001
            pass
    return "\n".join(L)


def sample_report(sdir):
    """Full thinking-chain report for one sample dir."""
    ilp = os.path.join(sdir, "iteration_log.json")
    if not os.path.exists(ilp):
        return None
    try:
        its = json.load(open(ilp, encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return f"# {os.path.basename(sdir)}\n\n(iteration_log.json unreadable: {e})"
    name = os.path.basename(sdir.rstrip("/\\"))
    acc = [i for i, it in enumerate(its) if it.get("accepted")]
    head = [f"# {name}",
            f"- rounds: {len(its)}",
            (f"- **became acceptable at iteration "
             f"{its[acc[0]].get('iteration')} ({acc[0] + 1}/{len(its)})**"
             if acc else "- **never accepted (DISQUALIFIED)**")]
    # which files carry thinking evidence
    n_reply = len(glob.glob(os.path.join(sdir, "reply_it*.json")))
    n_prompt = len(glob.glob(os.path.join(sdir, "prompt_it*.json")))
    head.append(f"- evidence files: {n_prompt} prompt dumps, "
                f"{n_reply} raw-reply dumps"
                + ("" if n_reply else
                   "  (no raw replies: legacy run, rerun with v0.4.2 "
                   "demo06 / --show-thinking to capture full chains)"))
    L = ["\n".join(head), ""]
    prev = None
    for it in its:
        L.append(_iter_block(sdir, it, prev))
        L.append("")
        if it.get("call"):
            prev = it["call"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(
        description="Extract the LLM thinking chain + operator-call "
                    "evidence from a demo06 output directory")
    ap.add_argument("run_dir", help="output dir of a demo06 run "
                                    "(contains <sample>/iteration_log.json)")
    ap.add_argument("--out", default="",
                    help="also write the report to this markdown file")
    ap.add_argument("--sample", default="",
                    help="restrict to one sample dir name")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        sys.exit(f"not a directory: {run_dir}")

    if args.sample:
        dirs = [os.path.join(run_dir, args.sample)]
    else:
        dirs = sorted(d for d in glob.glob(os.path.join(run_dir, "*"))
                      if os.path.isdir(d))
    reports = []
    for d in dirs:
        r = sample_report(d)
        if r:
            reports.append(r)

    if not reports:
        sys.exit("no iteration_log.json found under "
                 + (dirs[0] if args.sample else run_dir))

    doc = ("# LLM thinking-chain report\n\n"
           f"run: `{run_dir}`\n\n---\n\n"
           + "\n\n---\n\n".join(reports))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(doc)
        print(f"[extract_thinking] wrote {args.out} "
              f"({len(reports)} samples)")

    # console digest: one line per sample
    print(f"\n[extract_thinking] {len(reports)} samples under {run_dir}")
    print(f"{'sample':38s} {'rounds':>6s}  accepted-at  raw-reply?")
    for d in dirs:
        ilp = os.path.join(d, "iteration_log.json")
        if not os.path.exists(ilp):
            continue
        try:
            its = json.load(open(ilp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        acc = next((it.get("iteration") for it in its
                    if it.get("accepted")), "-")
        n_reply = len(glob.glob(os.path.join(d, "reply_it*.json")))
        print(f"{os.path.basename(d):38s} {len(its):>6d}  "
              f"{str(acc):>11s}  "
              f"{'yes' if n_reply else 'NO (legacy run)'}")


if __name__ == "__main__":
    main()
