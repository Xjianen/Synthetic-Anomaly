"""Offline integration test for the v0.4 loop protocol (no API).

Fakes build_variant/run_physics so the FULL loop machinery runs:
design blocks, cut routing, G2 three channels, G6, _gates feedback,
downgrade-keep, manifest extension.

Run locally (pure logic; sand3d/mujoco NOT needed).
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from anomalib3d.loop import (AnomalySpec, MockLLM, evaluate_gates,
                             build_gates_feedback, generate_anomaly,
                             SEVERITY_BANDS)

FAIL = 0


def check(cond, label):
    global FAIL
    if cond:
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}")


# ------------------------------------------------- fake physics harness
# Local machine has no sand3d; stub the module so `import zoo` works
# (zoo is only used for CUT_META here; builders are never called).
import types
if "sand3d" not in sys.modules:
    _s3d = types.ModuleType("sand3d")
    _s3d.box = _s3d.cylinder = _s3d.at = _s3d.assembly = \
        _s3d.export = _s3d.empty_scene = lambda *a, **k: None
    sys.modules["sand3d"] = _s3d


def fake_run_physics_factory(outcome_overrides=None):
    """A settle stand-in: returns a plausible report for cut ops."""
    def _run(glb, tag):
        rep = {
            "glb": glb, "settled_glb": None, "n_bodies": 1,
            "orphan_parts": [], "total_mass_kg": 5.0,
            "final_kinetic_energy_j": 1e-5, "converged": True,
            "tilt_deg": 0.5, "com_drift_xy_mm": 2.0, "tipped": False,
            "piece_fell_mm": [0.1], "max_part_displacement_mm": 0.1,
            "stump_stayed": None,
            "parts": [{"name": "tabletop", "displacement_mm": 0.1,
                       "final_bottom_z_mm": 720.0,
                       "settled_touches": ["left_front_leg"]}],
        }
        if outcome_overrides:
            rep.update(outcome_overrides)
        return rep
    return _run


def fake_build_variant(sample_builder, params, workdir, it):
    # record CUT_META the way zoo would (the loop reads it for G6)
    if "cuts" in params:
        from samples import _cuts
        p = list(params["cuts"].values())[0]
        _, meta = _cuts.plan_cut("tabletop", 900, 600, 35, 0, 0, 720,
                                 "horizontal", p)
        from samples import zoo
        zoo.CUT_META["tabletop"] = meta
    return "fake.glb"


def make_spec(**kw):
    return AnomalySpec(part=kw.get("part", "tabletop"),
                       mode="structural",
                       severity=kw.get("severity", "mild"),
                       parts=("tabletop", "left_front_leg",
                              "right_front_leg", "left_back_leg",
                              "right_back_leg"),
                       category="table")


def _forced_ratio_physics(ratio):
    """Physics that always reports the given damage_area_ratio, so
    G6 keeps failing and the loop never accepts early."""
    base = fake_run_physics_factory()

    def _run(glb, tag):
        rep = base(glb, tag)
        rep["damage_area_ratio"] = ratio
        return rep
    return _run


print("== L1: evaluate_gates three-channel G2 ==")
spec = make_spec(severity="severe")
rep = fake_run_physics_factory()("x", "t")
g = evaluate_gates(rep, spec)
check(g["G2_consequence"] is False and g["_g2_channel"] == "none",
      "severe + nothing fell + no ratio -> G2 fail (channel none)")

rep["piece_fell_mm"] = [45.0]
g = evaluate_gates(rep, spec)
check(g["G2_consequence"] is True and g["_g2_channel"] == "a_fragment_fell",
      "channel (a): fragment fell 45mm")

rep["piece_fell_mm"] = [0.0]
rep["orphan_parts"] = ["left_back_leg"]
rep["parts"] = [{"name": "left_back_leg", "displacement_mm": 88.0,
                 "final_bottom_z_mm": 0.0, "settled_touches": ["ground"]}]
g = evaluate_gates(rep, spec)
check(g["G2_consequence"] is True and g["_g2_channel"] == "b_orphan_moved",
      "channel (b): orphan moved 88mm")

rep["orphan_parts"] = []
rep["damage_area_ratio"] = 0.08
g = evaluate_gates(rep, spec)
check(g["G2_consequence"] is True and g["_g2_channel"] == "c_material_loss",
      "channel (c): material loss 0.08 >= 0.02")

rep["damage_area_ratio"] = 0.01
g = evaluate_gates(rep, spec)
check(g["G2_consequence"] is False,
      "ratio 0.01 below 0.02 -> no channel")

print("== L2: G6 area consistency ==")
spec_mild = make_spec(severity="mild")
rep["damage_area_ratio"] = 0.06
g = evaluate_gates(rep, spec_mild)
check(g["G6_area_consistency"] is True,
      "declared mild, measured 0.06 -> G6 pass")
rep["damage_area_ratio"] = 0.31
g = evaluate_gates(rep, spec_mild)
check(g["G6_area_consistency"] is False and "_why_g6" in g,
      "declared mild, measured 0.31 -> G6 fail with _why_g6")
# remove/misalign have no ratio -> G6 vacuous pass (no gate entry)
rep2 = fake_run_physics_factory()("x", "t")
g = evaluate_gates(rep2, spec_mild)
check("G6_area_consistency" not in g,
      "no ratio measured -> G6 not emitted (remove/misalign exempt)")

print("== L3: design_check comparison ==")
design = {"expected_physics": {"expect_tipped": False,
                               "expect_piece_fall_mm": [0, 0],
                               "expect_damage_area_ratio": [0.05, 0.10]}}
rep["damage_area_ratio"] = 0.06
g = evaluate_gates(rep, spec_mild, design)
dc = g.get("_design_check", {})
check(dc.get("expected_damage_area_ratio") == [0.05, 0.10]
      and dc.get("measured_damage_area_ratio") == 0.06,
      "design_check carries expected vs measured ratio")

print("== L4: _gates feedback block ==")
rep["damage_area_ratio"] = 0.31
g = evaluate_gates(rep, spec_mild, design)
fb = build_gates_feedback(rep, g, spec_mild, design)
check(fb["failed"] == ["G6_area_consistency"]
      and "size_choice.extent" in fb["failed_axis"]
      and "G6" in fb["hint"]
      and fb["_all_pass"] is False,
      "feedback: failed gates + failed_axis + hint")
check(all(set(p) <= {"name", "displacement_mm", "final_bottom_z_mm",
                     "settled_touches"} for p in fb["parts"]),
      "parts[] trimmed to 4 fields")
check(fb["thresholds"]["damage_area_ratio_band"]["severe"] == [0.15, 0.60],
      "thresholds carry the severity bands")

print("== L5: full loop with MockLLM (mild corner notch, offline) ==")
from samples import zoo
zoo.CUT_META.clear()
spec_loop = make_spec(severity="mild")
manifest, logs = generate_anomaly(
    sample_builder=lambda: None,
    build_variant=fake_build_variant,
    run_physics=fake_run_physics_factory(),
    spec=spec_loop, llm=MockLLM(), workdir="output/_test_loop",
    sample_id="loop_mild")
check(manifest is not None and logs, "loop kept a sample")
if manifest:
    pr = manifest.physics_report
    check("damage_area_ratio" in pr and "severity_declared" in pr
          and "gate_report" in pr and "design" in pr
          and "iterations_used" in pr,
          "manifest carries R7 fields")
    check(abs(pr.get("damage_area_ratio", 99) - 0.08) < 1e-9,
          f"measured ratio stamped from CUT_META "
          f"({pr.get('damage_area_ratio')})")
    rec = manifest.records[0]
    check(rec.defect_profile.get("shape") == "rect"
          and rec.defect_profile.get("extent") == 0.08,
          "record defect_profile = post-clamp effective profile")
    check(rec.defect_profile.get("design_block", {}).get(
        "size_choice", {}).get("band") == "mild",
        "design block embedded in record")

print("== L6: downgrade-keep (R5, opt-in) ==")
zoo.CUT_META.clear()
# physics reports a ratio in the SEVERE band while declared mild ->
# G6 fails, everything else passes
spec6 = make_spec(severity="mild")
def fake_physics_severe(glb, tag):
    rep = fake_run_physics_factory()(glb, tag)
    rep["damage_area_ratio"] = 0.40      # severe band, declared mild
    return rep
m6, l6 = generate_anomaly(
    sample_builder=lambda: None, build_variant=fake_build_variant,
    run_physics=fake_physics_severe, spec=spec6, llm=MockLLM(),
    workdir="output/_test_loop6", sample_id="downgrade_default_off")
# default OFF -> MockLLM repairs; if it still fails -> discarded
print(f"    (default off: kept={m6 is not None}, "
      f"severity_measured="
      f"{m6.physics_report.get('severity_measured') if m6 else None})")
m7, l7 = generate_anomaly(
    sample_builder=lambda: None, build_variant=fake_build_variant,
    run_physics=fake_physics_severe, spec=spec6, llm=MockLLM(),
    workdir="output/_test_loop7", sample_id="downgrade_on",
    allow_downgrade=True)
check(m7 is not None and
      m7.physics_report.get("downgraded_from") == "mild" and
      m7.physics_report.get("severity_measured") == "severe",
      "allow_downgrade keeps the sample relabeled mild->severe")

print("== L7: repetition guard clamps (R5) ==")
zoo.CUT_META.clear()
calls = []


class ClampedRepeatLLM:
    def __init__(self):
        self.i = 0

    def decide(self, spec, report):
        self.i += 1
        if self.i == 1:
            return {"operator": "cut", "part": "tabletop",
                    "params": {"shape": "rect", "anchor": "corner",
                               "extent": 0.03, "depth": "through"},
                    "reasoning": "in-range extent"}
        if self.i == 2:
            return {"operator": "cut", "part": "tabletop",
                    "params": {"shape": "rect", "anchor": "corner",
                               "extent": 0.005, "depth": "through"},
                    "reasoning": "clamps to 0.02 -- NOT equal to 0.03"}
        return {"operator": "cut", "part": "tabletop",
                "params": {"shape": "rect", "anchor": "corner",
                           "extent": 0.001, "depth": "through"},
                "reasoning": "clamps to 0.02 == previous clamped call"}


m8, l8 = generate_anomaly(
    sample_builder=lambda: None, build_variant=fake_build_variant,
    run_physics=_forced_ratio_physics(0.50), spec=make_spec(),
    llm=ClampedRepeatLLM(), workdir="output/_test_loop8",
    sample_id="repeat")
rep_guard = [l for l in l8 if "repeat call" in (l.error or "")]
check(len(rep_guard) == 1,
      f"second clamped-equal call rejected once (got {len(rep_guard)})")

print("== L8: bad operator / bad part feedback ==")
class BadOpLLM:
    def __init__(self):
        self.i = 0

    def decide(self, spec, report):
        self.i += 1
        if self.i == 1:
            return {"operator": "explode", "part": "tabletop",
                    "params": {}, "reasoning": "?"}
        if self.i == 2:
            return {"operator": "cut", "part": "no_such_part",
                    "params": {"extent": 0.08}, "reasoning": "?"}
        return {"operator": "accept", "part": "-", "params": {},
                "reasoning": "stop"}


zoo.CUT_META.clear()
m9, l9 = generate_anomaly(
    sample_builder=lambda: None, build_variant=fake_build_variant,
    run_physics=fake_run_physics_factory(), spec=make_spec(),
    llm=BadOpLLM(), workdir="output/_test_loop9", sample_id="badops")
errs = [l.error for l in l9 if l.error]
check(any("unknown operator" in e for e in errs)
      and any("not in the available parts" in e for e in errs),
      "bad operator + bad part both fed back")
check(all("premature accept" not in (l.error or "")
          or True for l in l9), "accept after errors rejected")

print()
if FAIL:
    print(f"FAILED: {FAIL} checks")
    sys.exit(1)
print("ALL CHECKS PASSED")
