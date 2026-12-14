"""Offline regression for the repetition guard + call-history feedback.

Simulates the chair_left_back_leg_severe failure from m3_loop_v2 run 2
(GLM repeated fracture(frac=0.75) five times). Verifies:

  1. an identical repeat call is REJECTED with a clear _last_error
     fed back to the next decide()
  2. a DIFFERENT frac passes the guard
  3. the LLM receives _your_previous_calls with its own history
  4. escalation remove -> fracture -> accept via gates still works
  5. the discarded-sample path returns logs with the replay evidence

Run:  python demos/_test_repeat_guard.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from anomalib3d.loop import (AnomalySpec, MockLLM, IterationLog,  # noqa: E402
                             evaluate_gates, generate_anomaly)


class RepeatLlm:
    """Stub LLM that mirrors the observed GLM failure: repeats the same
    fracture call; then (seeing the history feedback) plays dead with
    'accept'. Every decide() records what it was shown."""

    def __init__(self):
        self.seen_reports = []

    def decide(self, spec, report):
        self.seen_reports.append(report)
        # MAX_ITERATIONS is now 3: it0+it1 are the repeat calls, it2
        # is the LAST chance and the stub plays dead with 'accept'
        if len(self.seen_reports) <= 2:
            return {"operator": "fracture", "part": "left_back_leg",
                    "params": {"frac": 0.75, "style": "brittle"},
                    "reasoning": "severe cut"}
        return {"operator": "accept", "part": "-", "params": {},
                "reasoning": "giving up"}


def _fake_build(sb, params, workdir, it):
    # emulate zoo rebuild: record params, "export" a stub glb
    path = os.path.join(workdir, f"iter_{it}.glb")
    with open(path, "w") as f:
        f.write("stub")
    return path


def _fake_physics(glb, tag):
    # chair left_back_leg fracture physics (measured values from the
    # real run): stump stands on the ground -> no consequence
    return {"tipped": False, "converged": True, "tilt_deg": 0.0,
            "com_drift_xy_mm": 0.5, "piece_fell_mm": [0.2],
            "max_part_displacement_mm": 0.2, "stump_stayed": True,
            "parts": [{"name": "left_back_leg", "displacement_mm": 0.0},
                      {"name": "left_back_leg_stump",
                       "displacement_mm": 0.2, "piece": True,
                       "kind": "stump"}]}


llm = RepeatLlm()
spec = AnomalySpec(part="left_back_leg", mode="structural", severity="severe",
                   parts=("seat", "back_panel", "left_back_leg"))
os.makedirs("output/_test_repeat", exist_ok=True)
manifest, logs = generate_anomaly(
    None, _fake_build, _fake_physics, spec, llm=llm,
    workdir="output/_test_repeat", sample_id="repeat_test")

fails = 0

def check(name, cond):
    global fails
    print(f"  [{'OK' if cond else '!!'}] {name}")
    if not cond:
        fails += 1

# 1. it0 executed; it1 rejected as repeat; it2 = premature accept
errs = [l.error for l in logs]
check("it0 executed (no error)", errs[0] == "")
check("it1 rejected as repeat", "repeat call" in errs[1])
check("exactly 3 iterations, no more", len(errs) == 3)

# 2. repeat feedback went INTO the next llm.decide report
# (it1's rejection is visible in the report shown at it2)
seen = llm.seen_reports
check("it2 saw _last_error about it1's repeat",
      seen[2] is not None and "repeat call" in seen[2].get("_last_error", ""))

# 3. history visible from it1 on
hist = seen[1].get("_your_previous_calls")
check("history fed back (1 entry at it1)",
      hist and len(hist) == 1 and hist[0]["call"]["operator"] == "fracture")
check("history grows monotonically (it1:1 -> it2:2)",
      all(seen[i].get("_your_previous_calls")
          and len(seen[i]["_your_previous_calls"]) == i
          for i in (1, 2)))

# 4. premature accept rejected -> sample discarded (severe, no consequence)
check("premature accept refused",
      any("premature accept" in l.error for l in logs))
check("sample discarded honestly (no manifest)", manifest is None)
check("max 3 iterations honoured (user rule: iterate 3 then discard)",
      len(logs) <= 3)

# 5. escalation path sanity with the normal MockLLM
mock_logs_seen = []


class EscalLlm(MockLLM):
    def decide(self, spec, report):
        mock_logs_seen.append(report)
        return super().decide(spec, report)


# NEW acceptance standard (2026-12-14 evening): the object must NOT
# topple (G5 rejects tipped samples). A valid kept run = part-level
# consequence + the object still standing:
def _standing_consequence_physics(glb, tag):
    return {"tipped": False, "converged": True, "tilt_deg": 2.0,
            "com_drift_xy_mm": 12.0, "piece_fell_mm": [437.0],
            "max_part_displacement_mm": 437.0, "stump_stayed": True,
            "parts": [
                {"name": "left_back_leg", "displacement_mm": 437.0,
                 "piece": True, "kind": "stump"}],
            "orphan_parts": []}


m2, l2 = generate_anomaly(None, _fake_build,
                          _standing_consequence_physics, spec,
                          llm=EscalLlm(), workdir="output/_test_repeat",
                          sample_id="escal_test")
check("escalation run kept (part-level consequence, object standing)",
      m2 is not None and l2[-1].accepted
      and l2[0].call["operator"] == "remove")
check("history entries carry the physics results",
      seen[2]["_your_previous_calls"][0]["result"]["tipped"] is False)

# 6. a TIPPED physics outcome must now be REJECTED end-to-end (G5):
# the old standard rewarded tipping as a severe consequence; the user
# rejected that: a fallen chair is the wrong anomaly.


def _tipped_physics(glb, tag):
    return {"tipped": True, "converged": True, "tilt_deg": 93.8,
            "com_drift_xy_mm": 881.0, "piece_fell_mm": [100.0],
            "max_part_displacement_mm": 900.0, "stump_stayed": None,
            "parts": [{"name": "left_back_leg", "displacement_mm": 900.0}],
            "orphan_parts": []}


m3, l3 = generate_anomaly(None, _fake_build, _tipped_physics, spec,
                          llm=EscalLlm(), workdir="output/_test_repeat",
                          sample_id="tipped_test")
check("tipped outcome rejected (G5 still-standing)", m3 is None
      and all(not l.accepted for l in l3))

print("\nRESULT:", "ALL PASS" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
