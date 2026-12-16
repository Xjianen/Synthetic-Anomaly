"""Offline regression for the real-LLM parser fix (2026-12-14 incident).

Covers the three failure modes seen in the first real run against
GLM-4.6V-106B-AWQ (output/m3_loop server run), plus mock-path sanity:

  1. operator alias: "structural.fracture" -> "fracture"
     (chair/wardrobe iteration-0 discard cause)
  2. thinking leak: reply starts with "The user wants me to..." and the
     JSON sits inside/after the prose, possibly with quotes/markdown
     (stool/shelf iteration-0 discard cause)
  3. fenced JSON: ```json {...} ``` blocks
  4. last-object-wins: thinking contains stray brace pairs before the
     real decision object

Run:  python demos/_test_llm_parsing.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from anomalib3d.loop import OpenAICompatLLM, MockLLM, AnomalySpec  # noqa: E402

EX = OpenAICompatLLM(base_url="http://offline.local/v1", model="stub")

CASES = [
    ("clean json",
     '{"operator": "fracture", "part": "door_left", '
     '"params": {"frac": 0.75}, "reasoning": "severe cut"}',
     "fracture"),
    ("alias structural.fracture",
     '{"operator": "structural.fracture", "part": "left_back_leg", '
     '"params": {"style": "brittle", "frac": 0.75}, '
     '"reasoning": "severe fracture"}',
     "fracture"),
    ("alias structural.remove",
     '{"operator": "structural.remove", "part": "seat", '
     '"params": {}, "reasoning": "remove the seat"}',
     "remove"),
    ("thinking leak then json",
     'The user wants me to generate a JSON object describing a single '
     'anomaly to apply to a 3D model. The target is a severe structural '
     'anomaly on the seat part. First, I need to pick an operator.\n'
     '{"operator": "fracture", "part": "seat", "params": {"frac": 0.25}, '
     '"reasoning": "low kept width = severe"}',
     "fracture"),
    ("markdown fence",
     '```json\n{"operator": "remove", "part": "shelf_middle", '
     '"params": {}, "reasoning": "remove a supported board"}\n```',
     "remove"),
    ("thinking with stray braces before the real object",
     'Thinking... options are {remove, fracture} and {misalign}? '
     'I will fracture instead because {reasons}. '
     '{"operator": "misalign", "part": "plinth", '
     '"params": {"offset": [10, 0, 40]}, "reasoning": "shift the plinth"}',
     "misalign"),
    ("offset_mm alias",
     '{"operator": "misalign", "part": "door_right", '
     '"params": {"offset_mm": [5, 5, 30]}, "reasoning": "mm suffix"}',
     "misalign"),
]

fails = 0
for name, text, want_op in CASES:
    try:
        call = EX._extract_json(text)
        op = call["operator"]
        op = EX._OP_ALIASES.get(op, op)
        p = call.get("params") or {}
        if "offset_mm" in p and "offset" not in p:
            got = ("misalign", p["offset_mm"])
        else:
            got = (op, p)
        ok = op == want_op
        print(f"  [{'OK' if ok else '!!'}] {name}: operator={op} params={p}")
        if not ok:
            fails += 1
    except Exception as e:  # noqa: BLE001
        print(f"  [!!] {name}: parse FAILED: {e}")
        fails += 1

# negative: pure prose with no decision object must raise
try:
    EX._extract_json("no json here at all, just thinking out loud")
    print("  [!!] no-json reply did NOT raise")
    fails += 1
except ValueError:
    print("  [OK ] no-json reply raises ValueError")

# mock path still sane (v0.4: cut-first protocol with design blocks)
mock = MockLLM()
spec = AnomalySpec(part="door_left", severity="severe",
                   parts=("body_left", "door_left"))
c1 = mock.decide(spec, None)
c2 = mock.decide(spec, {"_gates": {"failed_axis":
                                   ["size_choice.extent"]}})
assert c1["operator"] == "cut" and c1["part"] == "door_left", c1
assert "design" in c1 and "expected_physics" in c1["design"], c1
assert c2["operator"] == "cut" and c2["params"]["extent"] == 0.25, c2
print("  [OK ] MockLLM v0.4: cut + design block + failed_axis repair")

print("\nRESULT:", "ALL PASS" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
