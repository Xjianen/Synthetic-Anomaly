"""Closed-loop anomaly generation orchestrator (M2).

The loop the user specced:
  normal sample + anomaly spec
      -> LLM picks ONE operator + params (background: taxonomy doc)
      -> operator executes (deterministic rebuild) -> GLB + record
      -> physics validation (MuJoCo settle + multi-layer checks)
      -> structured report -> if out of target range / artifacts:
         LLM ADJUSTS the operator choice or params (never free geometry)
      -> accept and keep the sample when all gates pass
      -> max MAX_ITERATIONS, else discard (logged as failure case)

LLM adapter: OpenAI-compatible ( serving Qwen locally, or DashScope
API). Set ANOMALY_LLM_BASE_URL / ANOMALY_LLM_MODEL or pass explicitly.
A MockLLM is provided so the loop is fully testable WITHOUT any API --
CI and offline development use it.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .records import AnomalyRecord, SampleManifest

MAX_ITERATIONS = 3

SYSTEM_PROMPT = """You are a 3D anomaly synthesis engineer. You control a
library of physics-informed anomaly operators applied to named parts of a
procedural 3D model (sand3d program).

RULES:
1. SINGLE ANOMALY: exactly one operator call, one part, per sample.
2. Reply ONLY with a JSON object, no prose:
   {"operator": "<name>", "part": "<part_name>",
    "params": { "<param>": <value>, ... },
    "reasoning": "<one sentence>"}
3. Operators and parameters:
   remove(part, keep_socket)                     structural.remove
   misalign(part, offset_mm=[x,y,z])             structural.misalign
   fracture(part, at, style, severity)           structural.fracture
   dent(part, at=[x,y], r, depth)                GB/T 4.1.10
   scratch(part, path=[[x,y],...], width, depth)  GB/T 4.1.2
   bump(part, at=[x,y], r, height)               GB/T 4.2.1
   corrode(part, strength, seed)                 GB/T 4.4.3
4. When a physics report is given, ADJUST parameters (or pick a different
   operator) to bring measured values into the target range. The report
   includes the previous call and its measured outcome.
5. Damage should follow the requested severity: mild/moderate/severe map
   to GB/T SIM parameters (depth/height/extent) and, for structural
   damage, to physical consequences (tilt/collapse).
"""


@dataclass
class AnomalySpec:
    """What the user wants: one part, one mode, one severity target."""
    part: str = "auto"                  # part name, or "auto"
    mode: str = "auto"                  # L1/L2 category, or "auto"
    severity: str = "moderate"          # mild|moderate|severe
    notes: str = ""                     # free-form intent

    def prompt_block(self) -> str:
        return (f"TARGET: part={self.part or 'auto'}, mode={self.mode or 'auto'}, "
                f"severity={self.severity}. {self.notes}".strip())


@dataclass
class IterationLog:
    iteration: int = 0
    call: dict = field(default_factory=dict)        # what the LLM chose
    outcome: dict = field(default_factory=dict)     # physics report summary
    accepted: bool = False
    error: str = ""


class MockLLM:
    """Deterministic fake LLM: runs the loop without any API.

    Strategy: pick remove() on a leg at iteration 0; if the physics
    report says the object stands (tipped=False) and severity target is
    'severe', escalate to fracture on the same part; otherwise accept.
    """

    def __init__(self, strategy: str = "remove_then_fracture"):
        self.strategy = strategy
        self._calls = 0

    def decide(self, spec: AnomalySpec,
               report: Optional[dict]) -> dict:
        self._calls += 1
        if self._calls == 1 or report is None:
            return {"operator": "remove", "part": "left_back_leg",
                    "params": {"keep_socket": True},
                    "reasoning": "v0 smoke: remove a rear leg first"}
        tipped = report.get("tipped", False)
        if not tipped and spec.severity == "severe" and self._calls == 2:
            return {"operator": "fracture", "part": "left_back_leg",
                    "params": {"at": "weak_section", "style": "brittle"},
                    "reasoning": "removal did not topple; escalate to fracture"}
        return {"operator": "accept", "part": "-", "params": {},
                "reasoning": "physics in target range"}


class OpenAICompatLLM:
    """/DashScope-style client. Requires ANOMALY_LLM_BASE_URL."""

    def __init__(self, base_url: Optional[str] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None):
        self.base_url = (base_url or os.environ.get("ANOMALY_LLM_BASE_URL", "")
                         ).rstrip("/")
        self.model = model or os.environ.get("ANOMALY_LLM_MODEL",
                                             "Qwen3-Coder-30B-A3B-Instruct")
        self.api_key = api_key or os.environ.get("ANOMALY_LLM_API_KEY", "-")
        if not self.base_url:
            raise RuntimeError("set ANOMALY_LLM_BASE_URL ( serve or API)")

    def decide(self, spec: AnomalySpec, report: Optional[dict]) -> dict:
        import urllib.request
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": json.dumps({
                     "spec": spec.prompt_block(),
                     "previous_report": report,
                 }, ensure_ascii=False)}]
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps({"model": self.model, "messages": msgs,
                             "temperature": 0.2, "max_tokens": 300}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.load(r)
        text = out["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"LLM reply is not JSON: {text[:200]}")
        return json.loads(m.group(0))


# ---------------------------------------------------------------- gates

def evaluate_gates(report: dict, spec: AnomalySpec) -> dict:
    """Turn the physics report into pass/fail + adjust hints.

    v0.2 gates (structural modes):
      G1 converged   : settle ended at rest (kinetic energy -> 0)
      G2 severity    : severe damage on a support part must show physical
                       consequence (tipped or large drift); mild must NOT
      G3 no_artifact : no unexpected penetration blow-up / fly-away
    Surface modes: only G3 + convergence checked in v0.2 (geometry
    measurement gates land with the vision checker in v0.3).
    """
    gates = {}
    sev = spec.severity
    tipped = bool(report.get("tipped"))
    converged = bool(report.get("converged"))
    drift = report.get("com_drift_xy_mm", 0.0)
    mode = (spec.mode or "")

    gates["G1_converged"] = converged

    if mode.startswith("structural"):
        if sev == "severe":
            gates["G2_severity"] = tipped or drift > 120.0
        elif sev == "mild":
            gates["G2_severity"] = not (tipped and drift > 200.0)
        else:  # moderate: toppling allowed either way
            gates["G2_severity"] = True
    else:
        gates["G2_severity"] = True

    parts = report.get("parts", [])
    max_disp = max((p.get("displacement_mm", 0.0) for p in parts), default=0.0)
    gates["G3_no_artifact"] = max_disp < 3000.0 and converged

    gates["_all_pass"] = all(v for k, v in gates.items() if not k.startswith("_"))
    return gates


# ---------------------------------------------------------------- loop

def generate_anomaly(
    sample_builder,            # callable -> fresh sand3d object (normal)
    build_variant,             # callable(rebuild_params) -> edited object
    run_physics,               # callable(glb_path, tag) -> report dict
    spec: AnomalySpec,
    llm=None,
    workdir: str = "output/m2",
    sample_id: str = "",
) -> tuple:
    """Run the closed loop. Returns (SampleManifest|None, [IterationLog]).

    sample_builder/build_variant/run_physics are injected so the loop is
    testable offline (demo05 wires them to demo02/03/04 functions).
    """
    os.makedirs(workdir, exist_ok=True)
    llm = llm or MockLLM()
    sample_id = sample_id or f"smp_{int(time.time())}"
    logs: list[IterationLog] = []

    report = None
    for it in range(MAX_ITERATIONS):
        call = llm.decide(spec, report)
        log = IterationLog(iteration=it, call=call)

        if call.get("operator") == "accept":
            log.accepted = True
            logs.append(log)
            break

        op = call.get("operator")
        part = call.get("part")
        params = call.get("params", {})

        try:
            from . import operators as ops
            fn = getattr(ops, op)
        except AttributeError:
            log.error = f"unknown operator '{op}'"
            logs.append(log)
            continue

        # structural ops: (part:str, **params) -> (rebuild_params, record)
        # surface ops: (part:object, **params) -> (edited_obj, record)
        # v0.2 wiring supports the structural route end-to-end; surface ops
        # need the object resolver (v0.3 with the vision-aware editor).
        try:
            if op in ("remove", "misalign", "fracture", "overtravel"):
                edited_or_params, rec = fn(part, **params)
            else:
                log.error = (f"surface op '{op}' needs the object resolver; "
                             f"structural route only in v0.2 demo")
                logs.append(log)
                continue
        except TypeError as e:
            log.error = f"operator signature mismatch: {e}"
            logs.append(log)
            continue

        # execute the edit via the injected rebuild/apply layer
        try:
            glb = build_variant(sample_builder, edited_or_params or {},
                                workdir, it)
            report = run_physics(glb, f"it{it}")
        except Exception as e:  # noqa: BLE001
            log.error = f"execution failed: {type(e).__name__}: {e}"
            logs.append(log)
            continue

        gates = evaluate_gates(report, spec)
        log.outcome = {"report": {k: report.get(k) for k in
                                  ("tipped", "converged", "tilt_deg",
                                   "com_drift_xy_mm", "max_part_displacement_mm")},
                       "gates": gates}
        log.accepted = bool(gates["_all_pass"])
        logs.append(log)
        if log.accepted:
            break

    # compose the manifest if any iteration passed
    final = next((l for l in reversed(logs) if l.accepted), None)
    if final is None:
        return None, logs

    call = final.call
    from . import operators as ops
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=call.get("part", ""),
        category=f"structural.{call.get('operator')}",  # refined in v0.3
        operator=call.get("operator", ""),
        severity={"mild": 0.3, "moderate": 0.5, "severe": 0.8}.get(
            spec.severity, 0.5),
        physical_intent="settle" if call.get("operator") in
        ("remove", "fracture") else "preserve",
        operator_args=call.get("params", {}),
        measured=final.outcome.get("report", {}),
    )
    rec.status = "passed"
    manifest = SampleManifest(
        sample_id=sample_id, records=[rec],   # exactly ONE: enforced on save
        physics_report=final.outcome.get("report", {}),
        artifacts={"workdir": workdir},
    )
    return manifest, logs
