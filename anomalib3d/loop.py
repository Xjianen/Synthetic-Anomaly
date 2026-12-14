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
3. Operators and parameters (part must be from the parts list you are given):
   remove(part)                                  structural.remove
   misalign(part, offset=[x,y,z] in mm)          structural.misalign
   fracture(part, style="brittle")               structural.fracture
4. "operator": "accept" is ONLY valid when the previous physics report
   already satisfies the target severity. Never accept a report that
   fails the target.
5. When a physics report is given, ADJUST your previous choice (pick a
   different part/operator, or the same with different params) to bring
   the measured values into the target range. Reports contain: tipped,
   tilt_deg, com_drift_xy_mm, converged, piece_fell_mm (how far the freed
   fragment fell), stump_stayed.
   If the report contains "_last_error", your previous call FAILED to
   execute (bad part name / bad params / build error): change the
   operator, part or params -- do not repeat the same call.
6. Severity guidance (structural):
   severe  : damage on a support part SHOULD show physical consequence
             (tipped, or the freed fragment fell / the corner dropped)
   moderate: some consequence, toppling either way
   mild    : the object must stay standing (not tipped)
"""


@dataclass
class AnomalySpec:
    """What the user wants: one part, one mode, one severity target."""
    part: str = "auto"                  # part name, or "auto"
    mode: str = "auto"                  # L1/L2 category, or "auto"
    severity: str = "moderate"          # mild|moderate|severe
    notes: str = ""                     # free-form intent
    parts: tuple = ()                   # available part names (prompt hint)

    def prompt_block(self) -> str:
        parts = ", ".join(self.parts) if self.parts else "(not listed)"
        return (f"TARGET: part={self.part or 'auto'}, mode={self.mode or 'auto'}, "
                f"severity={self.severity}. Available parts: {parts}. "
                f"{self.notes}".strip())


@dataclass
class IterationLog:
    iteration: int = 0
    call: dict = field(default_factory=dict)        # what the LLM chose
    outcome: dict = field(default_factory=dict)     # physics report summary
    accepted: bool = False
    error: str = ""


class MockLLM:
    """Deterministic fake LLM: runs the loop without any API.

    Strategy: respect spec.part; iteration 0 tries remove(); if the
    physics report shows no consequence and the target is severe,
    escalate to fracture with a higher frac; otherwise accept (only
    after the gates actually passed -- the loop enforces that anyway).
    """

    def __init__(self, strategy: str = "remove_then_fracture"):
        self.strategy = strategy
        self._iter = 0          # per-run; reset when report is None

    def decide(self, spec: AnomalySpec,
               report: Optional[dict]) -> dict:
        if report is None:      # a new generate_anomaly run started
            self._iter = 0
        self._iter += 1
        part = spec.part if spec.part and spec.part != "auto" else "left_back_leg"
        if self._iter == 1:
            return {"operator": "remove", "part": part,
                    "params": {"keep_socket": True},
                    "reasoning": "v0 smoke: remove the target part first"}
        tipped = bool(report.get("tipped"))
        fell = max(report.get("piece_fell_mm") or [0.0], default=0.0)
        if not tipped and fell < 20.0 and spec.severity == "severe" \
                and self._iter == 2:
            return {"operator": "fracture", "part": part,
                    "params": {"frac": 0.75, "style": "brittle"},
                    "reasoning": "removal showed no consequence; "
                                 "escalate to a high fracture"}
        return {"operator": "accept", "part": "-", "params": {},
                "reasoning": "physics in target range"}


class OpenAICompatLLM:
    """/-compatible client (OpenAI schema).

    Env: ANOMALY_LLM_BASE_URL (e.g. http://172.31.226.66:8001/v1),
         ANOMALY_LLM_MODEL, ANOMALY_LLM_API_KEY (optional).
    A trailing /v1 in the base URL is normalized (never doubled).
    """

    def __init__(self, base_url: Optional[str] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None):
        raw = (base_url or os.environ.get("ANOMALY_LLM_BASE_URL", "")
               ).rstrip("/")
        self.model = model or os.environ.get("ANOMALY_LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("ANOMALY_LLM_API_KEY", "-")
        if not raw:
            raise RuntimeError("set ANOMALY_LLM_BASE_URL "
                               "(e.g. http://172.31.226.66:8001/v1)")
        # normalize: keep the full URL, drop a duplicate /v1
        if raw.endswith("/v1"):
            self.base_url = raw[:-3]
        else:
            self.base_url = raw
        if not self.model:
            raise RuntimeError("set ANOMALY_LLM_MODEL "
                               "(e.g. glm-4.6v-106b-awq)")

    def decide(self, spec: AnomalySpec, report: Optional[dict]) -> dict:
        import urllib.request
        import urllib.error
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": json.dumps({
                     "spec": spec.prompt_block(),
                     "previous_report": report,
                 }, ensure_ascii=False)}]
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps({"model": self.model, "messages": msgs,
                             "temperature": 0.2, "max_tokens": 400}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"LLM HTTP {e.code}: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"cannot reach LLM at {self.base_url}: {e.reason} "
                f"-- is  serve running with --host 0.0.0.0?") from e
        text = out["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"LLM reply is not JSON: {text[:200]}")
        call = json.loads(m.group(0))
        # normalize common aliases so operator wiring never misses
        p = call.get("params") or {}
        if "offset_mm" in p and "offset" not in p:
            p["offset"] = p.pop("offset_mm")
        call["params"] = p
        return call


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

    # physical consequence for severe structural damage: any of
    # toppled / large drift / a freed fragment actually fell
    piece_fell = [v for v in (report.get("piece_fell_mm") or [])
                  if isinstance(v, (int, float))]
    fragment_consequence = any(v > 20.0 for v in piece_fell)
    stump_freed = any(
        p.get("kind") in ("stump", "piece") and p.get("piece")
        for p in report.get("parts", []))

    if mode.startswith("structural") or mode == "auto":
        if sev == "severe":
            gates["G2_severity"] = (tipped or drift > 120.0
                                    or fragment_consequence)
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
        # the report the LLM sees: physics outcome + last error feedback
        llm_report = dict(report) if report else None
        try:
            call = llm.decide(spec, llm_report)
        except Exception as e:  # noqa: BLE001
            logs.append(IterationLog(iteration=it, call={},
                                     error=f"LLM call failed: {e}"))
            break                                # no point retrying blindly
        log = IterationLog(iteration=it, call=call)

        if call.get("operator") == "accept":
            # ACCEPT HOLE FIX: LLM may only accept when the CURRENT report
            # (from a previous iteration) actually passes the gates.
            if report is not None and evaluate_gates(report, spec)["_all_pass"]:
                log.accepted = True
                logs.append(log)
                break
            log.error = ("premature accept: current physics report does "
                         "not satisfy the target; adjust instead")
            logs.append(log)
            continue

        op = call.get("operator")
        part = call.get("part")
        params = call.get("params", {})
        if spec.parts and part not in spec.parts:
            log.error = (f"part '{part}' not in the available parts "
                         f"{list(spec.parts)}")
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        try:
            from . import operators as ops
            fn = getattr(ops, op)
        except AttributeError:
            log.error = f"unknown operator '{op}'"
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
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
                report = (dict(report) if report else {})
                report["_last_error"] = log.error
                continue
        except TypeError as e:
            log.error = f"operator signature mismatch: {e}"
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        # execute the edit via the injected rebuild/apply layer
        try:
            glb = build_variant(sample_builder, edited_or_params or {},
                                workdir, it)
            report = run_physics(glb, f"it{it}")
        except Exception as e:  # noqa: BLE001
            log.error = f"execution failed: {type(e).__name__}: {e}"
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        gates = evaluate_gates(report, spec)
        # keep the FULL report (parts list, piece_fell_mm, stump_stayed):
        # the manifest fragments and demo06's physics.json read from it
        log.outcome = {"report": report, "gates": gates}
        log.accepted = bool(gates["_all_pass"])
        logs.append(log)
        if log.accepted:
            break

    # compose the manifest if any iteration passed
    final = next((l for l in reversed(logs) if l.accepted), None)
    if final is None:
        return None, logs

    call = final.call
    op = call.get("operator", "")
    part = call.get("part", "")
    params = call.get("params", {})
    # fragment names MEASURED from the accepted physics report (not guessed)
    full_report = final.outcome.get("report", {})
    measured_report = {k: full_report.get(k) for k in
                       ("tipped", "converged", "tilt_deg", "com_drift_xy_mm",
                        "piece_fell_mm", "stump_stayed",
                        "max_part_displacement_mm", "total_mass_kg")}
    frag_rows = [r for r in full_report.get("parts", [])
                 if part and (r.get("name") == part
                              or str(r.get("name", "")).startswith(part + "_"))]
    if frag_rows:
        fragments = [r["name"] for r in frag_rows]
    elif op == "fracture" and part:      # fallback: expected naming
        fragments = [part, f"{part}_stump"]
    else:
        fragments = [part] if part else []
    rec = AnomalyRecord(
        sample_id=sample_id,
        part_name=part,
        category=f"structural.{op}" if op != "accept" else "structural",
        operator=op,
        severity={"mild": 0.3, "moderate": 0.5, "severe": 0.8}.get(
            spec.severity, 0.5),
        extent="whole_part" if op in ("remove", "fracture") else "partial",
        physical_intent="settle" if op in ("remove", "fracture")
                        else "preserve",
        operator_args={**params,
                       "fragments": fragments,
                       "category_hint": spec.mode,
                       "iterations_used": final.iteration + 1},
        measured=measured_report or {},
    )
    rec.status = "passed"
    manifest = SampleManifest(
        sample_id=sample_id, records=[rec],   # exactly ONE: enforced on save
        physics_report=measured_report or {},
        artifacts={"workdir": workdir},
    )
    return manifest, logs
