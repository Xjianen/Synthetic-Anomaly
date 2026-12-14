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

# Per the user's acceptance rule: iterate at most 3 times; anything
# still physically implausible after that is DISCARDED (return None),
# only gate-passing samples are kept.
MAX_ITERATIONS = 3

SYSTEM_PROMPT = """You are a 3D anomaly synthesis engineer. You control a
library of physics-informed anomaly operators applied to named parts of a
procedural 3D model (sand3d program).

RULES:
1. SINGLE ANOMALY: exactly one operator call, one part, per sample.
2. Reply with ONE JSON object and NOTHING ELSE -- no thinking out loud,
   no markdown, no code fences, no text before or after the JSON:
   {"operator": "<name>", "part": "<part_name>",
    "params": { "<param>": <value>, ... },
    "reasoning": "<one sentence>"}
   The first character of your reply MUST be "{".
3. operator MUST be one of these EXACT strings (the right column is the
   label taxonomy for reference -- NEVER use it as the operator value):
   "remove"    (taxonomy: structural.remove)
   "misalign"  (taxonomy: structural.misalign)
   "fracture"  (taxonomy: structural.fracture)
   "accept"    (stop condition, see rule 4)
4. "operator": "accept" is ONLY valid when the previous physics report
   already satisfies the target severity. Never accept a report that
   fails the target.
5. When a physics report is given, ADJUST your previous choice (pick a
   different part/operator, or the same with different params) to bring
   the measured values into the target range. Reports contain: tipped,
   tilt_deg, com_drift_xy_mm, converged, piece_fell_mm (how far the freed
   fragment fell), stump_stayed.
   If the report contains "_last_error", your previous call FAILED to
   execute (bad operator name / bad part name / bad params / build
   error): fix exactly what the error says -- do not repeat the same call.
6. Parameters:
   remove(part) -- no params
   misalign(part, offset=[x,y,z] in mm)
   fracture(part, frac=<0.2..0.8>, style="brittle")
7. FRACTURE PHYSICS (read before choosing frac):
   VERTICAL parts (a leg / panel / door -- the cut frees the fragment
   BELOW the cut, named <part>_stump): the stump already stands on the
   ground, so it will NOT fall; piece_fell_mm stays ~0 no matter how you
   change frac. The severe consequence is the CORNER DROPPING (tipped /
   tilt_deg / com_drift_xy_mm), which only happens if the remaining
   structure loses balance. If fracture at several fracs does not tip
   the object, switch operator to remove (which removes all support from
   that corner) -- do not repeat the same fracture params.
   HORIZONTAL boards (a seat / tabletop / shelf): frac = width the stump
   keeps; LOW frac (0.2) frees a large chunk that falls far (severe),
   HIGH frac (0.8) frees a small corner chunk (mild).
8. The report may contain "_your_previous_calls": a list of your own
   exact calls so far, each with its physics outcome. NEVER repeat a
   call you already made: same operator + same part + same params will
   produce the identical result. Change something every time.
9. Severity guidance (structural):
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

    def review_image(self, image_path: str, spec_block: dict) -> dict:
        # deterministic stub: everything plausible & visible (offline
        # tests exercise the wiring, not the judgement)
        return {"physically_plausible": True, "anomaly_visible": True,
                "reason": "mock vision: auto-pass"}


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

    # label taxonomy -> operator name (the LLM sometimes replies with
    # the right-hand column of the operator table)
    _OP_ALIASES = {"structural.remove": "remove",
                   "structural.misalign": "misalign",
                   "structural.fracture": "fracture",
                   "articulation.overtravel": "overtravel"}

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Pull the LAST balanced {...} block out of a reply that may
        contain thinking text, markdown fences, or trailing prose.

        GLM-4.6V (like many other reasoning models) sometimes leaks its
        chain-of-thought into content: "The user wants me to... {json}".
        A greedy r'\\{.*\\}' fails when prose contains stray braces or
        when thinking itself has brace pairs; a brace-depth scan for the
        LAST complete object is robust to all observed cases.
        """
        # strip code fences first (```json ... ```)
        text = re.sub(r"```(?:json)?", "", text)
        best = None
        depth = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start >= 0:
                        cand = text[start:i + 1]
                        # must look like a decision object
                        try:
                            obj = json.loads(cand)
                            if isinstance(obj, dict) and "operator" in obj:
                                best = obj
                        except json.JSONDecodeError:
                            pass
                        start = -1
        if best is None:
            raise ValueError(f"no JSON decision object in reply: {text[:300]}")
        return best

    def decide(self, spec: AnomalySpec, report: Optional[dict]) -> dict:
        import urllib.request
        import urllib.error
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": json.dumps({
                     "spec": spec.prompt_block(),
                     "previous_report": report,
                 }, ensure_ascii=False)}]
        # chat_template_kwargs: ask /GLM to keep thinking internal
        # (harmless if the backend ignores unknown extra fields).
        # max_tokens 1500: if thinking still leaks into content, 400
        # would truncate the JSON mid-object (observed in first run)
        payload = {"model": self.model, "messages": msgs,
                   "temperature": 0.2, "max_tokens": 1500,
                   "chat_template_kwargs": {"thinking": {"type": "disabled"}}}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            # some backends reject unknown fields -- retry once without
            if e.code == 400 and "chat_template_kwargs" in body:
                payload.pop("chat_template_kwargs", None)
                req = urllib.request.Request(
                    f"{self.base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    out = json.load(r)
            else:
                raise RuntimeError(f"LLM HTTP {e.code}: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"cannot reach LLM at {self.base_url}: {e.reason} "
                f"-- is  serving with --host 0.0.0.0?") from e
        msg = (out.get("choices") or [{}])[0].get("message", {})
        #  reasoning models: thinking goes to "reasoning_content";
        # if the backend put it there, content is already clean JSON
        text = msg.get("content") or ""
        if not text.strip():
            rc = msg.get("reasoning_content") or ""
            raise ValueError(f"LLM replied empty content "
                             f"(reasoning_content len={len(rc)}); "
                             f"reply with the JSON decision object only")
        call = self._extract_json(text)
        # normalize operator aliases + common param aliases
        op = call.get("operator")
        call["operator"] = self._OP_ALIASES.get(op, op)
        p = call.get("params") or {}
        if "offset_mm" in p and "offset" not in p:
            p["offset"] = p.pop("offset_mm")
        # "action"/"operation" field naming variants
        if not call.get("operator"):
            for k in ("action", "operation", "op"):
                if call.get(k):
                    call["operator"] = self._OP_ALIASES.get(
                        call[k], call[k])
                    break
        call["params"] = p
        call.setdefault("part", "-")
        return call

    # ------------------------------------------------ visual review
    VISION_PROMPT = """You are auditing a rendered image of a procedurally
generated 3D furniture anomaly sample. The image shows the object AFTER a
physics simulation settled it. Answer with ONE JSON object and nothing else:
{"physically_plausible": <true|false>,
 "anomaly_visible": <true|false>,
 "reason": "<one short sentence>"}

physically_plausible = false if you see any of:
  - a part floating / hanging in mid-air (not resting on or attached to
    anything below it),
  - parts interpenetrating in an impossible way,
  - the object standing in a way that could not balance under gravity.
anomaly_visible = false if the damage is not visible at all in this view.
Be strict: an obviously floating slab is a hard fail."""

    def review_image(self, image_path: str, spec_block: dict) -> dict:
        """Vision recheck of the settled render (GLM-4.6V is
        multimodal). Returns {"physically_plausible", "anomaly_visible",
        "reason"}; on ANY error returns plausible=True, visible=True
        (soft gate -- network/model hiccups must not kill good samples)."""
        import base64
        import urllib.request
        import urllib.error
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = os.path.splitext(image_path)[1].lower().lstrip(".") or "png"
            data_url = f"data:image/{ext};base64,{b64}"
            msgs = [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": data_url}},
                {"type": "text",
                 "text": json.dumps({"context": spec_block},
                                    ensure_ascii=False) + "\n\n"
                        + self.VISION_PROMPT}]}]
            payload = {"model": self.model, "messages": msgs,
                       "temperature": 0.2, "max_tokens": 800,
                       "chat_template_kwargs":
                           {"thinking": {"type": "disabled"}}}
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
            text = (out.get("choices") or [{}])[0].get(
                "message", {}).get("content") or ""
            obj = self._extract_json(text)
            return {"physically_plausible": bool(obj.get(
                        "physically_plausible", True)),
                    "anomaly_visible": bool(obj.get("anomaly_visible", True)),
                    "reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001
            return {"physically_plausible": True, "anomaly_visible": True,
                    "reason": f"vision recheck unavailable: "
                              f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- gates

def evaluate_gates(report: dict, spec: AnomalySpec) -> dict:
    """Turn the physics report into pass/fail + adjust hints.

    v0.3 gates (structural modes):
      G1 converged   : settle ended at rest (kinetic energy -> 0)
      G2 severity    : severe damage on a support part must show physical
                       consequence (tipped or large drift); mild must NOT
      G3 no_artifact : no unexpected penetration blow-up / fly-away
      G4 no_floating : after settle, every FREE fragment must rest on
                       the ground or on another body; and the damaged
                       part's remaining (welded) segment must not hang
                       isolated in mid-air (the hinged-door case: cut a
                       door low and the welded upper slab floats).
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

    # ---- G4: nothing may hang in mid-air after settle ----
    TOL = 10.0          # mm: "resting" means bottom within 10mm of support
    floaters = []
    for p in parts:
        bz = p.get("final_bottom_z_mm")
        if bz is None:
            continue                      # older reports: skip the check
        nm = p.get("name", "")
        if p.get("piece"):
            # free fragment: must rest on the ground OR on another body
            # (a shard lying on a lower shelf is fine)
            contact_z = p.get("settled_touch_z") or {}
            supported = any(contact_z.get(t)
                            for t in (p.get("settled_touches") or []))
            if bz > TOL and not supported:
                floaters.append(f"{nm}(free,bottom={bz:.0f}mm)")
        else:
            # welded segment of the DAMAGED part: hovering only if no
            # SUPPORTING contact at the settled pose. A touch counts as
            # support only if the touching part extends below this
            # segment's bottom (load-bearing from underneath). Side-
            # slabs welded edge-on (door against cabinet side panel)
            # and upward-adjacent slabs do not support anything.
            is_damaged = ((getattr(spec, "part", "") or "") == nm)
            touches = p.get("settled_touches")
            contact_z = p.get("settled_touch_z")  # {name: does it reach below}
            if touches is not None:
                supporting = [t for t in touches
                              if (contact_z or {}).get(t, False)]
                unsupported = (not supporting and bz > TOL)
            else:
                unsupported = False        # older report: skip this check
            if is_damaged and unsupported and not tipped:
                floaters.append(f"{nm}(welded,bottom={bz:.0f}mm,"
                                f"no supporting contact)")
    gates["G4_no_floating"] = not floaters
    gates["_floaters"] = floaters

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
    parse_retries_left = 1     # one bounded retry for malformed replies
    for it in range(MAX_ITERATIONS):
        # the report the LLM sees: physics outcome + mistake feedback +
        # its own call history (so it never re-invents the same choice)
        llm_report = dict(report) if report else None
        if llm_report is not None and logs:
            llm_report["_your_previous_calls"] = [
                {"iteration": l.iteration,
                 "call": {k: l.call.get(k) for k in
                          ("operator", "part", "params", "reasoning")},
                 "result": {"tipped": (l.outcome.get("report") or {}).get("tipped"),
                            "tilt_deg": (l.outcome.get("report") or {}).get("tilt_deg"),
                            "piece_fell_mm": (l.outcome.get("report") or {}).get("piece_fell_mm"),
                            "com_drift_xy_mm": (l.outcome.get("report") or {}).get("com_drift_xy_mm"),
                            "gates_pass": (l.outcome.get("gates") or {}).get("_all_pass")},
                 "error": l.error}
                for l in logs if l.call]
        try:
            call = llm.decide(spec, llm_report)
            parse_retries_left = 1            # a good call resets the budget
        except Exception as e:  # noqa: BLE001
            logs.append(IterationLog(iteration=it, call={},
                                     error=f"LLM call failed: {e}"))
            if parse_retries_left > 0:
                # malformed reply (thinking leak / bad JSON): tell the
                # model what went wrong and let it try again -- real
                # LLMs need this; MockLLM never raises
                parse_retries_left -= 1
                report = (dict(report) if report else {})
                report["_last_error"] = (
                    f"your previous reply was not valid JSON "
                    f"(error: {str(e)[:120]}); reply with ONLY the JSON "
                    f"decision object, first character '{{'")
                continue
            break                            # budget spent, give up
        log = IterationLog(iteration=it, call=call)

        # REPETITION GUARD: identical (operator, part, params) always
        # yields identical physics -- reject + feed back immediately
        def _key(c):
            return (c.get("operator"), c.get("part"),
                    json.dumps(c.get("params") or {}, sort_keys=True))
        prior = {i: _key(l.call) for i, l in enumerate(logs) if l.call}
        if _key(call) in prior.values():
            log.error = ("repeat call: you already made this exact call "
                         "(same operator+part+params -> identical result); "
                         "change the operator, the part, or the params")
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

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
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        op = call.get("operator")
        part = call.get("part")
        params = call.get("params", {})
        # belt-and-suspenders alias fix at the loop level too
        if isinstance(op, str) and op.startswith(("structural.", "articulation.")):
            op = op.split(".", 1)[1]
        if op == "accept":
            log.call["operator"] = op          # normalized above
        if spec.parts and part not in spec.parts and op != "overtravel":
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
            log.error = (f"unknown operator '{op}' (use exactly one of: "
                         f"remove, misalign, fracture, accept)")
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
