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

# v0.4 (R0): the four design axes. Replaces the frac-only protocol.
SYSTEM_PROMPT = """You are an anomaly-design agent for a physics-grounded 3D defect generator.

HARD RULES:
1. One sample = one part x one defect x one severity. Never combine anomalies.
2. Output exactly ONE JSON object. No markdown. No prose outside JSON.
   The first character of your reply MUST be "{".
3. Valid operators: cut, fracture, remove, misalign, accept
   (plus "custom:<name>" ONLY if the system message lists saved custom ops).
4. accept is legal only if the latest _gates._all_pass is true.
5. Never optimize for tipping. The whole object must remain standing and recognizable. Tipping is always rejected by G5.
6. Use _your_previous_calls and _gates; never repeat the same (operator, part, clamped params).
7. Geometry is procedural. Do not ask for meshes, textures, CSG, or external assets.
8. New welded fragments keep the name family <part>__fNN. Only _stump/_piece are free bodies.
9. Every decision must include a compact "design" block with structured rationale;
   no long chain-of-thought. "reasoning" is one short sentence.
10. If the report contains "_last_error", your previous call FAILED to execute:
    fix exactly what the error says.

DESIGN AXES:
A. region_weight: choose the part by consequence potential (can damage
   produce a part-level consequence?), load-bearing risk (legs/main
   supports are high-risk for G5 tipping; doors/panels/back boards are
   safe), visual saliency (defect visible in hero render), label purity
   (still recognizable as the original part's defect).
B. size_choice: extent = defect area / part face area, in [0.02, 0.60].
   severity bands on the measured damage_area_ratio:
     mild     [0.00, 0.10]
     moderate [0.05, 0.30]
     severe   [0.15, 0.60]
   Severe is NOT equal to large area: a small but exaggerated defect can be severe.
C. shape_choice: shape rect | disc | ring | strip | irregular;
   anchor corner | edge | center | random; aspect (length/width, strips use >3).
   Center holes prefer disc/ring (no falling islands); corner/edge notches prefer rect.
D. strength_choice: depth through | partial. Use material loss (G2 channel c)
   when nothing should fall. fracture/remove are for part-level consequence (channels a/b).

OPERATOR PARAMS:
  remove(part)                          -- omit the whole part
  misalign(part, offset=[x,y,z] mm)     -- rigid displacement
  fracture(part, frac=<0.2..0.8>)       -- legacy stump/piece split
  cut(part, shape, anchor, extent, aspect, depth, seed)
      shape   rect | disc | ring | strip | irregular
      anchor  corner | edge | center | random
      extent  0.02..0.60 (defect area / part face area)
      aspect  length/width (default 1.0)
      depth   through (hole) | partial (half-thickness)
      seed    int, deterministic (irregular edges / random anchors)

FAILURE-DRIVEN REPAIR (from _gates.failed_axis):
- region_weight.load_bearing: move the defect to a non-load-bearing part
  or reduce support disruption; do NOT chase G5 by shrinking the cut.
- size_choice.extent: change extent first; keep shape/anchor unless
  G4/visibility also failed. Align the declared severity with the
  measured damage_area_ratio (G6). Do not fix G6 by changing the seed alone.
- shape_choice.anchor: move the anchor toward a supported edge/corner
  or a visible region; avoid creating unsupported floating islands.
- strength_choice.depth: switch through/partial only when the mask
  boundary or the material-loss channel requires it.
- G6_area_consistency: your declared severity band and the measured
  damage_area_ratio disagree. Adjust extent, or pick the target band.
- G2_consequence: severe needs a real part-level consequence:
  (a) a fragment falls >20mm, (b) a disconnected part moves >20mm, or
  (c) readable material loss with damage_area_ratio >= 0.02 (then do
  NOT claim anything fell). Try a different shape/anchor/depth or part.

DESIGN BLOCK (required in every decide):
{"operator":"...", "part":"...", "params":{...},
 "design": {
   "target_consequence": "local_material_loss_visible_but_no_tip",
   "region_weight": {"part_role":"...", "why_this_part":"...", "load_bearing":false},
   "size_choice":   {"extent":0.08, "band":"mild", "rationale":"..."},
   "shape_choice":  {"shape":"rect", "anchor":"corner", "aspect":1.0, "rationale":"..."},
   "strength_choice":{"depth":"through", "rationale":"..."},
   "expected_physics": {"expect_tipped":false, "expect_piece_fall_mm":[0],
                         "expect_damage_area_ratio":[0.06,0.10]},
   "fallback_if_fail":"If G6, adjust extent first; if G4, move anchor; never chase tipping."
 },
 "reasoning":"one sentence"}

The design block fields are one short sentence each. expected_physics
is a TESTABLE hypothesis -- the next round's _gates.design_check holds
you to it. fallback_if_fail must name gates and design axes, never "retry".
"""


@dataclass
class AnomalySpec:
    """What the user wants: one part, one mode, one severity target."""
    part: str = "auto"                  # part name, or "auto"
    mode: str = "auto"                  # L1/L2 category, or "auto"
    severity: str = "moderate"          # mild|moderate|severe
    notes: str = ""                     # free-form intent
    parts: tuple = ()                   # available part names (prompt hint)
    category: str = ""                  # zoo category (v0.4: sandbox ctx)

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
    # v0.4.2: FULL raw model reply + thinking chain, for offline study
    # of HOW the model reasons (raw_content = exact HTTP reply body's
    # message.content; llm_thinking = reasoning_content if the backend
    # separates it). Empty for MockLLM and for pre-0.4.2 runs.
    llm_raw_reply: str = ""
    llm_thinking: str = ""


class MockLLM:
    """Deterministic fake LLM: runs the loop without any API.

    v0.4 strategy (design-axis protocol):
      iteration 1: cut() with a mild-band corner notch on the target
        part (or a door/panel if the target is a leg -- legs are
        load-bearing, region-weight axis says avoid).
      iteration 2: if the gates failed, repair per failed_axis: G6 ->
        adjust extent toward the declared band; G2(severe) -> bigger
        extent or through depth; G5/G4 -> different part.
      else: accept (the loop still verifies gates before honouring).
    Emits a full design block so the manifest path is exercised
    end-to-end offline.
    """

    def __init__(self, strategy: str = "cut_then_repair"):
        self.strategy = strategy
        self._iter = 0          # per-run; reset when report is None

    def _design(self, part, params, exp_ratio, expect_fall):
        return {
            "target_consequence":
                "local_material_loss_visible_but_no_tip",
            "region_weight": {
                "part_role": "panel_or_board",
                "why_this_part": "mock: target part from spec",
                "load_bearing": False},
            "size_choice": {
                "extent": params.get("extent", 0.08),
                "band": "mild",
                "rationale": "mock mild-band notch"},
            "shape_choice": {
                "shape": params.get("shape", "rect"),
                "anchor": params.get("anchor", "corner"),
                "aspect": params.get("aspect", 1.0),
                "rationale": "mock corner notch"},
            "strength_choice": {
                "depth": params.get("depth", "through"),
                "rationale": "mock clean mask boundary"},
            "expected_physics": {
                "expect_tipped": False,
                "expect_piece_fall_mm": [0, 0],
                "expect_damage_area_ratio": exp_ratio},
            "fallback_if_fail":
                "If G6, adjust extent; if G4, move anchor; never chase tipping.",
        }

    def decide(self, spec: AnomalySpec,
               report: Optional[dict]) -> dict:
        if report is None:      # a new generate_anomaly run started
            self._iter = 0
        self._iter += 1
        part = spec.part if spec.part and spec.part != "auto" \
            else "left_back_leg"
        if self._iter == 1:
            params = {"shape": "rect", "anchor": "corner",
                      "extent": 0.08, "aspect": 1.0,
                      "depth": "through", "seed": 12345}
            return {"operator": "cut", "part": part, "params": params,
                    "design": self._design(part, params, [0.05, 0.10],
                                           [0, 0]),
                    "reasoning": "mock: small corner notch, mild band"}
        # ---- repair round: read _gates.failed_axis (v0.4 protocol) ----
        gates = (report or {}).get("_gates") or {}
        failed_axis = gates.get("failed_axis") or []
        params = {"shape": "rect", "anchor": "edge",
                  "extent": 0.15, "aspect": 1.0,
                  "depth": "through", "seed": 54321}
        if "size_choice.extent" in failed_axis:
            # G6 mismatch: move extent into the declared band
            if spec.severity == "severe":
                params["extent"] = 0.25
            elif spec.severity == "mild":
                params["extent"] = 0.06
            else:
                params["extent"] = 0.15
        if "strength_choice.depth" in failed_axis:
            params["depth"] = "through"
        if "shape_choice.anchor" in failed_axis:
            params["anchor"] = "edge"
        if "region_weight.load_bearing" in failed_axis:
            # pick a non-load-bearing part from the vocabulary
            for cand in (spec.parts or ()):
                if "leg" not in cand and "panel" not in cand:
                    continue
                if "leg" not in cand:
                    part = cand
                    break
        return {"operator": "cut", "part": part, "params": params,
                "design": self._design(part, params, [0.10, 0.30],
                                       [0, 0]),
                "reasoning": "mock: repair per failed_axis"}

    def review_image(self, image_path: str, spec_block: dict) -> dict:
        # deterministic stub: everything plausible & visible (offline
        # tests exercise the wiring, not the judgement)
        return {"physically_plausible": True, "anomaly_visible": True,
                "reason": "mock vision: auto-pass"}

    def review_images(self, rgb_paths: list, mask_paths: list,
                      spec_block: dict) -> dict:
        # multi-view stub: same auto-pass, notes how many views it got
        return {"physically_plausible": True, "anomaly_visible": True,
                "mask_matches_defect": None,
                "reason": f"mock vision: auto-pass "
                          f"({len(rgb_paths)} rgb + {len(mask_paths)} masks)"}


class OpenAICompatLLM:
    """/-compatible client (OpenAI schema).

    Env: ANOMALY_LLM_BASE_URL (e.g. http://172.31.226.66:8001/v1),
         ANOMALY_LLM_MODEL, ANOMALY_LLM_API_KEY (optional).
    A trailing /v1 in the base URL is normalized (never doubled).
    """

    def __init__(self, base_url: Optional[str] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None,
                 keep_thinking: Optional[bool] = None):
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
        # v0.4.3: the served-model NAME is server-owned state -- 
        # restarts with/without --served-model-name change it (observed
        # 2026-12-18: server now serves "/data/xiangjianen/
        # GLM-4.6V-AWQ-4bit", the client asked for
        # "GLM-4.6V-AWQ-4bit" ->  404 "The model does not exist"
        # on every call). Probe /v1/models and self-heal:
        #   * exact match        -> keep the requested name
        #   * no match, 1 model -> adopt the served id, warn loudly
        #   * no match, several -> keep requested, warn (do not guess)
        self._probe_and_align_model()
        # keep_thinking: let GLM-4.6V reason openly instead of disabling
        # its thinking. The raw reply + reasoning_content are saved to
        # reply_it{N}.json so the thinking chain can be studied offline.
        # env override: ANOMALY_LLM_KEEP_THINKING=1
        if keep_thinking is None:
            keep_thinking = os.environ.get(
                "ANOMALY_LLM_KEEP_THINKING", "").strip() in ("1", "true", "yes")
        self.keep_thinking = bool(keep_thinking)
        # per-decide() snapshot of the last raw exchange
        self.last_reply: Optional[dict] = None

    def _probe_and_align_model(self):
        """GET /v1/models at startup; fix the model name if the server
        serves a different id ( often serves the WEIGHT PATH, e.g.
        "/data/xiangjianen/GLM-4.6V-AWQ-4bit", unless started with
        --served-model-name). Soft-fail: unreachable server keeps the
        requested name (the later POST will surface the real error)."""
        import urllib.request
        import urllib.error
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/models",
                headers={"Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                out = json.load(r)
        except Exception as e:  # noqa: BLE001
            print(f"[llm] model probe skipped ({type(e).__name__}: "
                  f"{e}); keeping requested name '{self.model}'")
            return
        served = [m.get("id") for m in (out.get("data") or [])
                  if m.get("id")]
        if not served:
            print(f"[llm] /v1/models returned no ids; keeping "
                  f"requested name '{self.model}'")
            return
        if self.model in served:
            return                      # exact match, nothing to do
        if len(served) == 1:
            print(f"[llm] WARNING: requested model '{self.model}' is not "
                  f"served. The server has '{served[0]}' -> switching "
                  f"(restart  with --served-model-name to pin the "
                  f"name, or set ANOMALY_LLM_MODEL).")
            self.model = served[0]
        else:
            print(f"[llm] WARNING: requested model '{self.model}' is not "
                  f"in the served list {served}; keeping the requested "
                  f"name (cannot auto-pick among several).")

    def _post_chat(self, payload: dict, timeout: int = 180) -> dict:
        """POST /v1/chat/completions with SHARED 400-repair handling.

        Root-cause note (v0.4.1 server run): the text decide() path
        worked while BOTH vision paths failed 100% with
        "HTTP Error 400: Bad Request". The only difference: decide()
        silently retried without chat_template_kwargs on 400, the
        vision paths had no retry. That asymmetry -- not payload size
        (10 imgs x 512px = ~1MB base64, well within limits) -- is the
        prime suspect, so the repair is centralized here for ALL paths.
        On any OTHER 400 the response BODY is now embedded in the
        raised error (previously discarded, which hid the actual
        server-side reason from every log line).
        """
        import urllib.request
        import urllib.error
        for attempt in (1, 2):
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                # first-attempt 400: retry once WITHOUT the optional
                # chat_template_kwargs hint -- some backends reject the
                # field outright (pydantic strict schemas, older vLLM).
                if attempt == 1 and e.code == 400 \
                        and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    continue
                raise RuntimeError(
                    f"LLM HTTP {e.code}: {body}") from e
        raise RuntimeError("_post_chat: unreachable")

    # label taxonomy -> operator name (the LLM sometimes replies with
    # the right-hand column of the operator table)
    _OP_ALIASES = {"structural.remove": "remove",
                   "structural.misalign": "misalign",
                   "structural.fracture": "fracture",
                   "articulation.overtravel": "overtravel"}

    @staticmethod
    def _extract_json(text: str, require: str = "operator") -> dict:
        """Pull the LAST balanced {...} block out of a reply that may
        contain thinking text, markdown fences, or trailing prose.

        GLM-4.6V (like many other reasoning models) sometimes leaks its
        chain-of-thought into content: "The user wants me to... {json}".
        A greedy r'\\{.*\\}' fails when prose contains stray braces or
        when thinking itself has brace pairs; a brace-depth scan for the
        LAST complete object is robust to all observed cases.

        require: the key that identifies a VALID decision object --
        "operator" for decide(), "physically_plausible" for the vision
        verdicts (a vision reply never has "operator"; before v0.4.2
        this mismatch made every successful vision HTTP call die in
        parsing with "no JSON decision object").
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
                            if isinstance(obj, dict) and require in obj:
                                best = obj
                        except json.JSONDecodeError:
                            pass
                        start = -1
        if best is None:
            raise ValueError(f"no JSON object with '{require}' in reply: "
                             f"{text[:300]}")
        return best

    def decide(self, spec: AnomalySpec, report: Optional[dict]) -> dict:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": json.dumps({
                     "spec": spec.prompt_block(),
                     "previous_report": report,
                 }, ensure_ascii=False)}]
        payload = {"model": self.model, "messages": msgs,
                   "temperature": 0.2, "max_tokens": 1500}
        if not self.keep_thinking:
            # chat_template_kwargs: ask GLM to keep thinking internal
            # (harmless if the backend ignores unknown extra fields;
            # _post_chat strips it and retries if it is REJECTED).
            # With keep_thinking=True we omit it entirely and let the
            # model reason openly; the thinking chain is saved to
            # reply_it{N}.json for offline study.
            payload["chat_template_kwargs"] = {"thinking": {"type": "disabled"}}
        # max_tokens 1500: if thinking still leaks into content, the
        # JSON can get truncated mid-object (observed: chair it1 in
        # the v04_vis_v1 run). The finish_reason=="length" retry below
        # re-asks once with a bigger budget before giving up.
        self.last_reply = None
        out = self._post_chat(payload)
        msg = (out.get("choices") or [{}])[0]
        finish = msg.get("finish_reason", "")
        m = msg.get("message", {})
        text = m.get("content") or ""
        rc = m.get("reasoning_content") or ""
        # truncated mid-JSON (finish_reason=="length"), or BOTH content
        # and thinking empty? one retry with a 4096-token budget.
        if str(finish) == "length" or not (text.strip() or rc.strip()):
            payload2 = dict(payload, max_tokens=4096)
            out = self._post_chat(payload2)
            msg = (out.get("choices") or [{}])[0]
            finish = msg.get("finish_reason", str(finish))
            m = msg.get("message", {})
            text = m.get("content") or ""
            rc = m.get("reasoning_content") or ""
        # reasoning models: thinking goes to "reasoning_content"; when
        # content is empty, the decision JSON may live at the END of
        # the thinking chain (observed with thinking ENABLED).
        self.last_reply = {
            "keep_thinking": self.keep_thinking,
            "finish_reason": str(finish),
            "raw_content": text,
            "reasoning_content": rc,
        }
        source = text if text.strip() else rc
        if not source.strip():
            raise ValueError("LLM replied empty content AND empty "
                             "reasoning_content; reply with the JSON "
                             "decision object only")
        call = self._extract_json(source)
        self.last_reply["parsed_call"] = call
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
    VISION_PROMPT = """You are auditing a SET of multi-view renders of a
procedurally generated 3D furniture anomaly sample. The images show the
object AFTER a physics simulation settled it, from several azimuths plus
a hero 3/4 view. A PAIRED white-on-black MASK image marks the intended
anomaly region (the damaged part's fragments) for each view.

Answer with ONE JSON object and nothing else:
{"physically_plausible": <true|false>,
 "anomaly_visible": <true|false>,
 "mask_matches_defect": <true|null>,
 "reason": "<one short sentence>"}

physically_plausible = false if you see any of:
  - a part floating / hanging in mid-air (not resting on or attached to
    anything below it),
  - a slender part standing on an impossibly small base (an unstable
    column balanced on its cut end),
  - parts interpenetrating in an impossible way,
  - the object standing in a way that could not balance under gravity.
anomaly_visible = false if the damage is not visible in ANY view.
mask_matches_defect: true if the white mask region actually covers the
visually damaged area (null if you cannot tell).
Be strict: an obviously floating or precariously balanced part is a
hard fail."""

    def review_images(self, rgb_paths: list, mask_paths: list,
                      spec_block: dict) -> dict:
        """PER-ITERATION visual review for the closed loop (in-loop
        evidence, fed back with the gates). Multi-view RGB + paired
        masks -> one verdict. Soft-fail on infrastructure errors (a
        network hiccup must not kill a physically good sample); a REAL
        false verdict (implausible/invisible) is a hard loop signal.

        v0.4.2: on HTTP 400 this now (a) retries without
        chat_template_kwargs (shared _post_chat repair -- the v04_vis_v1
        run showed 11/11 vision calls failing with 400 while text
        decide() calls all succeeded through the same repair) and
        (b) falls back to a HERO-ONLY pair, so a server-side image
        count/size limit cannot blind the loop entirely. Error reasons
        carry the server's response body for diagnosis.
        """
        import base64
        try:
            if not rgb_paths:
                raise ValueError("no render images to review")

            def _content(rgb, masks):
                c = []
                for p in rgb:
                    with open(p, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                    ext = os.path.splitext(p)[1].lower().lstrip(".") or "png"
                    c.append({"type": "image_url",
                              "image_url": {"url":
                                            f"data:image/{ext};base64,{b64}"}})
                for p in masks:
                    with open(p, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                    ext = os.path.splitext(p)[1].lower().lstrip(".") or "png"
                    c.append({"type": "image_url",
                              "image_url": {"url":
                                            f"data:image/{ext};base64,{b64}"}})
                c.append({"type": "text",
                          "text": json.dumps({"context": spec_block},
                                             ensure_ascii=False)
                          + "\n\n" + self.VISION_PROMPT})
                return c

            # two-tier: full set first, hero-only fallback on failure
            tiers = [(rgb_paths[:6], mask_paths[:6])]
            if len(rgb_paths) > 1:
                tiers.append((rgb_paths[:1], mask_paths[:1]))
            last_err = None
            for rgb, masks in tiers:
                payload = {"model": self.model,
                           "messages": [{"role": "user",
                                         "content": _content(rgb, masks)}],
                           "temperature": 0.2, "max_tokens": 800}
                if not self.keep_thinking:
                    payload["chat_template_kwargs"] = {
                        "thinking": {"type": "disabled"}}
                try:
                    out = self._post_chat(payload)
                    text = (out.get("choices") or [{}])[0].get(
                        "message", {}).get("content") or ""
                    obj = self._extract_json(text,
                                             require="physically_plausible")
                    return {"physically_plausible": bool(obj.get(
                                "physically_plausible", True)),
                            "anomaly_visible": bool(
                                obj.get("anomaly_visible", True)),
                            "mask_matches_defect": obj.get(
                                "mask_matches_defect"),
                            "reason": str(obj.get("reason", ""))}
                except Exception as e:  # noqa: BLE001
                    last_err = e
            raise last_err
        except Exception as e:  # noqa: BLE001
            return {"physically_plausible": True, "anomaly_visible": True,
                    "mask_matches_defect": None,
                    "reason": f"vision recheck unavailable: "
                              f"{type(e).__name__}: {e}"}

    def review_image(self, image_path: str, spec_block: dict) -> dict:
        """Vision recheck of the settled render (GLM-4.6V is
        multimodal). Returns {"physically_plausible", "anomaly_visible",
        "reason"}; on ANY error returns plausible=True, visible=True
        (soft gate -- network/model hiccups must not kill good samples).
        v0.4.2: routed through _post_chat (shared 400 repair)."""
        import base64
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
                       "temperature": 0.2, "max_tokens": 800}
            if not self.keep_thinking:
                payload["chat_template_kwargs"] = {
                    "thinking": {"type": "disabled"}}
            out = self._post_chat(payload)
            text = (out.get("choices") or [{}])[0].get(
                "message", {}).get("content") or ""
            obj = self._extract_json(text, require="physically_plausible")
            return {"physically_plausible": bool(obj.get(
                        "physically_plausible", True)),
                    "anomaly_visible": bool(obj.get("anomaly_visible", True)),
                    "reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001
            return {"physically_plausible": True, "anomaly_visible": True,
                    "reason": f"vision recheck unavailable: "
                              f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- gates

# v0.4 severity bands on the MEASURED damage_area_ratio (design axis B)
SEVERITY_BANDS = {"mild": (0.0, 0.10),
                  "moderate": (0.05, 0.30),
                  "severe": (0.15, 0.60)}


def _band_of(ratio):
    """The bands whose [lo, hi] contains the ratio (can overlap)."""
    try:
        r = float(ratio)
    except (TypeError, ValueError):
        return []
    return [b for b, (lo, hi) in SEVERITY_BANDS.items() if lo <= r <= hi]


def evaluate_gates(report: dict, spec: AnomalySpec,
                   declared_design: Optional[dict] = None) -> dict:
    """Turn the physics report into pass/fail + STRUCTURED DIAGNOSIS.

    Acceptance criteria (user, 2026-12-14 evening -- verbatim intent):
      * the anomaly must be a PART-LEVEL defect on a still-recognizable,
        STILL-STANDING piece of furniture. If the whole object topples,
        the sample is WRONG -> discard, no matter the severity.
      * physical consequences happen at the PART level: freed fragments
        fall; disconnected parts get knocked over; readable material
        loss counts too (v0.4 channel c).
      * anything left floating in mid-air with no contact at all is
        still wrong.

    Gates (G1/G3/G4/G5 semantics unchanged from v0.3 -- the task spec
    forbids relaxing any of them):
      G1 converged     : settle ended at rest
      G2 consequence   : v0.4 THREE CHANNELS -- any of
          (a) fragment fell >20mm
          (b) orphaned part moved >20mm
          (c) readable material loss: damage_area_ratio >= 0.02
        severe REQUIRES one; mild requires nothing fell far (>200mm);
        moderate tolerates either. A sample passing via (c) only must
        NOT claim a fall happened.
      G3 no_artifact   : no blow-up / fly-away
      G4 no_floating   : nothing hangs isolated in mid-air
      G5 still_standing: tilt <= 25deg, drift <= 120mm. Hard fail always.
      G6 area_consistency (v0.4): declared severity band must contain
          the MEASURED damage_area_ratio (only checked when the
          operator reported one; remove/misalign are exempt).

    declared_design: the LLM's design block of the call that produced
    this report (for _gates.design_check). None -> skipped.
    """
    gates = {}
    sev = spec.severity
    tipped = bool(report.get("tipped"))
    converged = bool(report.get("converged"))
    mode = (spec.mode or "")

    gates["G1_converged"] = converged

    # ---- G2: part-level consequence, THREE channels (v0.4) ----
    piece_fell = [v for v in (report.get("piece_fell_mm") or [])
                  if isinstance(v, (int, float))]
    fell_channel = any(v > 20.0 for v in piece_fell)
    orphan_moved = False
    by_name = {p.get("name", ""): p for p in report.get("parts", [])}
    unstable_names = set(report.get("unstable_freestanding") or [])
    for nm in (report.get("orphan_parts") or []):
        row = by_name.get(nm)
        if row and row.get("displacement_mm", 0.0) > 20.0 \
                and nm not in unstable_names:
            orphan_moved = True
    # channel (c): readable material loss (plan_cut measured it)
    ratio = report.get("damage_area_ratio")
    has_ratio = isinstance(ratio, (int, float))
    material_loss = has_ratio and float(ratio) >= 0.02
    # (b) refinement: an orphaned part that merely slid >20mm counts;
    # an UNSTABLE freestanding orphan (nudge probe: topples) does NOT
    # count as a consequence -- it is the artifact G4 rejects.
    unstable_set = set(report.get("unstable_freestanding") or [])
    consequence = fell_channel or orphan_moved or material_loss
    # which channel carried the consequence (for the summary/manifest)
    if fell_channel:
        gates["_g2_channel"] = "a_fragment_fell"
    elif orphan_moved:
        gates["_g2_channel"] = "b_orphan_moved"
    elif material_loss:
        gates["_g2_channel"] = "c_material_loss"
    else:
        gates["_g2_channel"] = "none"

    if mode.startswith("structural") or mode == "auto":
        if sev == "severe":
            # severe needs the damage to DO something -- at part level.
            # A toppled object does NOT count (that is G5's business).
            gates["G2_consequence"] = consequence
        elif sev == "mild":
            # mild: defect must not wreck the part -- nothing fell far
            gates["G2_consequence"] = not any(v > 200.0 for v in piece_fell)
        else:  # moderate: either way acceptable
            gates["G2_consequence"] = True
    else:
        gates["G2_consequence"] = True

    parts = report.get("parts", [])
    max_disp = max((p.get("displacement_mm", 0.0) for p in parts),
                   default=0.0)
    gates["G3_no_artifact"] = max_disp < 3000.0 and converged

    # ---- G4: nothing hangs isolated in mid-air; unstable standing is
    # also rejected (2026-12-16: an orphaned slender leg balancing on
    # its cut face is an unstable equilibrium the sim froze in -- the
    # nudge probe in physics.settle proves it topples under a 0.06 m/s
    # tap, so it could never realistically stand).
    # ANY real contact counts as connected (side-panel attachment is a
    # legal connection: a wardrobe door hangs on the cabinet side).
    TOL = 10.0          # mm: "resting" means bottom within 10mm of support
    floaters = []
    for p in parts:
        bz = p.get("final_bottom_z_mm")
        if bz is None:
            continue                      # older reports: skip the check
        nm = p.get("name", "")
        touches = p.get("settled_touches")
        has_contact = bool(touches)
        if bz > TOL and not has_contact:
            floaters.append(f"{nm}(bottom={bz:.0f}mm,contact={touches})")
    unstable = report.get("unstable_freestanding") or []
    if unstable:
        floaters.extend(f"{nm}(unstable_freestanding: topples under "
                        f"a 0.06 m/s nudge)" for nm in unstable)
    gates["G4_no_floating"] = not floaters
    gates["_floaters"] = floaters

    # ---- G5: the object must still be STANDING ----
    # A tipped object (tilt>25 / drift>120mm) is the WRONG anomaly:
    # "a chair lying on the floor" hides the part-level defect the
    # dataset is supposed to show. Hard fail for every severity.
    gates["G5_still_standing"] = not tipped
    if tipped:
        gates["_why_tipped"] = (f"tilt={report.get('tilt_deg')}deg "
                                f"drift={report.get('com_drift_xy_mm')}mm")

    # ---- G6 (v0.4): declared severity vs MEASURED area ratio ----
    # Only for operators that produce a measurable defect area
    # (cut/custom). remove = whole part (ratio undefined), misalign =
    # geometry intact (no loss), fracture = legacy frac protocol.
    if has_ratio and sev in SEVERITY_BANDS:
        lo, hi = SEVERITY_BANDS[sev]
        gates["G6_area_consistency"] = lo <= float(ratio) <= hi
        if not gates["G6_area_consistency"]:
            bands = _band_of(ratio)
            gates["_why_g6"] = (f"declared {sev} but measured "
                                f"damage_area_ratio={float(ratio):.3f} "
                                f"(fits {bands or 'no band'})")
    # no ratio measured -> gate vacuously passes (not "silently
    # relaxed": remove/misalign have no area semantics to check)

    # ---- design_check (v0.4): expected_physics vs measured ----
    if declared_design is not None:
        exp = (declared_design or {}).get("expected_physics") or {}
        dc = {}
        if "expect_tipped" in exp:
            dc["expected_tipped"] = bool(exp["expect_tipped"])
            dc["measured_tipped"] = tipped
        if "expect_piece_fall_mm" in exp and piece_fell:
            try:
                lo_f, hi_f = exp["expect_piece_fall_mm"]
                dc["expected_piece_fall"] = [lo_f, hi_f]
                dc["measured_piece_fall"] = [
                    min(piece_fell), max(piece_fell)]
            except (TypeError, ValueError):
                pass
        if "expect_damage_area_ratio" in exp and has_ratio:
            try:
                lo_r, hi_r = exp["expect_damage_area_ratio"]
                dc["expected_damage_area_ratio"] = [lo_r, hi_r]
                dc["measured_damage_area_ratio"] = round(float(ratio), 3)
            except (TypeError, ValueError):
                pass
        gates["_design_check"] = dc

    gates["_all_pass"] = all(v for k, v in gates.items()
                             if not k.startswith("_"))
    return gates


# ------------------------------------------------- structured feedback (R1)

def build_gates_feedback(report: dict, gates: dict, spec: AnomalySpec,
                         declared_design: Optional[dict] = None,
                         calibration: Optional[dict] = None) -> dict:
    """The `_gates` block injected into the next round's user message.

    Everything the LLM needs to repair its design, and NOTHING else:
    failed/passed gate names, thresholds, measured values, the
    design_check comparison, a failed_axis enumeration, a hint, and
    1-3 suggested_next candidates (from the calibration table when
    available, else heuristic). parts[] is trimmed to name /
    displacement_mm / final_bottom_z_mm / settled_touches (R1: avoid
    context explosion).
    """
    failed = [k for k, v in gates.items()
              if not k.startswith("_") and not v]
    passed = [k for k, v in gates.items()
              if not k.startswith("_") and v]

    measured = {
        "tipped": bool(report.get("tipped")),
        "tilt_deg": report.get("tilt_deg"),
        "com_drift_xy_mm": report.get("com_drift_xy_mm"),
        "piece_fell_mm": report.get("piece_fell_mm"),
        "damage_area_ratio": report.get("damage_area_ratio"),
        "g2_channel": gates.get("_g2_channel"),
    }

    # ---- failed_axis: WHICH design axis is implicated ----
    failed_axis = []
    g2 = gates.get("G2_consequence")
    if g2 is False:
        if spec.severity == "severe":
            failed_axis.append("size_choice.extent")
            failed_axis.append("strength_choice.depth")
        else:
            failed_axis.append("strength_choice.depth")
    if gates.get("G5_still_standing") is False:
        failed_axis.append("region_weight.load_bearing")
    if gates.get("G4_no_floating") is False:
        failed_axis.append("shape_choice.anchor")
    if gates.get("G6_area_consistency") is False:
        failed_axis.append("size_choice.extent")

    # ---- hint: per failed gate, actionable, axis-named ----
    hints = []
    if gates.get("G5_still_standing") is False:
        hints.append("G5: object tipped -- move to a non-load-bearing "
                     "part or reduce support disruption; never chase "
                     "tipping.")
    if g2 is False and spec.severity == "severe":
        hints.append("G2: no part-level consequence -- raise extent, "
                     "switch depth=through, or use fracture/remove for "
                     "a falling fragment.")
    if gates.get("G6_area_consistency") is False:
        hints.append(f"G6: declared {spec.severity} but measured "
                     f"ratio={measured['damage_area_ratio']} -- adjust "
                     f"extent toward the declared band.")
    if gates.get("G4_no_floating") is False:
        hints.append("G4: floating islands -- move the anchor toward "
                     "a supported edge/corner.")
    if gates.get("G1_converged") is False:
        hints.append("G1: settle did not converge -- simpler geometry.")
    hint = " ".join(hints) or "all gates passed; accept."

    fb = {
        "failed": failed,
        "passed": passed,
        "thresholds": {
            "tilt_deg_max": 25.0,
            "com_drift_mm_max": 120.0,
            "severe_fell_mm_min": 20.0,
            "mild_fell_mm_max": 200.0,
            "damage_area_ratio_band": {k: list(v) for k, v
                                       in SEVERITY_BANDS.items()},
            "material_loss_min": 0.02,
        },
        "measured": measured,
        "why": {k: v for k, v in gates.items()
                if k.startswith("_why")},
        "failed_axis": sorted(set(failed_axis)),
        "hint": hint,
        "_all_pass": gates.get("_all_pass", False),
    }
    dc = gates.get("_design_check")
    if dc:
        fb["design_check"] = dc

    # ---- parts[] trimmed (R1) ----
    slim_parts = []
    for p in (report.get("parts") or [])[:14]:
        slim_parts.append({k: p.get(k) for k in
                           ("name", "displacement_mm",
                            "final_bottom_z_mm", "settled_touches")})
    fb["parts"] = slim_parts

    # ---- suggested_next (R5): from the calibration table when the
    # scan data exists, else heuristics. 1-3 candidates, LLM may
    # adopt or ignore them (never auto-applied).
    fb["suggested_next"] = _suggest_next(report, spec, failed_axis,
                                         calibration)
    return fb


def _suggest_next(report, spec, failed_axis, calibration) -> list:
    """1-3 repair candidates. Prefers calibrated feasible extents;
    falls back to band-mid heuristics."""
    part = spec.part if spec.part and spec.part != "auto" else None
    if part is None:
        return []
    out = []
    band_mid = {"mild": 0.06, "moderate": 0.15, "severe": 0.30}
    # (1) calibration first: extents that PASSED this severity in the
    # scan (scripts/scan_extent.py writes calibration/index.json)
    if calibration:
        rows = calibration.get("rows") or []
        ok = [r.get("extent") for r in rows
              if "error" not in r
              and isinstance(r.get("extent"), (int, float))
              and all(v for v in (r.get("gates_by_severity", {})
                                  .get(spec.severity) or {}).values())]
        if ok:
            ex = min(ok, key=lambda e: abs(e - band_mid[spec.severity]))
            out.append({"operator": "cut", "part": part,
                        "params": {"shape": "rect", "anchor": "corner",
                                   "extent": ex, "aspect": 1.0,
                                   "depth": "through", "seed": 1},
                        "why": f"calibrated feasible extent {ex} for "
                               f"{spec.severity} on this part"})
            return out
    # (2) heuristics per failed axis
    if "size_choice.extent" in failed_axis or \
            "G6" in str((report.get("_gates") or {}).get("hint", "")):
        ex = band_mid.get(spec.severity, 0.15)
        out.append({"operator": "cut", "part": part,
                    "params": {"shape": "rect", "anchor": "corner",
                               "extent": ex, "aspect": 1.0,
                               "depth": "through", "seed": 7},
                    "why": f"move extent to the {spec.severity} band mid "
                           f"({ex})"})
    if "shape_choice.anchor" in failed_axis:
        out.append({"operator": "cut", "part": part,
                    "params": {"shape": "rect", "anchor": "edge",
                               "extent": band_mid.get(spec.severity, 0.15),
                               "aspect": 1.0, "depth": "through",
                               "seed": 8},
                    "why": "edge anchor keeps the remaining part "
                           "supported (no floating islands)"})
    if "strength_choice.depth" in failed_axis and spec.severity == "severe":
        out.append({"operator": "cut", "part": part,
                    "params": {"shape": "rect", "anchor": "edge",
                               "extent": 0.25, "aspect": 1.0,
                               "depth": "through", "seed": 9},
                    "why": "through-cut near a support edge for a "
                           "part-level consequence"})
    return out[:3]


# ---------------------------------------------------------------- loop

def generate_anomaly(
    sample_builder,            # callable -> fresh sand3d object (normal)
    build_variant,             # callable(rebuild_params) -> edited object
    run_physics,               # callable(glb_path, tag) -> report dict
    spec: AnomalySpec,
    llm=None,
    workdir: str = "output/m2",
    sample_id: str = "",
    allow_code_edit: bool = False,
    allow_downgrade: bool = False,
    debug_prompt: bool = False,
    calibration_dir: Optional[str] = None,
    render_factory=None,
    llm_review: bool = False,
) -> tuple:
    """Run the closed loop. Returns (SampleManifest|None, [IterationLog]).

    sample_builder/build_variant/run_physics are injected so the loop is
    testable offline (demo06 wires them to zoo/physics functions).

    v0.4 additions:
      allow_code_edit  : R6 -- accept LLM-proposed custom operators
                         (AST-whitelisted sandbox; default OFF)
      allow_downgrade  : R5 -- a G6-only-failing sample whose measured
                         ratio fits a DIFFERENT severity band may be
                         KEPT with the measured severity recorded
                         (default OFF; never silently re-labels)
      debug_prompt     : dump each round's system/user messages to
                         workdir/prompt_it{N}.json (R1)
      render_factory   : callable(glb, iter_dir) -> (rgb_paths,
                         mask_paths); when given, EVERY settled
                         iteration is rendered (multi-view RGB + mask)
                         before the gates run (2026-12-16 user rule:
                         feed the VLM the visual evidence up front,
                         do not save rendering for the end)
      llm_review       : with render_factory + a VLM llm, the per-
                         iteration review verdict joins the report as
                         _vision{} and a FAIL feeds _last_error back
                         to the next round (soft-fail: infra errors
                         never kill a gate-passing sample)
    """
    os.makedirs(workdir, exist_ok=True)
    llm = llm or MockLLM()
    sample_id = sample_id or f"smp_{int(time.time())}"
    logs: list[IterationLog] = []

    # R5: calibration table for suggested_next (absent -> heuristics)
    calibration = None
    if calibration_dir:
        for cand in (
                f"{spec.category}__{spec.part}.json" if spec.category and spec.part else None,
        ):
            if cand:
                p = os.path.join(calibration_dir, cand)
                if os.path.exists(p):
                    try:
                        with open(p, encoding="utf-8") as f:
                            calibration = json.load(f)
                    except (OSError, json.JSONDecodeError):
                        pass
                    break

    report = None
    parse_retries_left = 1     # one bounded retry for malformed replies
    last_design = None         # design block of the last EXECUTED call
    downgraded_to = None       # (from, to) when R5 downgrade kept a sample
    for it in range(MAX_ITERATIONS):
        # the report the LLM sees: physics outcome + structured gate
        # diagnosis + its own call history (never re-invent choices)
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
            # v0.4.2: even a FAILED decide keeps its raw exchange for
            # offline study (truncated thinking, malformed JSON, HTTP
            # error body) -> reply_it{N}.json; the PROMPT of the failed
            # round is dumped too (what did the model SEE when it
            # misanswered? -- --debug-prompt gates only success rounds)
            _dump_reply(workdir, it, getattr(llm, "last_reply", None),
                        error=str(e)[:400])
            if debug_prompt:
                _dump_prompt(workdir, it, spec, llm_report, {})
            logs.append(IterationLog(iteration=it, call={},
                                     error=f"LLM call failed: {e}",
                                     llm_raw_reply=_raw_of(llm),
                                     llm_thinking=_think_of(llm)))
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
        log = IterationLog(iteration=it, call=call,
                           llm_raw_reply=_raw_of(llm),
                           llm_thinking=_think_of(llm))
        # v0.4.2: persist the FULL raw reply + thinking chain
        _dump_reply(workdir, it, getattr(llm, "last_reply", None))

        if debug_prompt:
            _dump_prompt(workdir, it, spec, llm_report, call)

        # REPETITION GUARD: identical (operator, part, clamped params)
        # always yields identical physics -- reject + feed back
        def _key(c):
            p = c.get("params") or {}
            # compare CLAMPED values: two raw extents that clamp to
            # the same value ARE the same call (R5)
            clamped = dict(p)
            if "extent" in clamped:
                try:
                    clamped["extent"] = round(min(max(float(clamped["extent"]),
                                                       0.02), 0.60), 6)
                except (TypeError, ValueError):
                    pass
            if "aspect" in clamped:
                try:
                    clamped["aspect"] = round(min(max(float(clamped["aspect"]),
                                                       0.25), 8.0), 6)
                except (TypeError, ValueError):
                    pass
            if "frac" in clamped:
                try:
                    clamped["frac"] = round(min(max(float(clamped["frac"]),
                                                    0.2), 0.8), 6)
                except (TypeError, ValueError):
                    pass
            return (c.get("operator"), c.get("part"),
                    json.dumps(clamped, sort_keys=True))
        prior = {i: _key(l.call) for i, l in enumerate(logs) if l.call}
        if _key(call) in prior.values():
            log.error = ("repeat call: you already made this exact call "
                         "(same operator+part+clamped params -> identical "
                         "result); change the operator, the part, or the "
                         "params")
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        if call.get("operator") == "accept":
            # ACCEPT HOLE FIX: LLM may only accept when the CURRENT report
            # (from a previous iteration) actually passes the gates.
            if report is not None and evaluate_gates(
                    report, spec, last_design)["_all_pass"]:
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
        design = call.get("design") or {}
        # belt-and-suspenders alias fix at the loop level too
        if isinstance(op, str) and op.startswith(("structural.", "articulation.")):
            op = op.split(".", 1)[1]
        if op == "accept":
            log.call["operator"] = op          # normalized above
        if spec.parts and part not in spec.parts and op != "overtravel" \
                and not str(op).startswith("custom:"):
            log.error = (f"part '{part}' not in the available parts "
                         f"{list(spec.parts)}")
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        # ---- R6: custom-operator route -------------------------
        if isinstance(op, str) and op.startswith("custom:"):
            if not allow_code_edit:
                log.error = ("custom operators are disabled on this run; "
                             "declare a profile with cut(part, shape, "
                             "anchor, extent, aspect, depth, seed) or "
                             "restart with --allow-code-edit")
                logs.append(log)
                report = (dict(report) if report else {})
                report["_last_error"] = log.error
                continue
            try:
                from . import sandbox as sb
                source = (params.get("source") or
                         sb.load_custom(workdir, op))
                # NEW code -> persist under the requested/derived name
                if params.get("source"):
                    nm = (params.get("name") or
                          f"op_{int(time.time()) % 100000}")
                    ref = sb.register_custom(workdir, nm, source)
                    log.call["operator"] = ref
                    op = ref
                blocks_raw = sb.run_custom_op(source, _sandbox_ctx(
                    spec, part))
                from samples._cuts import validate_blocks as _vb
                blocks, cmeta = _vb(part, blocks_raw,
                                    **_sandbox_dims(spec, part))
            except Exception as e:  # noqa: BLE001
                log.error = (f"custom op failed: {type(e).__name__}: "
                             f"{str(e)[:200]}")
                logs.append(log)
                report = (dict(report) if report else {})
                report["_last_error"] = log.error
                continue
            try:
                glb = build_variant(sample_builder,
                                    {"custom_blocks": (part, blocks)},
                                    workdir, it)
                report = run_physics(glb, f"it{it}")
                if isinstance(report, dict):
                    report.setdefault("damage_area_ratio",
                                      cmeta["damage_area_ratio"])
                    report.setdefault("fragments", cmeta["fragments"])
                    report["code_sha256"] = sb.code_sha256(source)
            except Exception as e:  # noqa: BLE001
                log.error = f"execution failed: {type(e).__name__}: {e}"
                logs.append(log)
                report = (dict(report) if report else {})
                report["_last_error"] = log.error
                continue
            last_design = design
            gates = evaluate_gates(report, spec, design)
            log.outcome = {"report": report, "gates": gates}
            log.accepted = bool(gates["_all_pass"])
            logs.append(log)
            if log.accepted:
                break
            # structured feedback for the next round (R1)
            report = dict(report)
            report["_gates"] = build_gates_feedback(report, gates, spec,
                                                    design,
                                                    calibration)
            continue

        try:
            from . import operators as ops
            fn = getattr(ops, op)
        except AttributeError:
            log.error = (f"unknown operator '{op}' (use exactly one of: "
                         f"cut, fracture, remove, misalign, accept)")
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        # structural ops: (part:str, **params) -> (rebuild_params, record)
        try:
            if op in ("remove", "misalign", "fracture", "cut", "overtravel"):
                if op == "cut" and isinstance(params, dict):
                    # accept both cut(part, {...}) and spread fields
                    edited_or_params, rec = fn(part, params)
                else:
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
            # stamp the MEASURED cut meta into the report (G6 input)
            if isinstance(report, dict) and op in ("cut", "fracture"):
                try:
                    from samples import zoo as _zoo
                    if part in _zoo.CUT_META:
                        report.setdefault("damage_area_ratio",
                                          _zoo.CUT_META[part][
                                              "damage_area_ratio"])
                        report.setdefault("fragments",
                                          _zoo.CUT_META[part]["fragments"])
                        report.setdefault("defect_profile",
                                          _zoo.CUT_META[part][
                                              "profile_effective"])
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            log.error = f"execution failed: {type(e).__name__}: {e}"
            logs.append(log)
            report = (dict(report) if report else {})
            report["_last_error"] = log.error
            continue

        # ---- in-loop visual evidence (2026-12-16): render THIS
        # iteration's settled state (multi-view RGB + mask) and let
        # the VLM look BEFORE deciding gates, so visual clues are not
        # wasted on the final pass only.
        iter_dir = os.path.join(workdir, f"it{it}_views")
        vision_verdict = None
        if render_factory is not None and isinstance(report, dict):
            render_src = report.get("settled_glb") or glb
            try:
                rgb_paths, mask_paths = render_factory(render_src,
                                                       iter_dir)
                report["_view_images"] = rgb_paths
                report["_mask_images"] = mask_paths
            except Exception as e:  # noqa: BLE001
                report["_render_error"] = f"{type(e).__name__}: {e}"
            if llm_review and rgb_paths and                     hasattr(llm, "review_images") and                     report.get("_render_error") is None:
                try:
                    vision_verdict = llm.review_images(
                        rgb_paths, mask_paths, {
                            "category": getattr(spec, "category", ""),
                            "part": part, "operator": op,
                            "severity": spec.severity,
                            "design": design,
                            "gates_preview": {
                                k: v for k, v in
                                evaluate_gates(report, spec, design)
                                .items() if not k.startswith("_")},
                        })
                    report["_vision"] = vision_verdict
                except Exception as e:  # noqa: BLE001
                    report["_vision"] = {"error": f"{type(e).__name__}: "
                                                f"{e}"}
        last_design = design
        gates = evaluate_gates(report, spec, design)
        # keep the FULL report (parts list, piece_fell_mm, stump_stayed):
        # the manifest fragments and demo06's physics.json read from it
        log.outcome = {"report": report, "gates": gates}
        log.accepted = bool(gates["_all_pass"])
        # VLM hard verdict on a gate-PASSING iteration: physically
        # implausible / invisible -> not accepted, vision feeds back
        if log.accepted and vision_verdict is not None:
            ok_v = (vision_verdict.get("physically_plausible", True)
                    and vision_verdict.get("anomaly_visible", True))
            if not ok_v:
                log.accepted = False
                log.outcome["vision_reject"] = vision_verdict
                report = dict(report)
                report["_last_error"] = (
                    "VLM visual review rejected this iteration: "
                    f"{vision_verdict.get('reason', '')[:200]}; the "
                    "settled multi-view renders look physically "
                    "implausible or the defect is not visible -- "
                    "adjust shape/anchor/extent for visibility")

        # ---- R5 downgrade-keep (opt-in, default OFF) ----
        # G6-only failure + every other gate green + measured ratio
        # inside a DIFFERENT declared band -> keep with severity_measured
        if not log.accepted and allow_downgrade \
                and gates.get("G6_area_consistency") is False \
                and all(v for k, v in gates.items()
                        if not k.startswith("_")
                        and k != "G6_area_consistency"):
            measured_bands = _band_of(report.get("damage_area_ratio"))
            if measured_bands:
                downgraded_to = (spec.severity, measured_bands[0])
                log.accepted = True
                log.outcome["downgraded_to"] = downgraded_to
                logs.append(log)
                break
        logs.append(log)
        if log.accepted:
            break
        # structured feedback for the next round (R1)
        report = dict(report)
        report["_gates"] = build_gates_feedback(report, gates, spec,
                                                design, calibration)

    # compose the manifest if any iteration passed
    final = next((l for l in reversed(logs) if l.accepted), None)
    if final is None:
        return None, logs

    call = final.call
    op = call.get("operator", "")
    part = call.get("part", "")
    params = call.get("params", {})
    design = call.get("design") or {}
    # fragment names MEASURED from the accepted physics report
    full_report = final.outcome.get("report", {})
    measured_report = {k: full_report.get(k) for k in
                      ("tipped", "converged", "tilt_deg", "com_drift_xy_mm",
                       "piece_fell_mm", "stump_stayed",
                       "max_part_displacement_mm", "total_mass_kg",
                       "damage_area_ratio", "g2_channel")}
    frag_rows = [r for r in full_report.get("parts", [])
                 if part and (r.get("name") == part
                              or str(r.get("name", "")).startswith(part + "_")
                              or str(r.get("name", "")).startswith(part + "__"))]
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
        physical_intent="settle" if op in ("remove", "fracture", "cut")
                        else "preserve",
        operator_args={**params,
                       "fragments": fragments,
                       "category_hint": spec.mode,
                       "iterations_used": final.iteration + 1},
        measured=measured_report or {},
    )
    # R7: the defect profile actually applied (post-clamp) + the LLM's
    # design block for auditability
    applied = full_report.get("defect_profile") or {}
    if applied or design:
        rec.defect_profile = {**applied, "design_block": design}
    # severity declared vs measured (R7): if G6 area was checked, the
    # measured band is what the sample ACTUALLY shows
    ratio = full_report.get("damage_area_ratio")
    manifest_extra = {
        "defect_profile": full_report.get("defect_profile")
                           or rec.defect_profile,
        "damage_area_ratio": ratio,
        "fragments": fragments,
        "gate_report": {k: v for k, v in
                        (final.outcome.get("gates") or {}).items()
                        if not k.startswith("_")},
        "gate_report_full": final.outcome.get("gates") or {},
        "design": design,
        "iterations_used": final.iteration + 1,
        "severity_declared": spec.severity,
        "severity_measured": None,
    }
    if isinstance(ratio, (int, float)):
        bands = _band_of(ratio)
        manifest_extra["severity_measured"] = bands[0] if bands else None
    if downgraded_to is not None:
        manifest_extra["downgraded_from"] = downgraded_to[0]
        manifest_extra["severity_measured"] = downgraded_to[1]
    if full_report.get("code_sha256"):
        manifest_extra["code_sha256"] = full_report["code_sha256"]
        manifest_extra["edited_program"] = os.path.join(
            workdir, "program_edit.py")
    rec.status = "passed"
    manifest = SampleManifest(
        sample_id=sample_id, records=[rec],   # exactly ONE: enforced on save
        physics_report={**(measured_report or {}),
                        **manifest_extra},
        artifacts={"workdir": workdir},
    )
    return manifest, logs


def _dump_prompt(workdir, it, spec, llm_report, call):
    """--debug-prompt support (R1): dump the round's prompts."""
    try:
        path = os.path.join(workdir, f"prompt_it{it}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"system": SYSTEM_PROMPT,
                       "user": {"spec": spec.prompt_block(),
                                "previous_report": llm_report},
                       "reply": call}, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass


def _raw_of(llm) -> str:
    """Snapshot hook: raw message.content of the last decide() call.
    MockLLM (and pre-0.4.2 helpers) have no last_reply -> empty."""
    r = getattr(llm, "last_reply", None)
    return str((r or {}).get("raw_content") or "")


def _think_of(llm) -> str:
    """Snapshot hook: reasoning_content of the last decide() call."""
    r = getattr(llm, "last_reply", None)
    return str((r or {}).get("reasoning_content") or "")


def _dump_reply(workdir, it, last_reply, error: str = ""):
    """v0.4.2: ALWAYS persist the model's raw reply + thinking chain to
    reply_it{N}.json (not gated by --debug-prompt -- the user study of
    HOW the model thinks and repairs is first-class evidence). Also the
    failure path dumps whatever we have plus the error text."""
    try:
        path = os.path.join(workdir, f"reply_it{it}.json")
        payload = dict(last_reply or {})
        if error:
            payload["error"] = error
        if not payload:
            return                      # MockLLM / nothing to record
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass


def _sandbox_ctx(spec: AnomalySpec, part: str) -> dict:
    """ctx dict for the custom-op sandbox (R6)."""
    from samples import zoo as _zoo
    d = _zoo.part_dims(spec.category, part) if hasattr(spec, "category") \
        else None
    if d is None:
        # spec.category may be absent (older callers): infer from parts
        d = {}
        for cat in _zoo.CATALOG:
            if part in _zoo.part_names(cat):
                d = _zoo.part_dims(cat, part)
                break
    return {"part": part, **{k: d.get(k) for k in
                             ("w", "d", "h", "x", "y", "z", "orient")}}


def _sandbox_dims(spec: AnomalySpec, part: str):
    """(w, d, h, x, y, z0, orient) for _cuts.validate_blocks."""
    ctx = _sandbox_ctx(spec, part)
    return (ctx.get("w"), ctx.get("d"), ctx.get("h"),
            ctx.get("x"), ctx.get("y"), ctx.get("z"),
            ctx.get("orient", "horizontal"))
