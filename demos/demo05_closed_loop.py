"""demo05 -- the M2 closed loop, offline-testable end to end.

Wires the orchestrator to demo02/03/04 components:
  sample_builder : demo02.chair                    (fresh normal chair)
  build_variant  : apply rebuild params -> GLB     (from demo03 logic)
  run_physics    : demo04 settle + report          (imported)

Uses MockLLM (deterministic, no API needed): first tries remove() on a
rear leg; if the physics report shows the chair standing while the spec
asked for 'severe', escalates to fracture(); accepts when gates pass.

Run AFTER demo01 (needs demo02/04 functions; demo03 not required):
    python demos/demo05_closed_loop.py
Outputs -> output/m2/{manifest.json, iteration_log.json}
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from anomalib3d.records import SampleManifest  # noqa: E402
from anomalib3d.loop import (AnomalySpec, MockLLM,  # noqa: E402
                             generate_anomaly)
import importlib.util  # noqa: E402


def _import_demo04():
    spec = importlib.util.spec_from_file_location(
        "demo04", os.path.join(ROOT, "demos", "demo04_physics.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fresh_scene():
    try:
        import bpy
        for ob in list(bpy.data.objects):
            if ob.users_scene:
                bpy.data.objects.remove(ob, do_unlink=True)
    except Exception:  # noqa: BLE001
        pass


def build_variant(sample_builder, rebuild_params, workdir, it):
    """Apply operator rebuild params -> export a GLB. Returns its path."""

    from demos.demo02_chair import chair
    _fresh_scene()
    without = set(rebuild_params.get("without", []))
    shifts = {k: tuple(v) for k, v in
              (rebuild_params.get("shifts") or {}).items()}
    obj = chair(without=without, shifts=shifts)
    os.makedirs(workdir, exist_ok=True)
    glb = os.path.join(workdir, f"iter_{it}.glb")
    s3d.export(obj, glb)
    return glb


def main():
    d04 = _import_demo04()

    def run_physics(glb, tag):
        return d04.settle_variant(glb, os.path.join(
            "output", "m2", f"physics_{tag}.json"), f"m2_{tag}")

    spec = AnomalySpec(part="left_back_leg", mode="structural.remove",
                       severity="severe",
                       notes="rear leg loss; expect topple or escalate")

    manifest, logs = generate_anomaly(
        sample_builder=lambda: None,          # chair() is called inside build_variant
        build_variant=build_variant,
        run_physics=run_physics,
        spec=spec,
        llm=MockLLM(),
        workdir="output/m2",
        sample_id="demo05_001",
    )

    out = "output/m2"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "iteration_log.json"), "w",
              encoding="utf-8") as f:
        json.dump([{"iteration": l.iteration, "call": l.call,
                    "outcome": l.outcome, "accepted": l.accepted,
                    "error": l.error} for l in logs],
                  f, ensure_ascii=False, indent=2)

    print("\n=== loop summary ===")
    for l in logs:
        acc = "ACCEPT" if l.accepted else ("ERROR" if l.error else "retry")
        print(f"  it{l.iteration}: {l.call.get('operator')}({l.call.get('part')})"
              f" -> {acc}" + (f" [{l.error}]" if l.error else ""))
        if l.outcome:
            r = l.outcome.get("report", {})
            g = l.outcome.get("gates", {})
            print(f"        tipped={r.get('tipped')} converged={r.get('converged')}"
                  f" gates={ {k: v for k, v in g.items() if not k.startswith('_')} }")

    if manifest is not None:
        # record the final sample: copy last accepted GLB + save manifest
        last_it = max(l.iteration for l in logs if l.accepted)
        glb = os.path.join(out, f"iter_{last_it}.glb")
        manifest.artifacts = {"glb": glb}
        manifest.save(os.path.join(out, "manifest.json"))
        print(f"\nkept sample -> {out}/manifest.json (single record enforced)")
        print(json.dumps(json.loads(manifest.to_json()
                                    if hasattr(manifest, 'to_json')
                                    else json.dumps({})), ensure_ascii=False)[:0]
              or "")
    else:
        print("\nDISCARDED (no iteration passed all gates) -- logged as "
              "failure case; this is data too.")


if __name__ == "__main__":
    main()
