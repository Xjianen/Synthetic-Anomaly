"""demo03 -- part-level anomaly editing: edits are program parameters.

Three variants from the same normal chair, rebuilt deterministically:

  A) remove   : right_front_leg omitted        -> loses support
  B) misalign : back_panel rigidly offset      -> displacement anomaly
  C) combined : both back legs omitted         -> must collapse in settle

Each variant writes:
  output/demo03/variant_X/anomaly.glb    (edited object, current pose)
  output/demo03/variant_X/manifest.json  (labels: AnomalyRecord list)

The manifest IS the ground truth -- part name, category, severity, intent.
v0.1 uses the parameterized-rebuild route (chair(without=..., shifts=...));
the LLM will produce exactly this kind of program edit later.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from demos.demo02_chair import chair  # noqa: E402
from anomalib3d.records import AnomalyRecord, SampleManifest  # noqa: E402


def _save(out_root: str, vid: str, obj, records, note: str) -> None:
    out = os.path.join(out_root, vid)
    os.makedirs(out, exist_ok=True)
    glb = os.path.join(out, "anomaly.glb")
    s3d.export(obj, glb)
    m = SampleManifest(sample_id=f"demo03_{vid.split('_')[1]}",
                       records=records, edited_program="demos/demo02_chair.py",
                       artifacts={"glb": glb, "note": note})
    m.save(os.path.join(out, "manifest.json"))
    print(f"    -> {out}/anomaly.glb + manifest.json")


def _rec(part, category, operator, severity, intent, args, sid, extent="whole_part"):
    return AnomalyRecord(
        sample_id=sid, part_name=part, category=category, operator=operator,
        severity=severity, extent=extent, physical_intent=intent,
        operator_args=args,
    )


def _fresh_scene():
    """Reset to a clean scene between variants (s3d.empty_scene).

    Without it, rebuilding in one process renames meshes (seat.001,
    seat.002 ...) -- poisoning the part_name = label anchor mapping AND
    the _stump/_piece free-body detection in physics.
    """
    try:
        s3d.empty_scene()
    except AttributeError:
        try:
            import bpy
            for ob in list(bpy.data.objects):
                if ob.users_scene:
                    bpy.data.objects.remove(ob, do_unlink=True)
        except Exception as e:  # noqa: BLE001
            print(f"    (scene clear skipped: {e})")


def main():
    out_root = "output/demo03"
    os.makedirs(out_root, exist_ok=True)

    print("[variant A] remove: right_front_leg (severity 0.7)")
    _fresh_scene()
    obj_a = chair(without={"right_front_leg"})
    rec_a = _rec("right_front_leg", "structural.remove", "remove", 0.7,
                 "settle", {"route": "parameterized_rebuild"}, "demo03_A")
    _save(out_root, "variant_A_remove", obj_a, [rec_a],
          "leg removed; chair should lose support and tip/settle in MuJoCo")

    print("[variant B] misalign: back_panel offset (0,0,60)mm (severity 0.4)")
    _fresh_scene()
    obj_b = chair(shifts={"back_panel": (0, 0, 60)})
    rec_b = _rec("back_panel", "structural.misalign", "misalign", 0.4,
                 "preserve", {"offset_mm": [0, 0, 60]}, "demo03_B")
    _save(out_root, "variant_B_misalign", obj_b, [rec_b],
          "back panel shifted; anomaly is the displacement itself (preserve)")

    print("[variant C] remove: left_back_leg (severity 0.9, single-anomaly)")
    _fresh_scene()
    obj_c = chair(without={"left_back_leg"})
    rec_c = _rec("left_back_leg", "structural.remove", "remove", 0.9,
                 "settle", {"route": "parameterized_rebuild"}, "demo03_C")
    rec_c.notes = ("single rear leg removed; back panel mass biases the CoM "
                   "backward, so losing rear support is the toppling case")
    _save(out_root, "variant_C_remove_rear", obj_c, [rec_c],
          "single rear leg removed (single-anomaly rule: 1 sample = 1 part)")

    print("\nDone. Next: python demos/demo04_physics.py (MuJoCo settle + report)")


if __name__ == "__main__":
    main()
