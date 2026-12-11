"""demo03 -- part-level anomaly editing: the anomalib3d operators in action.

Three independent variants from the SAME normal chair (rebuilt fresh each
time -- sand3d programs are deterministic and cheap to re-run):

  A) remove    : right_front_leg disappears -> chair loses support
  B) misalign  : back_panel offset -> structural misplacement anomaly
  C) detach    : left_front_leg re-declared with a free joint -> drop target

Each variant writes:
  output/demo03/variant_X/anomaly.glb    (edited object, current pose)
  output/demo03/variant_X/manifest.json  (labels: AnomalyRecord list)

The manifest IS the ground truth -- part name, category, severity, intent.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import sand3d as s3d  # noqa: E402

from demos.demo02_chair import chair  # noqa: E402
from anomalib3d.records import SampleManifest  # noqa: E402
from anomalib3d.operators import misalign, remove  # noqa: E402


def _save(out_root: str, vid: str, obj, records, note: str) -> None:
    out = os.path.join(out_root, vid)
    os.makedirs(out, exist_ok=True)
    glb = os.path.join(out, "anomaly.glb")
    s3d.export(obj, glb)
    m = SampleManifest(sample_id=f"demo03_{vid.split('_')[1]}",
                       records=records, edited_program=__file__,
                       artifacts={"glb": glb, "note": note})
    m.save(os.path.join(out, "manifest.json"))
    print(f"    -> {out}/anomaly.glb + manifest.json")


def main():
    out_root = "output/demo03"
    os.makedirs(out_root, exist_ok=True)

    print("[variant A] remove: right_front_leg (severity 0.7)")
    obj_a = chair()
    _, rec_a = remove("right_front_leg", sample_id="demo03_A",
                      severity=0.7, keep_socket=True)
    _save(out_root, "variant_A_remove", obj_a, [rec_a],
          "leg removed; chair should lose support and tip/settle in MuJoCo")

    print("[variant B] misalign: back_panel +z60mm (severity 0.4)")
    obj_b, rec_b = misalign("back_panel", offset=(0, 0, 60),
                            sample_id="demo03_B", severity=0.4)
    _save(out_root, "variant_B_misalign", obj_b, [rec_b],
          "back panel shifted; anomaly is the displacement itself (preserve)")

    print("[variant C] remove second leg too: left_back_leg (severity 0.9)")
    obj_c = chair()
    _, rec_c1 = remove("left_back_leg", sample_id="demo03_C",
                       severity=0.9, keep_socket=True)
    rec_c1.category = "combined.multi"
    rec_c1.extent = "multi_part"
    rec_c1.notes = "two legs gone -> chair must collapse in settle"
    _, rec_c2 = remove("right_back_leg", sample_id="demo03_C",
                       severity=0.9, keep_socket=True)
    _save(out_root, "variant_C_remove2", obj_c, [rec_c1, rec_c2],
          "combined anomaly: two legs removed")

    print("\nDone. Next: python demos/demo04_physics.py (MuJoCo settle + report)")


if __name__ == "__main__":
    main()
