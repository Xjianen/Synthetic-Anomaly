"""demo02 -- build a normal chair sample with sand3d, part by part.

This is the "normal sample" our pipeline mutates. Every part is a NAMED
part -- those names become part-level anomaly labels later.

    python demos/demo02_chair.py
Outputs -> output/demo02/chair_normal.glb / .urdf / .usda

sand3d 1.7 facts used here (checked against docs/api.md):
  box(name, w, d, h)          -- solid on Z=0, centred in X/Y (no 't' kwarg!)
  cylinder(name, d, h)        -- along Z, from Z=0
  at(ob, x=,y=,z=,rx=...)     -- SET values in the placement frame
  transform(ob, x=,y=,z=...)  -- MOVE by deltas, "as a parent would"
  always use what at/transform RETURN; the input object is consumed

Editing philosophy (the pipeline's core idea): a part-level edit is a
PARAMETER of the program. chair(without={"right_front_leg"}) IS the
"leg removed" anomaly -- no bpy scene surgery, fully deterministic.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sand3d as s3d

# ---- all dimensions in millimetres ----
W, D = 400, 380          # seat width / depth
SEAT_T = 30              # seat thickness
LEG_D, LEG_H = 40, 430   # leg diameter / height
BACK_H, BACK_T = 450, 30  # backrest height / thickness
RAKE = 8                 # backrest backward tilt, degrees

LEG_NAMES = ("left_front_leg", "right_front_leg",
             "left_back_leg", "right_back_leg")


# ------------- part functions: one function = one named part -------------

def seat():
    return s3d.box("seat", w=W, d=D, h=SEAT_T)


def leg(name):
    return s3d.cylinder(name, d=LEG_D, h=LEG_H)


def backrest():
    panel = s3d.box("back_panel", w=W, h=BACK_H, d=BACK_T)
    return s3d.at(panel, z=SEAT_T / 2 + BACK_H / 2, rx=-RAKE)


def chair(without=frozenset(), shifts=None):
    """Assemble the chair; edits are parameters, not scene surgery.

    without : set of part names to OMIT (structural.remove anomaly)
    shifts  : {part_name: (dx, dy, dz)} rigid offsets in mm
              (structural.misalign anomaly)
    """
    shifts = shifts or {}
    half_w, half_d = W / 2 - LEG_D, D / 2 - LEG_D

    legs = [
        s3d.at(leg(name), x=sx * half_w, y=sy * half_d, z=-LEG_H / 2)
        for name, sx, sy in zip(LEG_NAMES, (1, -1, 1, -1), (1, 1, -1, -1))
        if name not in without
    ]
    for name, (dx, dy, dz) in shifts.items():
        if name in LEG_NAMES:
            legs = [s3d.transform(l, x=dx, y=dy, z=dz)
                    if l.name == name else l for l in legs]

    back = None
    if "back_panel" not in without:
        back = s3d.at(backrest(), y=-D / 2 + BACK_T, z=SEAT_T + BACK_H / 2)
        if "back_panel" in shifts:
            dx, dy, dz = shifts["back_panel"]
            back = s3d.transform(back, x=dx, y=dy, z=dz)

    children = [seat()] if "seat" not in without else []
    children += legs
    if back is not None:
        children.append(back)
    return s3d.assembly("chair", *children)


def main():
    os.makedirs("output/demo02", exist_ok=True)
    obj = chair()
    s3d.export(obj, "output/demo02/chair_normal.glb")
    s3d.export(obj, "output/demo02/chair_normal.urdf")
    s3d.export(obj, "output/demo02/chair_normal.usda")
    print("PARTS in this sample (label vocabulary):")
    print("  seat, back_panel, " + ", ".join(LEG_NAMES))
    print("exported: output/demo02/chair_normal.{glb,urdf,usda}")


if __name__ == "__main__":
    main()
