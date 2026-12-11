"""demo02 -- build a normal chair sample with sand3d, part by part.

This is the "normal sample" our pipeline mutates. Every part is a NAMED
function -- those names become part-level anomaly labels later.

Run AFTER demo01 passes:
    python demos/demo02_chair.py
Outputs -> output/demo02/chair_normal.glb / .urdf / .usda
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sand3d as s3d

MM = 1.0  # sand3d works in millimetres by default


# ---------------- part functions: one function = one named part ----------------

def seat(w=400, d=380, t=30):
    return s3d.box("seat", w=w, d=d, h=t)


def backrest(w=400, h=450, t=30, rake=8):
    """Backrest with a slight backward rake angle."""
    panel = s3d.box("back_panel", w=w, h=h, t=t)
    return s3d.at(panel, z=seat_t() / 2 + h / 2, rx=-rake)


def seat_t():
    return 30


def leg(d=40, h=430, name="leg"):
    return s3d.cylinder(name, d=d, h=h)


def chair(w=400, d=380, leg_d=40, leg_h=430, back_h=450):
    # seat centre is our assembly origin; legs attach at the four corners
    half_w, half_d = w / 2 - leg_d, d / 2 - leg_d
    legs = [
        s3d.at(leg(d=leg_d, h=leg_h, name=f"{nm}_leg"),
               x=sx * half_w, y=sy * half_d, z=-leg_h / 2)
        for nm, sx, sy in (("left_front", 1, 1), ("right_front", -1, 1),
                           ("left_back", 1, -1), ("right_back", -1, -1))
    ]
    back = s3d.at(backrest(w=w, h=back_h), y=-d / 2 + 15)
    return s3d.assembly(
        "chair",
        s3d.at(seat(w=w, d=d), z=0),
        *legs,
        back,
    )


def main():
    os.makedirs("output/demo02", exist_ok=True)
    obj = chair()
    s3d.export(obj, "output/demo02/chair_normal.glb")
    s3d.export(obj, "output/demo02/chair_normal.urdf")
    s3d.export(obj, "output/demo02/chair_normal.usda")
    print("PARTS in this sample (label vocabulary):")
    print("  seat, back_panel, left_front_leg, right_front_leg,")
    print("  left_back_leg, right_back_leg")
    print("exported: output/demo02/chair_normal.{glb,urdf,usda}")


if __name__ == "__main__":
    main()
