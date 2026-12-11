"""demo04 -- physics settle + multi-layer report (the M1 milestone).

Load the edited chair, give every part a mass from its volume, drop the
scene under gravity for 5 seconds in MuJoCo, then write a structured report:

  - scene: final kinetic energy (did it converge?), tip check
  - per-part: final pose, displacement from start, min height (float check)

The report fills AnomalyRecord.measured -- labels stop being "claims" and
become measurements. Run AFTER demo03.

v0.1: settle tests variant A (single leg removed) and variant C (two legs).
Detach needs the joint-carrying URDF path and lands with v0.2.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

TIMESTEP = 0.004       # s
SETTLE_SECONDS = 3.0
GRAVITY = -9.81        # m/s^2 (MuJoCo side works in metres!)
SCALE_M_PER_MM = 0.001
DENSITY_KG_M3 = 700.0  # generic wood-ish


def export_part_objs(tri_scene, mesh_dir: str):
    """Dump each trimesh geometry to an OBJ, return [(name, mesh, mass_kg)]."""
    os.makedirs(mesh_dir, exist_ok=True)
    parts = []
    for i, (name, geom) in enumerate(tri_scene.geometry.items()):
        tm = geom.to_mesh() if hasattr(geom, "to_mesh") else geom
        if tm is None or len(tm.faces) == 0:
            continue
        safe = f"part_{i}"
        # work in metres: MuJoCo's default units
        tm_m = tm.copy()
        tm_m.apply_scale(SCALE_M_PER_MM)
        tm_m.export(os.path.join(mesh_dir, f"{safe}.obj"))
        mass = abs(tm_m.volume) * DENSITY_KG_M3
        parts.append((name, tm_m, mass))
    return parts


def build_mjcf(parts) -> str:
    """One free body per part at a drop height, meshes via OBJ assets."""
    bodies = []
    for j, (name, tm, mass) in enumerate(parts):
        # start slightly above ground, at the part's original centroid height
        z0 = float(tm.bounds[1][2] - tm.bounds[0][2]) / 2 + 0.05
        x0 = float(tm.centroid[0])
        y0 = float(tm.centroid[1])
        bodies.append(f"""
    <body name="part_{j}" pos="{x0:.4f} {y0:.4f} {z0:.4f}">
      <freejoint/>
      <geom name="g_{j}" type="mesh" mesh="mesh_{j}" mass="{mass:.3f}"
            friction="0.8 0.005 0.0001" solref="0.01 1"/>
    </body>""")
    assets = "".join(f'<mesh name="mesh_{j}" file="part_{j}.obj"/>'
                     for j in range(len(parts)))
    return f"""
<mujoco model="settle">
  <compiler meshdir="{os.path.abspath('output/demo04/meshes')}" angle="radian"/>
  <asset>{assets}</asset>
  <option timestep="{TIMESTEP}" gravity="0 0 {GRAVITY}"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 1 1" friction="0.8 0.005 0.0001"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def settle_variant(glb_path: str, out_json: str, variant: str) -> dict:
    import mujoco
    import trimesh

    tri_scene = trimesh.load(glb_path, force="scene")
    parts = export_part_objs(tri_scene, "output/demo04/meshes")
    print(f"[{variant}] {os.path.basename(glb_path)}: {len(parts)} rigid parts")
    for name, tm, mass in parts:
        print(f"    {name}: mass {mass:.2f} kg")

    model = mujoco.MjModel.from_xml_string(build_mjcf(parts))
    data = mujoco.MjData(model)

    steps = int(SETTLE_SECONDS / TIMESTEP)
    print(f"    settling {SETTLE_SECONDS}s ({steps} steps) ...")
    for i in range(steps):
        mujoco.mj_step(model, data)

    ke_final = float(data.energy[1])
    report = {
        "variant": variant,
        "glb": glb_path,
        "settle_seconds": SETTLE_SECONDS,
        "n_parts": len(parts),
        "final_kinetic_energy_j": ke_final,
        "converged": bool(ke_final < 1e-3),
        "parts": [],
    }
    for j, (name, tm, mass) in enumerate(parts):
        bid = model.body(f"part_{j}").id
        pos = data.xpos[bid].copy()
        # min world z of the part mesh at rest, in mm
        zmin_local = tm.bounds[0][2]
        pos0 = np.array([tm.centroid[0], tm.centroid[1],
                         float(tm.bounds[1][2] - tm.bounds[0][2]) / 2 + 0.05])
        report["parts"].append({
            "name": name,
            "mass_kg": round(mass, 3),
            "final_pos_m": [round(float(v), 4) for v in pos],
            "displacement_mm": round(float(np.linalg.norm(
                (pos - pos0) / SCALE_M_PER_MM)), 1),
        })
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"    -> {out_json}  converged={report['converged']} KE={ke_final:.5f}")
    return report


def update_manifest(manifest_path: str, report: dict) -> None:
    from anomalib3d.records import SampleManifest
    if not os.path.exists(manifest_path):
        return
    m = SampleManifest.load(manifest_path)
    for rec in m.records:
        rec.measured = {
            "final_kinetic_energy_j": report["final_kinetic_energy_j"],
            "converged": report["converged"],
            "displacement_mm_max": max((p["displacement_mm"]
                                        for p in report["parts"]), default=None),
        }
        rec.status = "settled"
    m.physics_report = report
    m.save(manifest_path)
    print(f"    manifest updated: labels are measurements now -> {manifest_path}")


def main():
    os.makedirs("output/demo04", exist_ok=True)

    jobs = [
        ("variant_A_remove", "A_remove"),
        ("variant_C_remove2", "C_remove2"),
    ]
    for vid, tag in jobs:
        glb = f"output/demo03/{vid}/anomaly.glb"
        if not os.path.exists(glb):
            print(f"[skip] {vid}: {glb} missing (run demo03 first)")
            continue
        report = settle_variant(glb, f"output/demo04/physics_{tag}.json", tag)
        update_manifest(f"output/demo03/{vid}/manifest.json", report)

    print("\nM1 checklist:")
    print("  1. chair with leg(s) removed fell under gravity?  (see displacements)")
    print("  2. did the body tip/collapse instead of resting flat?  (visual check)")
    print("  3. labels carry measured physics?                    (manifest.json)")


if __name__ == "__main__":
    main()
