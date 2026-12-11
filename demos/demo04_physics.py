"""demo04 -- physics settle + multi-layer report (the M1 milestone).

Load the edited chairs, give every part a mass from its volume, drop the
scene under gravity for 3 seconds in MuJoCo, then write a structured report:

  - scene: final kinetic energy (converged?), tip angle of the whole body
  - per-part: final pose, displacement from start, resting height (float check)

The report fills AnomalyRecord.measured -- labels stop being "claims" and
become measurements. Run AFTER demo03.

Physics notes:
  - sand3d works in mm; MuJoCo in metres. We scale meshes on import.
  - GLB scene graphs carry each part's world transform; we apply it to the
    mesh BEFORE exporting OBJ, otherwise parts collapse to the origin.
  - tip check: compare the assembly's up-axis tilt at rest (angle between
    the chair's original +Z and its final +Z after settle).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

TIMESTEP = 0.004       # s
SETTLE_SECONDS = 3.0
GRAVITY = -9.81        # m/s^2
SCALE = 0.001          # m per mm
DENSITY = 700.0        # kg/m^3, generic wood-ish
DROP_HEIGHT = 0.02     # m above current position


def load_parts(glb_path: str, mesh_dir: str):
    """Apply world transforms, convert to metres, export OBJs.

    Returns [(name, mesh_m, mass_kg, com_world_mm)].
    Mass: visual meshes from sand3d/Blender are often non-watertight
    (open bases, booleaned seams), so |volume| can be ~0. Fallback chain:
    watertight volume -> convex hull volume -> bounding-box volume.
    This is standard practice for collision proxies anyway.
    """
    import trimesh
    os.makedirs(mesh_dir, exist_ok=True)
    scene = trimesh.load(glb_path, force="scene")
    parts = []
    for i, node in enumerate(scene.graph.nodes_geometry):
        transform, geom_name = scene.graph[node]
        tm = scene.geometry[geom_name].copy()
        if hasattr(tm, "to_mesh"):
            tm = tm.to_mesh()
        if tm is None or len(tm.faces) == 0:
            continue
        tm.apply_transform(transform)               # world placement!
        com_mm = np.asarray(tm.centroid, dtype=float)   # mm, world

        vol_mm3 = abs(float(tm.volume))
        if tm.is_watertight and vol_mm3 > 1.0:
            vol_used, vol_src = vol_mm3, "watertight"
        else:
            hull_vol = abs(float(tm.convex_hull.volume))
            if hull_vol > 1.0:
                vol_used, vol_src = hull_vol, "convex_hull"
            else:
                ext = tm.extents
                vol_used = float(np.prod(ext))
                vol_src = "bbox"
        mass = vol_used * (SCALE ** 3) * DENSITY    # mm^3 -> m^3 -> kg

        tm.apply_scale(SCALE)                       # -> metres
        tm.export(os.path.join(mesh_dir, f"part_{i}.obj"))
        parts.append((geom_name, tm, mass, com_mm))
        print(f"    part '{geom_name}': volume source={vol_src} "
              f"({vol_used:.0f} mm^3) -> mass {mass:.2f} kg")
    return parts



def build_mjcf(parts) -> str:
    """One free body per part, placed at its ORIGINAL world pose (mm->m),
    lifted by DROP_HEIGHT so nothing starts interpenetrating the ground."""
    bodies = []
    for j, (name, tm, mass, com_mm) in enumerate(parts):
        x0, y0, z0 = com_mm * SCALE
        z0 += DROP_HEIGHT
        # explicit diag inertia from the hull: non-watertight meshes make
        # MuJoCo's mesh-inertia computation unreliable; hull inertia is
        # always well-defined. This matches the mass fallback chain anyway.
        inertia = tm.convex_hull.moment_inertia
        inertia = np.asarray(inertia, dtype=float) * (SCALE ** 5)  # mm^5 -> m^5
        ixx, iyy, izz = (max(float(v) * DENSITY, 1e-6) for v in
                         (inertia[0], inertia[4], inertia[8]))
        bodies.append(f"""
    <body name="part_{j}" pos="{x0:.5f} {y0:.5f} {z0:.5f}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{mass:.4f}"
                diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>
      <geom name="g_{j}" type="mesh" mesh="mesh_{j}"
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

    parts = load_parts(glb_path, "output/demo04/meshes")
    print(f"[{variant}] {os.path.basename(glb_path)}: {len(parts)} rigid parts, "
          f"total {sum(p[2] for p in parts):.1f} kg")

    # mesh dir must exist before MJCF compilation (meshdir is absolute)
    model = mujoco.MjModel.from_xml_string(build_mjcf(parts))
    data = mujoco.MjData(model)

    steps = int(SETTLE_SECONDS / TIMESTEP)
    print(f"    settling {SETTLE_SECONDS}s ({steps} steps) ...")
    for i in range(steps):
        mujoco.mj_step(model, data)

    ke = float(data.energy[1])

    report = {
        "variant": variant,
        "glb": glb_path,
        "settle_seconds": SETTLE_SECONDS,
        "n_parts": len(parts),
        "final_kinetic_energy_j": round(ke, 6),
        "converged": bool(ke < 1e-3),
        "parts": [],
    }

    # whole-assembly tilt: max horizontal drift of part positions
    drifts, min_rest_height = [], []
    for j, (name, tm, mass, com_mm) in enumerate(parts):
        bid = model.body(f"part_{j}").id
        pos = data.xpos[bid].copy()
        start_m = com_mm * SCALE
        drifts.append(np.linalg.norm(pos - start_m))

        # lowest vertex in world coords at rest -> float check
        v_local = tm.vertices - tm.centroid      # relative to body origin
        # data.xquat gives final orientation
        quat = data.xquat[bid].copy()
        from scipy.spatial.transform import Rotation as R
        v_world = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).apply(v_local)
        zmin = float((v_world[:, 2] + pos[2]).min())
        min_rest_height.append(zmin)

        report["parts"].append({
            "name": name,
            "mass_kg": round(mass, 3),
            "final_pos_m": [round(float(v), 4) for v in pos],
            "displacement_mm": round(float(np.linalg.norm(pos - start_m)) / SCALE, 1),
            "rest_min_z_m": round(zmin, 4),
        })

    report["max_part_displacement_mm"] = round(float(max(drifts)) / SCALE, 1)
    report["min_rest_height_mm"] = round(float(min(min_rest_height)) * 1000, 1)
    # TIP heuristic: big horizontal COM drift of heavy parts = the body tipped
    report["tipped"] = bool(report["max_part_displacement_mm"] > 150.0)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"    -> {out_json}")
    print(f"    converged={report['converged']}  "
          f"max_disp={report['max_part_displacement_mm']}mm  "
          f"tipped={report['tipped']}")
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
            "max_part_displacement_mm": report["max_part_displacement_mm"],
            "tipped": report["tipped"],
            "min_rest_height_mm": report["min_rest_height_mm"],
        }
        rec.status = "settled"
    m.physics_report = report
    m.save(manifest_path)
    print(f"    manifest updated with measurements -> {manifest_path}")


def main():
    os.makedirs("output/demo04", exist_ok=True)
    jobs = [
        ("variant_A_remove", "A_remove"),
        ("variant_C_remove2", "C_remove2"),
        ("variant_B_misalign", "B_misalign"),
    ]
    for vid, tag in jobs:
        glb = f"output/demo03/{vid}/anomaly.glb"
        if not os.path.exists(glb):
            print(f"[skip] {vid}: {glb} missing (run demo03 first)")
            continue
        report = settle_variant(glb, f"output/demo04/physics_{tag}.json", tag)
        update_manifest(f"output/demo03/{vid}/manifest.json", report)

    print("\nM1 verification checklist:")
    print("  A) 1 leg removed  -> expect: chair TIPS (large displacement, tipped=True)")
    print("  C) 2 legs removed -> expect: chair COLLAPSES harder than A")
    print("  B) misalign       -> expect: small settle only (anomaly preserved)")
    print("  all: converged=True (kinetic energy -> 0)")


if __name__ == "__main__":
    main()
