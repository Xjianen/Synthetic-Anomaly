"""demo04 -- physics settle + report (M1). v3, three root causes fixed.

  1) UNITS: sand3d GLB export is in METRES (docs: "lengths in metres").
     The old code scaled mm->m AGAIN -> micrometre meshes -> volume 0 ->
     mass 0 -> MuJoCo rejected the bodies. No extra scaling now.
  2) Non-watertight visual meshes: mass falls back watertight -> hull -> bbox.
  3) The chair must settle as ONE rigid body (legs attached to the seat),
     not five free-falling pieces: single body + one freejoint + per-part
     geoms. Otherwise nothing can "tip as a chair".

Physics honesty note (this is a feature, not a bug): removing ONE front
leg leaves a 3-leg support triangle whose edge passes near the CoM -- a
3-legged chair is a stool and may well stand. The SIMULATOR decides; we
report the measurement. Removing BOTH back legs puts the CoM outside the
remaining support line -> certain topple. That measured difference between
"anomaly exists" and "anomaly topples" is exactly what severity labels
are made of.

Run AFTER demo03. No scipy needed (manual quaternion -> matrix).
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
DENSITY = 700.0        # kg/m^3, generic wood-ish
DROP = 0.02            # m, initial clearance so nothing starts interpenetrating
MESH_ROOT = "output/demo04/meshes"   # per-variant subdirs under here
MESH_DIR = MESH_ROOT                # set per variant in settle_variant


def load_parts(glb_path: str):
    """World-placed meshes (metres), Y-up -> Z-up corrected, hull masses.

    glTF is Y-up; trimesh loads it as-is, so the chair arrives LYING DOWN
    (its up axis on world +Y). Rotate +90 deg about X (Y->Z) so gravity
    acts along the chair's own up axis. Symptom before the fix: every
    variant 'tipped' at ~176 deg, including the intact one.

    Returns (parts, com, union_ext); parts: name/centroid/mass/vol/src/
    mesh/bmin/bmax.

    Mesh files go to a UNIQUE per-variant subdirectory: MESH_DIR is set by
    the caller (see settle_variant). Writing part_i.obj into one shared
    directory across variants caused a real bug: MuJoCo resolves meshes by
    path at compile time, and overwriting same-named OBJs between model
    builds in one process let stale geometry leak into new models (variant
    B assembled with variant C's old part_5.obj -> solver blow-up). Rule:
    NEVER reuse file paths for engine-loaded assets across builds.
    """
    import trimesh
    os.makedirs(MESH_DIR, exist_ok=True)
    scene = trimesh.load(glb_path, force="scene")
    y_up_to_z_up = trimesh.transformations.rotation_matrix(
        np.pi / 2.0, [1.0, 0.0, 0.0])          # Y -> Z, Z -> -Y

    parts = []
    for i, node in enumerate(scene.graph.nodes_geometry):
        transform, geom_name = scene.graph[node]
        tm = scene.geometry[geom_name].copy()
        if hasattr(tm, "to_mesh"):
            tm = tm.to_mesh()
        if tm is None or len(tm.faces) == 0:
            continue
        tm.apply_transform(transform)                # world placement
        tm.apply_transform(y_up_to_z_up)             # stand the object up
        centroid = np.asarray(tm.centroid, dtype=float).copy()
        b = tm.bounds.copy()                         # world bounds, metres

        vol = abs(float(tm.volume)) if tm.is_watertight else 0.0
        src = "watertight"
        if vol < 1e-7:
            vol = abs(float(tm.convex_hull.volume))
            src = "convex_hull"
        if vol < 1e-9:
            vol = float(np.prod(tm.extents))
            src = "bbox"
        mass = vol * DENSITY                         # kg

        tm.vertices = tm.vertices - centroid         # centre at own centroid
        tm.export(os.path.join(MESH_DIR, f"part_{i}.obj"))
        parts.append({"name": geom_name, "centroid": centroid,
                      "mass": mass, "vol": vol, "src": src,
                      "mesh": f"part_{i}.obj",
                      "bmin": b[0], "bmax": b[1]})

    total = sum(p["mass"] for p in parts) or 1.0
    com = np.zeros(3)
    for p in parts:
        com += p["mass"] * p["centroid"]
    com /= total
    bmin = np.min([p["bmin"] for p in parts], axis=0)
    bmax = np.max([p["bmax"] for p in parts], axis=0)
    union_ext = bmax - bmin
    return parts, com, union_ext


def build_mjcf(parts, com, union_ext) -> str:
    """One rigid body = the whole object; one geom per part mesh."""
    total_mass = sum(p["mass"] for p in parts)
    ex, ey, ez = union_ext
    ixx = max(total_mass / 12.0 * (ey ** 2 + ez ** 2), 1e-6)
    iyy = max(total_mass / 12.0 * (ex ** 2 + ez ** 2), 1e-6)
    izz = max(total_mass / 12.0 * (ex ** 2 + ey ** 2), 1e-6)

    geoms = []
    for p in parts:
        pos = p["centroid"] - com                    # body frame
        geoms.append(
            f'<geom name="g_{p["mesh"][:-4]}" type="mesh" mesh="{p["mesh"][:-4]}" '
            f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'friction="0.8 0.005 0.0001" solref="0.01 1"/>')
    assets = "".join(f'<mesh name="{p["mesh"][:-4]}" file="{p["mesh"]}"/>'
                     for p in parts)
    body_pos = com + np.array([0.0, 0.0, DROP])
    return f"""
<mujoco model="settle">
  <compiler meshdir="{os.path.abspath(MESH_DIR)}" angle="radian"/>
  <asset>{assets}</asset>
  <option timestep="{TIMESTEP}" gravity="0 0 {GRAVITY}"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 1 1" friction="0.8 0.005 0.0001"/>
    <body name="assembly" pos="{body_pos[0]:.5f} {body_pos[1]:.5f} {body_pos[2]:.5f}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{total_mass:.4f}"
                diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>
      {''.join(geoms)}
    </body>
  </worldbody>
</mujoco>"""


def quat_to_mat(q) -> np.ndarray:
    """MuJoCo quaternion [w,x,y,z] -> rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def settle_variant(glb_path: str, out_json: str, variant: str) -> dict:
    import mujoco

    global MESH_DIR
    MESH_DIR = os.path.join(MESH_ROOT, variant)   # unique dir per variant
    parts, com, union_ext = load_parts(glb_path)
    total_mass = sum(p["mass"] for p in parts)
    print(f"[{variant}] {os.path.basename(glb_path)}: {len(parts)} parts, "
          f"total {total_mass:.2f} kg")
    for p in parts:
        print(f"    {p['name']}: {p['src']} volume {p['vol'] * 1e6:,.0f} cm^3 "
              f"-> {p['mass']:.2f} kg")
    print(f"    CoM (world, m): [{com[0]:.3f} {com[1]:.3f} {com[2]:.3f}]")

    model = mujoco.MjModel.from_xml_string(build_mjcf(parts, com, union_ext))
    data = mujoco.MjData(model)

    steps = int(SETTLE_SECONDS / TIMESTEP)
    print(f"    settling {SETTLE_SECONDS}s ({steps} steps) ...")
    for _ in range(steps):
        mujoco.mj_step(model, data)

    ke = float(data.energy[1])
    bid = model.body("assembly").id
    pos = data.xpos[bid].copy()                     # body origin = CoM
    R = quat_to_mat(data.xquat[bid])

    tilt_deg = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
    com_drift_xy_mm = float(np.linalg.norm(pos[:2] - com[:2]) * 1000.0)
    tipped = bool(tilt_deg > 25.0 or com_drift_xy_mm > 120.0)

    report = {
        "variant": variant,
        "glb": glb_path,
        "settle_seconds": SETTLE_SECONDS,
        "n_parts": len(parts),
        "total_mass_kg": round(total_mass, 3),
        "final_kinetic_energy_j": round(ke, 6),
        "converged": bool(ke < 1e-3),
        "tilt_deg": round(tilt_deg, 1),
        "com_drift_xy_mm": round(com_drift_xy_mm, 1),
        "tipped": tipped,
        "parts": [],
    }
    for p in parts:
        final = pos + R @ (p["centroid"] - com)
        disp_mm = float(np.linalg.norm(final - p["centroid"]) * 1000.0)
        report["parts"].append({
            "name": p["name"],
            "mass_kg": round(p["mass"], 3),
            "displacement_mm": round(disp_mm, 1),
            "final_pos_m": [round(float(v), 4) for v in final],
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"    -> {out_json}")
    print(f"    converged={report['converged']}  tilt={report['tilt_deg']}deg  "
          f"com_drift={report['com_drift_xy_mm']}mm  tipped={tipped}")
    return report


def update_manifest(manifest_path: str, report: dict) -> None:
    from anomalib3d.records import SampleManifest
    if not os.path.exists(manifest_path):
        return
    m = SampleManifest.load(manifest_path)
    for rec in m.records:
        rec.measured = {
            "converged": report["converged"],
            "tilt_deg": report["tilt_deg"],
            "com_drift_xy_mm": report["com_drift_xy_mm"],
            "tipped": report["tipped"],
            "total_mass_kg": report["total_mass_kg"],
        }
        rec.status = "settled"
    m.physics_report = report
    m.save(manifest_path)
    print(f"    manifest updated with measurements -> {manifest_path}")


def main():
    os.makedirs("output/demo04", exist_ok=True)
    jobs = [
        ("variant_A_remove", "A_remove"),
        ("variant_C_remove_rear", "C_remove_rear"),
        ("variant_B_misalign", "B_misalign"),
    ]
    for vid, tag in jobs:
        glb = f"output/demo03/{vid}/anomaly.glb"
        if not os.path.exists(glb):
            print(f"[skip] {vid}: {glb} missing (run demo03 first)")
            continue
        report = settle_variant(glb, f"output/demo04/physics_{tag}.json", tag)
        update_manifest(f"output/demo03/{vid}/manifest.json", report)

    print("\nM1 verification (physics-honest expectations):")
    print("  A) 1 front leg removed: 3 legs = a stool; CoM sits near the")
    print("     support-triangle edge -> the SIMULATOR decides stand vs tip.")
    print("  C) 1 rear leg removed: back panel biases CoM backward; the")
    print("     simulator decides stand-vs-tip across that support edge.")
    print("  B) misaligned back panel: small settle only, anomaly preserved.")
    print("  Lesson: 'missing part' != 'falls over'. The measured difference")
    print("  between the two is what our severity labels are made of.")


if __name__ == "__main__":
    main()
