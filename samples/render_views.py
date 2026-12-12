"""Blender rendering: multi-view turntable renders of a GLB.

Shells out to the server's Blender (CLI background mode) -- no bpy import
needed on our side, any Blender 3.x/4.x works:

    blender --background --python render_views.py -- in.glb out_dir n

Renders n equally spaced azimuth views at a fixed elevation plus one
hero 3/4 high view. Transparent background, neutral studio lighting.

Blender-version hardened details:
  * glTF importer places objects under a scene root; we walk ALL mesh
    objects, no name assumptions.
  * Y-up correction uses object-level matrix math (bpy.ops.transform
    needs an operator context that is fragile in --background).
  * Camera aims with to_track_quat (works everywhere).
  * CYCLES if available, else EEVEE fallback (set FSR_RENDER_ENGINE
    env var to force either).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile


RENDER_SCRIPT = r'''
import bpy, sys, os, math
import mathutils

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out_dir, n = argv[0], argv[1], int(argv[2])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)

objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not objs:
    raise SystemExit("no meshes imported")

# NOTE: NO manual Y-up rotation here. Blender's glTF importer converts
# Y-up -> Z-up on import already (verified with Blender 4.3: extents
# after import are Z-tall, bottom at z=0). The old manual rotation was
# a double-fix that tipped the objects over -- the camera then orbited
# a lying-down object (looked like orbiting the wrong axis).

# ---- materials: procedural wood + plastic palette per object ----
# sand3d exports raw meshes without materials -> gray renders. Give
# every object a deterministic colored material (hash of its name) so
# part boundaries are VISIBLE in renders (part-level data needs it).
import hashlib
palette = [
    (0.72, 0.55, 0.35), (0.45, 0.32, 0.20), (0.60, 0.48, 0.30),   # woods
    (0.55, 0.58, 0.60), (0.35, 0.42, 0.50),                       # greys/blues
    (0.70, 0.40, 0.30), (0.40, 0.52, 0.38),                       # rust/green
]
for i, o in enumerate(objs):
    h = int(hashlib.md5(o.name.encode()).hexdigest(), 16)
    col = palette[(h + i) % len(palette)]
    mat = bpy.data.materials.new(name=f"m_{o.name[:40]}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*col, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
    o.data.materials.clear()
    o.data.materials.append(mat)

def frame_bounds():
    bb = []
    for o in objs:
        for c in o.bound_box:
            bb.append(o.matrix_world @ mathutils.Vector(c))
    lo = mathutils.Vector((min(v.x for v in bb), min(v.y for v in bb),
                           min(v.z for v in bb)))
    hi = mathutils.Vector((max(v.x for v in bb), max(v.y for v in bb),
                           max(v.z for v in bb)))
    return lo, hi

lo, hi = frame_bounds()
cx, cy, cz = (lo + hi) / 2.0
r = max((hi - lo).length, 0.5) * 1.1            # bounding sphere, floored

scene = bpy.context.scene
engine = os.environ.get("FSR_RENDER_ENGINE", "CYCLES")
try:
    scene.render.engine = engine
except Exception:
    scene.render.engine = "BLENDER_EEVEE"
if scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
    scene.cycles.samples = 32
    scene.cycles.device = "CPU"          # headless-safe default
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.film_transparent = True

# ---- shadow-catcher ground: contact shadows, background stays transparent ----
bpy.ops.mesh.primitive_plane_add(size=r * 6, location=(cx, cy, lo.z - 0.002))
ground = bpy.context.active_object
ground.name = "ground_shadow"
if scene.render.engine == "CYCLES":
    # native Cycles shadow catcher: material transparent + catches shadows
    gmat = bpy.data.materials.new("shadow_only")
    gmat.use_nodes = True
    for n_ in list(gmat.node_tree.nodes):
        if n_.type == "BSDF_PRINCIPLED":
            gmat.node_tree.nodes.remove(n_)
    trans = gmat.node_tree.nodes.new("ShaderNodeBsdfTransparent")
    out_ = gmat.node_tree.nodes.get("Material Output")
    gmat.node_tree.links.new(trans.outputs["BSDF"], out_.inputs["Surface"])
    ground.data.materials.append(gmat)
    ground.is_shadow_catcher = True
else:
    # EEVEE: plain light ground works well enough (solid backdrop)
    gmat = bpy.data.materials.new("ground_plane")
    gmat.use_nodes = True
    b_ = gmat.node_tree.nodes.get("Principled BSDF")
    if b_:
        b_.inputs["Base Color"].default_value = (0.85, 0.85, 0.85, 1.0)
    ground.data.materials.append(gmat)

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 50

def add_light(name, kind, energy, loc):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    if kind == "AREA":
        ld.size = r * 2
    lo_ = bpy.data.objects.new(name, ld)
    lo_.location = loc
    scene.collection.objects.link(lo_)

add_light("key", "AREA", 800, (cx - r * 1.5, cy - r * 1.5, cz + r * 2.5))
add_light("fill", "AREA", 300, (cx + r * 2.0, cy + r * 1.5, cz + r * 1.5))

azimuths = [i * 360.0 / n for i in range(n)]
elevations = [22.0] * n
names = [f"view_{i:02d}" for i in range(n)]

os.makedirs(out_dir, exist_ok=True)
renders = 0
for az, el, nm in zip(azimuths, elevations, names):
    a, e = math.radians(az), math.radians(el)
    d = r * 3.0
    cam.location = (cx + d * math.cos(e) * math.cos(a),
                    cy + d * math.cos(e) * math.sin(a),
                    cz + d * math.sin(e))
    direction = mathutils.Vector((cx, cy, cz)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(out_dir, f"{nm}.png")
    bpy.ops.render.render(write_still=True)
    renders += 1

# hero 3/4 high view
a, e = math.radians(45.0), math.radians(55.0)
d = r * 3.0
cam.location = (cx + d * math.cos(e) * math.cos(a),
                cy + d * math.cos(e) * math.sin(a),
                cz + d * math.sin(e))
direction = mathutils.Vector((cx, cy, cz)) - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = os.path.join(out_dir, "hero.png")
bpy.ops.render.render(write_still=True)
renders += 1

print("FSR_RENDERED", renders)
'''


def render_views(glb_path: str, out_dir: str, n_views: int = 4,
                 blender_bin: str = "blender") -> list:
    """Shell out to Blender. Returns list of rendered PNG paths.

    Raises RuntimeError on failure (message carries Blender's stderr
    tail so the caller can log it). Missing Blender is also a hard
    error -- rendering IS part of the sample contract (M2+).
    """
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as tf:
        tf.write(RENDER_SCRIPT)
        script = tf.name
    try:
        cmd = [blender_bin, "--background", "--python", script, "--",
               os.path.abspath(glb_path), os.path.abspath(out_dir),
               str(n_views)]
        print(f"  [render] {os.path.basename(glb_path)} -> "
              f"{os.path.basename(out_dir.rstrip('/'))}/ ({n_views}+1 views)")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(r.stdout[-1500:])
            print(r.stderr[-1500:])
            raise RuntimeError("blender render failed "
                               f"(rc={r.returncode}) for {glb_path}")
        outs = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
        if not outs:
            raise RuntimeError(f"blender ok but no PNGs in {out_dir}")
        return [os.path.join(out_dir, f) for f in outs]
    finally:
        os.unlink(script)


def blender_available(blender_bin: str = "blender") -> bool:
    """Probe once so a whole batch can skip rendering gracefully."""
    try:
        r = subprocess.run([blender_bin, "--version"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    # python -m samples.render <glb> <out_dir> [n] [blender_bin]
    paths = render_views(sys.argv[1], sys.argv[2],
                         int(sys.argv[3]) if len(sys.argv) > 3 else 4,
                         sys.argv[4] if len(sys.argv) > 4 else "blender")
    for p in paths:
        print(p)
