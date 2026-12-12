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

# ---- glTF Y-up: rotate every object +90 deg about world X, then bake ----
rot = mathutils.Matrix.Rotation(math.pi / 2, 4, "X")
for o in objs:
    o.matrix_world = rot @ o.matrix_world
    bpy.context.view_layer.update()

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
