"""demo01 -- environment self-check. Run this FIRST on the server.

Checks, in order:
  1. python version (3.13 or 3.11, never 3.12 -- no bpy wheel)
  2. sand3d importable, reports its bundled bpy version
  3. mujoco importable (needed from demo04 on)
  4. trimesh importable (needed for physics measurements)
  5. writes a tiny object -> proves the Blender kernel actually works

Exit code 0 = all good; any FAIL = fix before running other demos.
"""
import sys


def _check(name: str, fn) -> bool:
    try:
        ok, info = fn()
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        return False


def main() -> int:
    ok = True

    def pyver():
        v = sys.version_info
        good = v.major == 3 and v.minor in (11, 13)
        return good, f"{v.major}.{v.minor}.{v.micro} (need 3.11 or 3.13, NOT 3.12)"
    ok &= _check("python", pyver)

    def has_sand3d():
        import sand3d
        return True, f"sand3d {getattr(sand3d, '__version__', '?')} at {sand3d.__file__}"
    ok &= _check("sand3d", has_sand3d)

    def has_bpy():
        import bpy
        return True, f"bpy (Blender as module) {bpy.app.version_string}"
    ok &= _check("bpy kernel", has_bpy)

    def has_mujoco():
        import mujoco
        return True, f"mujoco {mujoco.__version__}"
    ok &= _check("mujoco", has_mujoco)

    def has_trimesh():
        import trimesh
        return True, f"trimesh {trimesh.__version__}"
    ok &= _check("trimesh", has_trimesh)

    def build_smoke():
        import sand3d as s3d
        cube = s3d.box("smoke_cube", w=10, d=10, h=10)
        s3d.export(cube, "output/demo01/smoke_cube.glb")
        return True, "built+exported output/demo01/smoke_cube.glb"
    ok &= _check("build smoke test", build_smoke)

    print("\n" + ("ALL CHECKS PASSED -- proceed to demo02" if ok
                  else "SOME CHECKS FAILED -- fix the FAIL lines above first"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
