"""Offline unit test for anomalib3d/sandbox.py (custom LLM operators).

Run locally; no sand3d/mujoco needed.

Checks:
  S1  benign claw-tooth source compiles + runs + returns blocks
  S2  imports / eval / open / dunder / unknown calls all REJECTED
  S3  infinite loop -> TimeoutError via the trace watchdog
  S4  runtime error inside build -> SandboxError with message
  S5  register -> disk artifact (.py + .json + sha256) -> load replay
  S6  junk names rejected by the registry
  S7  too-long source rejected
"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from anomalib3d import sandbox

FAIL = 0
CTX = {"part": "tabletop", "category": "table", "orient": "horizontal",
       "w": 900, "d": 600, "h": 35, "x": 0, "y": 0, "z": 720}


def check(cond, label):
    global FAIL
    if cond:
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}")


def expect_reject(src, label):
    try:
        sandbox.compile_custom_source(src)
        check(False, f"rejected: {label}")
    except sandbox.SandboxError:
        check(True, f"rejected: {label}")


print("== S1: benign custom op (notched slab) ==")
GOOD = '''
def build(ctx):
    blocks = []
    w, d, h = ctx["w"], ctx["d"], ctx["h"]
    x, y, z = ctx["x"], ctx["y"], ctx["z"]
    # keep the slab minus a triangular corner: 3 notched strips
    n = 4
    tooth = 60.0
    for i in range(n):
        seg = w / n
        bx = x - w / 2 + seg * i + seg / 2
        dd = d - tooth * (n - i) / n
        blocks.append({"w": seg, "d": dd, "h": h,
                       "x": bx, "y": y + tooth * (n - i) / 2 / n, "z": z})
    return blocks
'''
blocks = sandbox.run_custom_op(GOOD, CTX)
check(len(blocks) == 4 and all("w" in b for b in blocks),
      f"custom op returned {len(blocks)} blocks")

print("== S2: AST whitelist rejections ==")
expect_reject("import os\ndef build(ctx):\n    return []", "import os")
expect_reject("from math import sqrt\ndef build(ctx):\n    return []",
              "from-import")
expect_reject("def build(ctx):\n    return [eval('1+1')]", "eval call")
expect_reject("def build(ctx):\n    return open('x')", "open call")
expect_reject("def build(ctx):\n    return ctx.__class__", "dunder attr")
expect_reject("def build(ctx):\n    return unknown_fn(ctx)", "unknown fn")
expect_reject("def build(ctx):\n    return os.system('ls')", "attr call")
expect_reject("def build(ctx):\n    return [ctx.w]", "attr on ctx dict")
expect_reject("x = 1\ndef build(ctx):\n    global x\n    return []",
              "global stmt")
expect_reject("def build(ctx):\n    return bytearray(b'x')", "bytearray")

print("== S3: infinite loop -> timeout ==")
LOOP = '''
def build(ctx):
    i = 0
    while True:
        i = i + 1
    return []
'''
try:
    sandbox.run_custom_op(LOOP, CTX, timeout_s=0.3)
    check(False, "infinite loop timed out")
except TimeoutError:
    check(True, "infinite loop timed out")

print("== S4: runtime error -> SandboxError ==")
try:
    sandbox.run_custom_op("def build(ctx):\n    return 1 / 0\n", CTX)
    check(False, "runtime error wrapped")
except sandbox.SandboxError as e:
    check("ZeroDivisionError" in str(e), f"runtime error wrapped: {e}")

print("== S5: register / replay ==")
tmp = tempfile.mkdtemp(prefix="sandbox_test_")
try:
    ref = sandbox.register_custom(tmp, "claw_tooth", GOOD)
    check(ref == "custom:claw_tooth", "register returns custom:<name>")
    check(os.path.exists(os.path.join(tmp, "custom_ops", "claw_tooth.py"))
          and os.path.exists(os.path.join(tmp, "custom_ops",
                                          "claw_tooth.json")),
          "artifacts on disk (.py + .json)")
    src2 = sandbox.load_custom(tmp, ref)
    blocks2 = sandbox.run_custom_op(src2, CTX)
    check(blocks == blocks2, "replay produces identical blocks")
    check(sandbox.list_custom(tmp) == ["claw_tooth"], "list_custom")
    # tamper with the saved file -> replay must still re-validate OK
    with open(os.path.join(tmp, "custom_ops", "claw_tooth.py"), "w",
              encoding="utf-8") as f:
        f.write("import shutil\ndef build(ctx):\n    return []\n")
    try:
        sandbox.load_custom(tmp, ref)
        check(False, "tampered replay rejected")
    except sandbox.SandboxError:
        check(True, "tampered replay rejected")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("== S6: bad registry names ==")
for nm in ("", "1abc", "has space", "UPPER", "a" * 40):
    try:
        sandbox.register_custom(tempfile.mkdtemp(), nm, GOOD)
        check(False, f"name rejected: {nm!r}")
    except sandbox.SandboxError:
        check(True, f"name rejected: {nm!r}")

print("== S7: source length cap ==")
try:
    sandbox.compile_custom_source("#" * 5000 + "\ndef build(ctx):\n"
                                 "    return []\n")
    check(False, "oversized source rejected")
except sandbox.SandboxError:
    check(True, "oversized source rejected")

print()
if FAIL:
    print(f"FAILED: {FAIL} checks")
    sys.exit(1)
print("ALL CHECKS PASSED")
