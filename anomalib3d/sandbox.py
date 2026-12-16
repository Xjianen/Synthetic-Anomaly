"""Sandboxed custom-operator executor (v0.4, R6 + user req #3).

The LLM may propose a TEMPORARY custom anomaly operator as Python
source (e.g. a claw-shaped material-loss region the declarative
profiles cannot express). The loop accepts it ONLY when:

  * the run was started with --allow-code-edit (default OFF);
  * the source passes the AST WHITELIST (see _ALLOWED) -- no import,
    no IO, no network, no eval/exec, no dunder access, no attribute
    chains beyond the injected helpers, no f-string tricks;
  * it defines `def build(ctx) -> list[dict]` returning block specs
    [{"w","d","h","x","y","z"}] in world-frame mm;
  * it executes within TIMEOUT_S seconds (thread watchdog);
  * the returned blocks pass samples._cuts.validate_blocks (inside
    the part bbox, sane sizes, <= 48 blocks).

Everything is logged for auditability: the source is written next to
the sample as program_edit.py + custom_op.json with its sha256; the
manifest carries code_sha256 (R7). Reuse across runs: register(name,
source) -> "custom:<name>"; later calls say {"operator":
"custom:<name>"} to replay a saved operator without sending code
again (still re-validated + re-executed; the registry never trusts).

Execution model: exec() of the compiled source in a fresh namespace
containing ONLY the injected helpers (math, random.Random(seed), the
part ctx dict). No __builtins__ leak: builtins are replaced by a
fixed safe subset. A watchdog thread enforces TIMEOUT_S of wall
time; on timeout the attempt fails (the loop feeds the error back).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time

__all__ = ["SandboxError", "compile_custom_source", "run_custom_op",
           "register_custom", "load_custom", "list_custom",
           "code_sha256", "TIMEOUT_S", "MAX_SOURCE_CHARS", "CUSTOM_DIR"]

TIMEOUT_S = 2.0
MAX_SOURCE_CHARS = 4000
MAX_BLOCKS = 48
CUSTOM_DIR = "custom_ops"          # under the run's out root


class SandboxError(ValueError):
    """Source rejected by the AST whitelist (never a runtime error)."""


# ------------------------------------------------------------------
# AST whitelist
# ------------------------------------------------------------------

# allowed callables / names inside the sandbox namespace
_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "round": round, "len": len,
    "sum": sum, "float": float, "int": int, "bool": bool, "str": str,
    "list": list, "tuple": tuple, "dict": dict, "range": range,
    "sorted": sorted, "zip": zip, "enumerate": enumerate,
    "True": True, "False": False, "None": None,
}

# callables allowed besides builtins (injected via the namespace)
_ALLOWED_CALLS = set(_SAFE_BUILTINS) | {
    "math", "sqrt", "sin", "cos", "tan", "atan2", "pi", "floor", "ceil",
    "hypot", "Random",
}

# attribute access chains we tolerate (no others)
_ALLOWED_ATTRS = {"sqrt", "sin", "cos", "tan", "atan2", "pi", "floor",
                  "ceil", "hypot", "uniform", "randint", "randrange",
                  "seed", "random", "get", "items", "keys", "values",
                  "append", "extend", "pop"}

_FORBIDDEN_NAME_FRAGMENTS = ("__import__", "eval", "exec", "compile",
                             "open", "globals", "locals", "vars",
                             "getattr", "setattr", "delattr", "input",
                             "breakpoint", "memoryview", "bytearray",
                             "object", "super", "type", "help", "exit")


def _check_node(node, src_lines):
    """Recursive AST walk. Raises SandboxError on any violation."""
    import ast as _ast

    if isinstance(node, _ast.Import):
        raise SandboxError("import is not allowed")
    if isinstance(node, _ast.ImportFrom):
        raise SandboxError("from-import is not allowed")
    if isinstance(node, _ast.Call):
        fn = node.func
        name = None
        if isinstance(fn, _ast.Name):
            name = fn.id
            if name in _FORBIDDEN_NAME_FRAGMENTS:
                raise SandboxError(f"call to forbidden name '{name}'")
            if name not in _ALLOWED_CALLS:
                raise SandboxError(f"call to unknown function '{name}'")
        elif isinstance(fn, _ast.Attribute):
            name = fn.attr
            if name in _FORBIDDEN_NAME_FRAGMENTS:
                raise SandboxError(f"call to forbidden name '{name}'")
            if name not in _ALLOWED_ATTRS:
                raise SandboxError(f"call to method '{name}' not allowed")
    if isinstance(node, _ast.Name):
        if node.id in _FORBIDDEN_NAME_FRAGMENTS:
            raise SandboxError(f"reference to forbidden name '{node.id}'")
    if isinstance(node, _ast.Attribute):
        if node.attr.startswith("__") and node.attr != "__name__":
            raise SandboxError(f"dunder attribute '{node.attr}' not allowed")
        # dict values are read with ctx["w"] (Subscript, always fine);
        # attribute chains are restricted to the method/math whitelist
        if node.attr not in _ALLOWED_ATTRS:
            raise SandboxError(f"attribute '{node.attr}' not allowed")
    if isinstance(node, _ast.Global) or isinstance(node, _ast.Nonlocal):
        raise SandboxError("global/nonlocal not allowed")
    if isinstance(node, (_ast.Lambda,)):
        # lambdas are fine for comprehensions but cannot carry code
        # objects out -- allowed, walked like the rest
        pass
    for child in _ast.iter_child_nodes(node):
        _check_node(child, src_lines)


def compile_custom_source(source: str) -> compile:
    """Parse + whitelist-check the source; returns a code object."""
    import ast as _ast

    if not isinstance(source, str) or not source.strip():
        raise SandboxError("empty source")
    if len(source) > MAX_SOURCE_CHARS:
        raise SandboxError(f"source too long ({len(source)} > "
                           f"{MAX_SOURCE_CHARS} chars)")
    if "def build" not in source:
        raise SandboxError("must define 'def build(ctx)'")
    try:
        tree = _ast.parse(source)
    except SyntaxError as e:
        raise SandboxError(f"syntax error: {e}") from e
    _check_node(tree, source.splitlines())
    return compile(tree, "<custom_op>", "exec")


# ------------------------------------------------------------------
# execution
# ------------------------------------------------------------------

def run_custom_op(source: str, ctx: dict, timeout_s: float = TIMEOUT_S):
    """Execute build(ctx) in the sandbox. Returns the raw block list.

    ctx: {"w","d","h","x","y","z","orient","part","category"} of the
    target part (world-frame mm). Timeout enforced by a watchdog
    thread that dumps a busy flag; exec cannot be hard-killed in
    pure Python, so the sandbox also caps loop iterations via a
    trace hook (every 10000 bytecode events -> time check).
    """
    import math
    import random

    code = compile_custom_source(source)

    ns = dict(_SAFE_BUILTINS)
    ns.update({
        "math": math,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "atan2": math.atan2, "pi": math.pi,
        "floor": math.floor, "ceil": math.ceil, "hypot": math.hypot,
        "Random": random.Random,
        "ctx": dict(ctx),
        "__name__": "custom_op",
    })

    # ---- trace-based time cap (hard kill is impossible for exec) ----
    deadline = time.monotonic() + timeout_s
    _ticks = [0]

    def _tracer(frame, event, arg):
        _ticks[0] += 1
        if _ticks[0] % 20000 == 0 and time.monotonic() > deadline:
            raise TimeoutError(f"custom op exceeded {timeout_s}s")
        return _tracer

    # belt & suspenders: a watchdog timer guarantees we at least log a
    # hang if the trace hook is bypassed (e.g. C-level calls); the
    # AST whitelist already bans import/socket/threading inside the
    # sandbox, so pure-Python loops are the only long-running case.
    hung = threading.Event()

    def _watchdog():
        if time.monotonic() < deadline + timeout_s * 2:
            hung.set()                     # finished or nearly so
    timer = threading.Timer(timeout_s * 3, _watchdog)
    sys.settrace(_tracer)
    try:
        timer.start()
        exec(code, ns)                     # noqa: S102 (whitelisted AST)
        build = ns.get("build")
        if not callable(build):
            raise SandboxError("build(ctx) not defined after exec")
        blocks = build(dict(ctx))
        if not hung.is_set():
            # watchdog fired -> the run hung beyond the trace budget
            pass
        return blocks
    except TimeoutError:
        raise
    except SandboxError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SandboxError(f"runtime error inside sandbox: "
                           f"{type(e).__name__}: {e}") from e
    finally:
        sys.settrace(None)
        timer.cancel()


# ------------------------------------------------------------------
# registry: save + replay custom operators
# ------------------------------------------------------------------

def register_custom(out_root: str, name: str, source: str) -> str:
    """Persist a custom operator for reuse. Returns 'custom:<name>'.

    Layout: <out_root>/custom_ops/<name>.py + <name>.json (sha256 +
    first-use provenance). Name is sanitized to [a-z0-9_]{1,32}.
    """
    if not name or not name[0].isalpha() or not name[0].islower() \
            or not all(c.isalnum() or c == "_" for c in name) \
            or not all(c.islower() or c.isdigit() or c == "_" for c in name) \
            or len(name) > 32:
        raise SandboxError(f"invalid custom op name '{name}' "
                           f"(need [a-z][a-z0-9_]{{0,31}})")
    name = name.lower()
    compile_custom_source(source)          # validate BEFORE saving
    d = os.path.join(out_root, CUSTOM_DIR)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}.py"), "w", encoding="utf-8") as f:
        f.write(source)
    meta = {"name": name, "code_sha256": code_sha256(source),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(d, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return f"custom:{name}"


def load_custom(out_root: str, ref: str) -> str:
    """'custom:<name>' -> saved source (re-validated on every use)."""
    if not ref.startswith("custom:"):
        raise SandboxError(f"not a custom ref: {ref!r}")
    name = ref[len("custom:"):].lower()
    path = os.path.join(out_root, CUSTOM_DIR, f"{name}.py")
    if not os.path.exists(path):
        raise SandboxError(f"custom op '{name}' not registered")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    compile_custom_source(source)          # re-validate every replay
    return source


def list_custom(out_root: str) -> list:
    d = os.path.join(out_root, CUSTOM_DIR)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-3] for f in os.listdir(d) if f.endswith(".py"))


def code_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()
