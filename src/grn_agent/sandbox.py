"""Sandbox for LLM-written analysis code (extra E5).

Code runs in a bubblewrap (`bwrap`) container:
- filesystem: only the Python environment (read-only), system libraries (read-only) and
  the task's workspace (`/work`; inputs read-only under /work/input, outputs in
  /work/out). The project folder (with the scoring data), `.env` and the home directory
  are not mounted.
- no network, no shared PID/IPC namespace, empty environment (no API keys).
- limits: address space, CPU seconds, output file size, wall time.
Before running, a static check (AST) rejects imports outside an allow-list, dynamic code
execution, dunder attribute access and absolute or parent-directory path literals. The
static check is a guard against mistakes, not the security boundary; bwrap is.

If `bwrap` is not installed, `available()` is False and no code is run.
"""

from __future__ import annotations

import ast
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_IMPORTS = {
    "numpy", "pandas", "scipy", "matplotlib", "json", "math", "statistics", "collections",
    "itertools", "functools", "re", "csv", "gzip", "typing", "dataclasses", "warnings",
    "pathlib",
}  # fmt: skip
# names of built-in functions that run dynamic code or reach around the static check
FORBIDDEN_CALLS = {
    f.__name__
    for f in (eval, exec, compile, __import__, getattr, setattr, delattr, globals, locals,
              vars, breakpoint, input, memoryview)
}  # fmt: skip
# Path-like literals only: no whitespace, a name after the leading "/" or "~" (so text
# such as f"{n}/6 drivers" or "/pt=" in an f-string is not mistaken for a path).
ABS_PATH_RE = re.compile(r"^(~[A-Za-z0-9_.-]*|/[A-Za-z_.][A-Za-z0-9_.-]*)(/[^\s]*)?$")
PARENT_RE = re.compile(r"(^|/)\.\.(/|$)")
MAX_CODE_CHARS = 12000
MAX_RESULT_BYTES = 20000


@dataclass
class Limits:
    wall_seconds: float = 180.0
    cpu_seconds: int = 150
    memory_bytes: int = 3 * 2**30
    file_bytes: int = 50 * 2**20


@dataclass
class SandboxResult:
    returncode: int | None
    seconds: float
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    result: dict[str, Any] | None = None
    result_error: str | None = None
    files: list[str] = field(default_factory=list)  # paths relative to out/

    def brief(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "seconds": round(self.seconds, 2),
            "timed_out": self.timed_out,
            "files": self.files,
            "result_error": self.result_error,
            "stderr_tail": self.stderr[-1500:],
        }


def available() -> bool:
    return shutil.which("bwrap") is not None


# ---- static check -------------------------------------------------------------------------
def static_check(code: str) -> list[str]:
    """Reasons to refuse the code before running it (empty list = accepted)."""
    if len(code) > MAX_CODE_CHARS:
        return [f"code longer than {MAX_CODE_CHARS} characters"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg} (line {exc.lineno})"]
    errs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            if isinstance(node, ast.ImportFrom) and node.level:
                errs.append("relative imports are not allowed")
            for n in names:
                if n.split(".")[0] not in ALLOWED_IMPORTS:
                    errs.append(
                        f"import of '{n}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
                    )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                errs.append(f"call to '{node.func.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            errs.append(f"access to dunder attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            errs.append(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if ABS_PATH_RE.match(v) and not v.startswith("/work"):
                errs.append(f"absolute path '{v[:40]}' is not allowed; use input/ and out/")
            if PARENT_RE.search(v):
                errs.append(f"parent-directory path '{v[:40]}' is not allowed")
    return sorted(set(errs))


# ---- running --------------------------------------------------------------------------------
def _limits(lim: Limits):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (lim.memory_bytes, lim.memory_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (lim.cpu_seconds, lim.cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim.file_bytes, lim.file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def bwrap_command(workdir: Path, input_dir: Path, script: str = "main.py") -> list[str]:
    prefix = Path(sys.prefix).resolve()
    cmd = ["bwrap"]
    for d in ("/usr", "/lib", "/lib64", "/bin", "/etc/alternatives"):
        if Path(d).exists():
            cmd += ["--ro-bind", d, d]
    cmd += [
        "--ro-bind", str(prefix), str(prefix),
        "--bind", str(workdir / "out"), "/work/out",
        "--ro-bind", str(input_dir), "/work/input",
        "--ro-bind", str(workdir / script), f"/work/{script}",
        "--chdir", "/work",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
        "--setenv", "MPLBACKEND", "Agg", "--setenv", "MPLCONFIGDIR", "/tmp",
        "--setenv", "OMP_NUM_THREADS", "2", "--setenv", "OPENBLAS_NUM_THREADS", "2",
        str(prefix / "bin" / "python"), "-I", "-B", script,
    ]  # fmt: skip
    return cmd


def run_code(
    code: str, workdir: Path, input_dir: Path, limits: Limits | None = None
) -> SandboxResult:
    """Run `code` as /work/main.py with input_dir mounted read-only at /work/input and
    workdir/out writable at /work/out."""
    lim = limits or Limits()
    (workdir / "out").mkdir(parents=True, exist_ok=True)
    (workdir / "main.py").write_text(code)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            bwrap_command(workdir.resolve(), input_dir.resolve()),
            check=False,
            capture_output=True,
            text=True,
            timeout=lim.wall_seconds,
            preexec_fn=_limits(lim),
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        res = SandboxResult(proc.returncode, time.perf_counter() - t0, False,
                            proc.stdout[-4000:], proc.stderr[-4000:])  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else exc.stdout or ""
        )
        err = (
            exc.stderr.decode(errors="replace")
            if isinstance(exc.stderr, bytes)
            else exc.stderr or ""
        )
        res = SandboxResult(None, time.perf_counter() - t0, True, out[-4000:], err[-4000:])
    out_dir = workdir / "out"
    res.files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
    rj = out_dir / "result.json"
    if rj.exists():
        if rj.stat().st_size > MAX_RESULT_BYTES:
            res.result_error = f"result.json larger than {MAX_RESULT_BYTES} bytes"
        else:
            try:
                obj = json.loads(rj.read_text())
                if isinstance(obj, dict):
                    res.result = obj
                else:
                    res.result_error = "result.json is not a JSON object"
            except json.JSONDecodeError as exc:
                res.result_error = f"result.json is not valid JSON: {exc}"
    else:
        res.result_error = "out/result.json was not written"
    return res
