#!/usr/bin/env python3
"""Re-run saved code_generator code on CPU to see why calls returned nothing.

Step 2 of the rsi-failure-triage skill. Reads calls.jsonl from triage_code_calls.py, re-runs
the code of the selected buckets the way CodeGeneratorTool does (a fresh subprocess, 60 s
timeout, process-group kill), and records return code, stdout, stderr and whether it timed
out. It then tries two offline post-processing fixes:

- partial_stdout: keep what the code printed before a timeout (the tool discards it). Code
  runs with ``python -u`` so nothing sits in a pipe buffer when it is killed; this does not
  change what a completed run prints.
- auto_print: for code that ran cleanly but printed nothing, print the last expression, or
  call and print an uncalled ``main``/``solve``.

Each call runs in its own empty directory under --work-dir (use the scratchpad, never the
repo): model-written code can loop, allocate memory or write files.

    python scripts/failure_modes/rsi/replay_code_calls.py \
        --calls experiments/results/rsi/triage/<run>/calls.jsonl \
        --work-dir <scratchpad>/replay --workers 4
"""

import argparse
import ast
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_CHARS = 8000  # CodeGeneratorTool.max_output_chars
MEM_BYTES = 16 * 1024**3


def _limits():
    os.setsid()
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))


def extract_error(stderr):
    """CodeGeneratorTool._extract_error: last line with a colon that is not a File line."""
    if not stderr:
        return "Unknown error"
    for line in reversed(stderr.strip().split("\n")):
        line = line.strip()
        if line and ":" in line and not line.startswith("File "):
            return line[:150]
    return stderr[:150]


def run_code(code, work_dir, timeout):
    """Run code like the tool does; return a dict of what happened."""
    d = tempfile.mkdtemp(dir=work_dir)
    path = Path(d) / "replay.py"
    path.write_text(code)
    start = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-u", str(path)],
        cwd=d,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_limits,
        close_fds=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
    return {
        "returncode": None if timed_out else proc.returncode,
        "timed_out": timed_out,
        "elapsed": round(time.time() - start, 1),
        "stdout": (stdout or "")[:MAX_CHARS],
        "stderr": (stderr or "")[-MAX_CHARS:],
    }


def outcome(res):
    if res["timed_out"]:
        return "timeout_with_partial_stdout" if res["stdout"].strip() else "timeout_silent"
    if res["returncode"] != 0:
        return "crash"
    return "ran_printed" if res["stdout"].strip() else "ran_silent"


def auto_print(code):
    """Return code that prints its result, or None when there is nothing to print."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    body = tree.body
    if (
        body
        and isinstance(body[-1], ast.Expr)
        and not (
            isinstance(body[-1].value, ast.Call)
            and getattr(body[-1].value.func, "id", "") == "print"
        )
    ):
        expr = ast.get_source_segment(code, body[-1])
        lines = code.rstrip().split("\n")
        return "\n".join(lines[: body[-1].lineno - 1]) + f"\nprint({expr})\n"
    defined = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    for name in ("main", "solve", "solution", "compute"):
        if name in defined and name not in called:
            return code.rstrip() + f"\n\n_r = {name}()\nif _r is not None:\n    print(_r)\n"
    return None


def replay_one(row, work_dir, timeout):
    res = run_code(row["code"], work_dir, timeout)
    res["outcome"] = outcome(res)
    res["error_line"] = extract_error(res["stderr"]) if res["outcome"] == "crash" else ""
    if res["outcome"] == "ran_silent":
        patched = auto_print(row["code"])
        if patched:
            fixed = run_code(patched, work_dir, timeout)
            res["auto_print"] = {"outcome": outcome(fixed), "stdout": fixed["stdout"][:2000]}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calls", required=True, type=Path)
    ap.add_argument("--buckets", nargs="+", default=["empty", "no_output_msg"])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: replay.jsonl next to --calls")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in open(args.calls)]
    sel = [r for r in rows if r["bucket"] in args.buckets]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.out or args.calls.with_name("replay.jsonl")
    print(f"replaying {len(sel)} calls with {args.workers} workers, timeout {args.timeout}s")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda r: replay_one(r, args.work_dir, args.timeout), sel))
    with open(out, "w") as f:
        for r, res in zip(sel, results):
            keep = {
                k: r[k]
                for k in (
                    "question_id",
                    "pass",
                    "call_pos",
                    "bucket",
                    "feature",
                    "correct",
                    "candidate",
                    "rescued",
                    "control_solved",
                )
            }
            f.write(json.dumps({**keep, "replay": res}) + "\n")
    print(Counter(res["outcome"] for res in results))
    print(Counter(res["error_line"].split(":")[0] for res in results if res["error_line"]))
    print(
        "auto_print:",
        Counter(res["auto_print"]["outcome"] for res in results if "auto_print" in res),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
