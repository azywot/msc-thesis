#!/usr/bin/env python3
"""Bucket every code_generator call in an RSI collection and join it with rescue outcomes.

Step 1 of the rsi-failure-triage skill. No model calls: everything here is counted from the
collected records (job 004) and the rescue rows (job 005/006).

    python scripts/failure_modes/rsi/triage_code_calls.py \
        --collected data/training/rsi_phase2/collect_8b/collected_*.jsonl \
        --rescue-dir experiments/results/rsi/phase2/rescue_8b \
        --domain math --out-dir experiments/results/rsi/triage/<date>_math

Writes calls.jsonl (one row per call, with the code the tool executed), bucket_table.csv,
rescue_code_calls.csv and summary.md.
"""

import argparse
import ast
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DOMAIN_SOURCES = {"math": {"deepmath"}, "search": {"hotpotqa", "nq"}}
TOOL = "code_generator"
# Same pattern as CodeGeneratorTool._extract_code_from_response: first fenced block, else
# the whole reply.
_FENCE = re.compile(r"```(?:python)?\n(.*?)\n```", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_NO_OUTPUT = "(No output)"
_ERROR_NOTE = "[Note: Code execution encountered an error."


def extract_code(response):
    """Return (code, n_fenced_blocks) exactly as the tool would extract it."""
    response = response or ""
    blocks = _FENCE.findall(response)
    code = blocks[0].strip() if blocks else response.strip()
    return code.strip("\ufeff \t\r\n"), len(blocks)


def bucket_of(output):
    out = (output or "").strip()
    if not out:
        return "empty"
    if out == _NO_OUTPUT:
        return "no_output_msg"
    if _ERROR_NOTE in out:
        return "error_note"
    return "ok"


def code_feature(code, n_blocks):
    if not code:
        return "no_code"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    if n_blocks == 0:
        return "no_code_block"
    if re.search(r"^\s*while\s+True\s*:", code, re.M):
        return "while_true"
    if "print(" not in code:
        return "no_print"
    return "has_print"


def _tool_messages(messages, start=0):
    """Yield (tool_name, arguments, tool_content) pairs from start onward, in call order."""
    pending = []
    for m in messages[start:]:
        if m["role"] == "assistant":
            for raw in _TOOL_CALL.findall(m.get("content") or ""):
                try:
                    call = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                pending.append((call.get("name"), call.get("arguments") or {}))
        elif m["role"] == "tool" and pending:
            name, args = pending.pop(0)
            yield name, args, m.get("content") or ""


def load_collected(paths, sources):
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [r for r in map(json.loads, f) if r["data_source"] in sources]
    return recs


def collection_rows(recs):
    rows = []
    for r in recs:
        calls = [c for c in r.get("subagent_calls") or [] if c["tool"] == TOOL]
        for pos, c in enumerate(calls):
            code, n_blocks = extract_code(c.get("response"))
            task = (c.get("inputs") or {}).get("task", "")
            nxt = calls[pos + 1] if pos + 1 < len(calls) else None
            rows.append(
                {
                    "question_id": r["question_id"],
                    "pass": r["pass"],
                    "correct": bool(r["correct"]),
                    "call_pos": pos,
                    "n_code_calls": len(calls),
                    "action_index": c.get("action_index"),
                    "bucket": bucket_of(c.get("output")),
                    "feature": code_feature(code, n_blocks),
                    "n_blocks": n_blocks,
                    "next_same_task": bool(nxt and (nxt.get("inputs") or {}).get("task") == task),
                    "task": task,
                    "context": (c.get("inputs") or {}).get("context", ""),
                    "code": code,
                    "output": c.get("output") or "",
                    "question": r["question"],
                    "ground_truth": r["ground_truth"],
                    "prediction": r.get("prediction"),
                }
            )
    return rows


def rescue_outcomes(rescue_dir, domain):
    """Per question: candidate, rescued (any fix run correct), control solved."""
    cands = json.loads((rescue_dir / "candidates.json").read_text())["candidates"]
    cand_ids = {c["question_id"] for c in cands if c["domain"] == domain}
    rows = []
    with open(rescue_dir / "rescue.jsonl") as f:
        rows = [r for r in map(json.loads, f) if r["domain"] == domain]
    rescued = {r["question_id"] for r in rows if r.get("correct")}
    control = {r["question_id"] for r in rows if r.get("control_correct")}
    return cand_ids, rescued, control, rows


def rescue_code_stats(rows):
    """Code calls made after the fix in each fix run that the rescue actually executed."""
    out = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        msgs = r.get("messages") or []
        fix = (r.get("fix_text") or "").strip()
        start = next(
            (
                i
                for i, m in enumerate(msgs)
                if m["role"] == "assistant" and fix and fix in m["content"]
            ),
            None,
        )
        results = [c for n, _a, c in _tool_messages(msgs, start or 0) if n == TOOL]
        out.append(
            {
                "question_id": r["question_id"],
                "attempt": r["attempt"],
                "kind": r["kind"],
                "fix_is_code_call": '"code_generator"' in fix,
                "fix_located": start is not None,
                "code_calls": len(results),
                "empty_results": sum(bucket_of(c) in ("empty", "no_output_msg") for c in results),
                "correct": bool(r.get("correct")),
                "control_correct": bool(r.get("control_correct")),
            }
        )
    return out


def _pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def write_outputs(out_dir, rows, recs, cand_ids, rescued, control, rstats, domain):
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        q = row["question_id"]
        row.update(candidate=q in cand_ids, rescued=q in rescued, control_solved=q in control)
    with open(out_dir / "calls.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    table = Counter((r["bucket"], r["feature"], r["correct"]) for r in rows)
    with open(out_dir / "bucket_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bucket", "feature", "calls", "in_correct_runs", "in_wrong_runs"])
        for b, ft in sorted({(b, ft) for b, ft, _ in table}):
            w.writerow(
                [
                    b,
                    ft,
                    table[b, ft, True] + table[b, ft, False],
                    table[b, ft, True],
                    table[b, ft, False],
                ]
            )

    with open(out_dir / "rescue_code_calls.csv", "w", newline="") as f:
        if rstats:
            w = csv.DictWriter(f, fieldnames=list(rstats[0]))
            w.writeheader()
            w.writerows(rstats)

    # ---- summary ----
    n = len(rows)
    by_bucket = Counter(r["bucket"] for r in rows)
    failed = [r for r in rows if r["bucket"] in ("empty", "no_output_msg")]
    runs = defaultdict(list)
    for r in rows:
        runs[(r["question_id"], r["pass"])].append(r)
    runs_with_code = len(runs)
    runs_all_failed = [
        k for k, v in runs.items() if all(c["bucket"] in ("empty", "no_output_msg") for c in v)
    ]
    runs_any_failed = [
        k for k, v in runs.items() if any(c["bucket"] in ("empty", "no_output_msg") for c in v)
    ]
    run_correct = {(r["question_id"], r["pass"]): bool(r["correct"]) for r in recs}
    q_failed = {r["question_id"] for r in failed}
    after_fail = [r for r in failed if r["call_pos"] + 1 < r["n_code_calls"]]
    passes = Counter(r["pass"] for r in recs)
    p1 = [r for r in recs if r["pass"] == 1]
    p1_code = {r["question_id"] for r in rows if r["pass"] == 1}

    def run_acc(keys):
        keys = list(keys)
        return f"{sum(run_correct[k] for k in keys)}/{len(keys)} ({_pct(sum(run_correct[k] for k in keys), len(keys))})"

    no_code_p1 = [r for r in p1 if r["question_id"] not in p1_code]
    lines = [
        f"# Code-call triage: {domain}",
        "",
        f"Collected records: {len(recs)} (by pass: {dict(sorted(passes.items()))}).",
        f"Pass 1 runs that call {TOOL}: {len(p1_code)} of {len(p1)}; "
        f"pass 1 accuracy with a code call {run_acc((q, 1) for q in p1_code)}, "
        f"without {sum(r['correct'] for r in no_code_p1)}/{len(no_code_p1)} "
        f"({_pct(sum(r['correct'] for r in no_code_p1), len(no_code_p1))}).",
        "",
        "## Calls",
        "",
        f"{n} {TOOL} calls in {runs_with_code} runs.",
        "",
        "| Bucket | Calls | Share |",
        "| --- | --- | --- |",
        *[f"| {b} | {c} | {_pct(c, n)} |" for b, c in by_bucket.most_common()],
        "",
        'Calls that returned nothing (empty or "(No output)"), by code feature:',
        "",
        "| Feature | Calls |",
        "| --- | --- |",
        *[f"| {ft} | {c} |" for ft, c in Counter(r["feature"] for r in failed).most_common()],
        "",
        "## Runs",
        "",
        f"- Runs where at least one code call returned nothing: {len(runs_any_failed)} of "
        f"{runs_with_code}; accuracy {run_acc(runs_any_failed)}.",
        f"- Runs where every code call returned nothing: {len(runs_all_failed)}; accuracy "
        f"{run_acc(runs_all_failed)}.",
        f"- Runs where every code call returned output: "
        f"{runs_with_code - len(runs_any_failed)}; accuracy "
        f"{run_acc(k for k in runs if k not in set(runs_any_failed))}.",
        f"- After a call that returned nothing, the next code call repeats the same task in "
        f"{sum(r['next_same_task'] for r in after_fail)} of {len(after_fail)} cases.",
        "",
        "## Questions and rescue",
        "",
        f"- Questions with at least one code call that returned nothing: {len(q_failed)}.",
        f"- Of those, rescue candidates (wrong in all 3 passes): {len(q_failed & cand_ids)} of "
        f"{len(cand_ids)} candidates.",
        f"- Of those candidates, rescued by the fix: {len(q_failed & cand_ids & rescued)}; "
        f"solved by the control: {len(q_failed & cand_ids & control)}.",
        f"- All candidates: rescued {len(cand_ids & rescued)}, control {len(cand_ids & control)}.",
        "",
        "## Code calls inside the fix runs",
        "",
    ]
    if rstats:
        located = sum(s["fix_located"] for s in rstats)
        with_code = [s for s in rstats if s["code_calls"]]
        with_empty = [s for s in rstats if s["empty_results"]]
        no_code = [s for s in rstats if not s["code_calls"]]

        def acc(ss):
            return f"{sum(s['correct'] for s in ss)}/{len(ss)} ({_pct(sum(s['correct'] for s in ss), len(ss))})"

        lines += [
            f"{len(rstats)} executed fix runs (status ok); fix message located in {located}.",
            f"Fixes that are themselves a {TOOL} call: {sum(s['fix_is_code_call'] for s in rstats)}.",
            "",
            f"- Fix runs with a code call after the fix: {len(with_code)}; fix-run accuracy {acc(with_code)}.",
            f"- Of those, at least one code call returned nothing: {len(with_empty)}; accuracy {acc(with_empty)}.",
            f"- Fix runs with no code call after the fix: {len(no_code)}; accuracy {acc(no_code)}.",
            f"- Code calls after the fix: {sum(s['code_calls'] for s in rstats)}, of which returned "
            f"nothing: {sum(s['empty_results'] for s in rstats)}.",
        ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return out_dir / "summary.md"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--collected", nargs="+", required=True)
    ap.add_argument("--rescue-dir", required=True, type=Path)
    ap.add_argument("--domain", choices=sorted(DOMAIN_SOURCES), default="math")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    recs = load_collected(args.collected, DOMAIN_SOURCES[args.domain])
    rows = collection_rows(recs)
    cand_ids, rescued, control, rrows = rescue_outcomes(args.rescue_dir, args.domain)
    rstats = rescue_code_stats(rrows)
    summary = write_outputs(
        args.out_dir, rows, recs, cand_ids, rescued, control, rstats, args.domain
    )
    print(summary.read_text())


if __name__ == "__main__":
    main()
