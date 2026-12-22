#!/usr/bin/env python3
"""Compare two SFT collections of the same questions, per question, for one domain.

Used to measure what the pipeline fixes (code_error_feedback, answer_recovery) change in a
collection: run A is the collection with the fixes off, run B the one with the fixes on.
vLLM is not batch-invariant, so only per-question comparisons are meaningful: every
accuracy difference comes with an exact McNemar test on the discordant questions.

    python scripts/failure_modes/rsi/compare_collections.py \
        --a data/training/rsi_phase2/collect_8b/collected_20261127_144234.jsonl \
        --b data/training/rsi_phase2/collect_8b_search_recovery/collected_20261221_013723.jsonl \
        --domain search --label-a "fixes off" --label-b "fixes on" \
        --out experiments/results/rsi/phase2/fixes_uplift/search

Writes <out>.json and <out>.md. No model calls.
"""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

DOMAIN_SOURCES = {"math": {"deepmath"}, "search": {"hotpotqa", "nq"}}
CODE_TOOL = "code_generator"
_NO_OUTPUT = "(No output)"
_FAILED_MARKERS = ("[Code execution failed]", "[Note: Code execution encountered an error.")


def mcnemar_p(b_only: int, a_only: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on the discordant pairs)."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(path, sources):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("error") or r.get("data_source") not in sources:
                continue
            rows.append(r)
    return rows


def code_output_kind(output) -> str:
    out = (output or "").strip()
    if not out:
        return "empty"
    if out == _NO_OUTPUT:
        return "no_output_msg"
    if any(m in out for m in _FAILED_MARKERS):
        return "error_text"
    return "ok"


def per_question(rows):
    """question_id -> {question, passes: {pass: correct}}; asserts one row per (qid, pass)."""
    out = {}
    for r in rows:
        q = out.setdefault(r["question_id"], {"question": r["question"], "passes": {}})
        if q["question"] != r["question"]:
            raise ValueError(f"question_id {r['question_id']} has two different questions")
        if r["pass"] in q["passes"]:
            raise ValueError(f"duplicate run for question {r['question_id']} pass {r['pass']}")
        q["passes"][r["pass"]] = bool(r.get("correct"))
    return out


def solved_within(q, k: int) -> bool:
    return any(c for p, c in q["passes"].items() if p <= k)


def run_stats(rows, max_pass):
    stats = {}
    for p in range(1, max_pass + 1):
        rs = [r for r in rows if r["pass"] == p]
        no_answer = [r for r in rs if not (r.get("prediction") or "").strip()]
        nudged = [r for r in rs if r.get("answer_nudges")]
        calls = [c for r in rs for c in r.get("subagent_calls", []) if c.get("tool") == CODE_TOOL]
        kinds = defaultdict(int)
        for c in calls:
            kinds[code_output_kind(c.get("output"))] += 1
        stats[p] = {
            "runs": len(rs),
            "correct": sum(bool(r.get("correct")) for r in rs),
            "no_answer": len(no_answer),
            "nudged": len(nudged),
            "nudged_correct": sum(bool(r.get("correct")) for r in nudged),
            "code_calls": len(calls),
            "code_empty": kinds["empty"],
            "code_no_output_msg": kinds["no_output_msg"],
            "code_error_text": kinds["error_text"],
        }
    total = {k: sum(s[k] for s in stats.values()) for k in next(iter(stats.values()))}
    return {"per_pass": stats, "total": total}


def compare(rows_a, rows_b):
    qa, qb = per_question(rows_a), per_question(rows_b)
    if set(qa) != set(qb):
        raise ValueError(f"question sets differ: {len(set(qa) ^ set(qb))} ids not shared")
    for qid in qa:
        if qa[qid]["question"] != qb[qid]["question"]:
            raise ValueError(f"question_id {qid} differs between the two runs")
    max_pass = max(max(q["passes"]) for q in list(qa.values()) + list(qb.values()))
    n = len(qa)
    within = {}
    for k in range(1, max_pass + 1):
        a = {qid for qid, q in qa.items() if solved_within(q, k)}
        b = {qid for qid, q in qb.items() if solved_within(q, k)}
        within[k] = {
            "a": len(a), "b": len(b),
            "diff_pts": round(100 * (len(b) - len(a)) / n, 1),
            "b_only": len(b - a), "a_only": len(a - b),
            "mcnemar_p": round(mcnemar_p(len(b - a), len(a - b)), 3),
        }
    return {
        "questions": n,
        "max_pass": max_pass,
        "solved_within": within,
        "a_runs": run_stats(rows_a, max_pass),
        "b_runs": run_stats(rows_b, max_pass),
    }


def render_md(res, domain, la, lb, path_a, path_b) -> str:
    n = res["questions"]
    L = [f"# {domain}: {la} vs {lb}", "",
         f"- {la}: `{path_a}`", f"- {lb}: `{path_b}`",
         f"- {n} identical questions, compared per question (exact McNemar test).", "",
         "## Questions solved", "",
         f"| within | {la} | {lb} | difference | only {lb} | only {la} | McNemar p |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, w in res["solved_within"].items():
        tries = "1 try" if int(k) == 1 else f"{k} tries"
        L.append(f"| {tries} | {w['a']} ({100*w['a']/n:.1f}%) | {w['b']} ({100*w['b']/n:.1f}%) | "
                 f"{w['diff_pts']:+.1f} pts | {w['b_only']} | {w['a_only']} | {w['mcnemar_p']} |")
    L += ["", "## Runs (all passes)", "",
          f"| | {la} | {lb} |", "| --- | --- | --- |"]
    ta, tb = res["a_runs"]["total"], res["b_runs"]["total"]
    for key, label in [("runs", "runs"), ("correct", "correct runs"),
                       ("no_answer", "runs ending with no answer"),
                       ("nudged", "runs nudged for an answer"),
                       ("nudged_correct", "nudged runs that were correct"),
                       ("code_calls", "code_generator calls"),
                       ("code_empty", "code calls returning an empty string"),
                       ("code_no_output_msg", 'code calls returning "(No output)"'),
                       ("code_error_text", "code calls returning error text")]:
        L.append(f"| {label} | {ta[key]} | {tb[key]} |")
    L += ["", "Later passes only rerun questions not yet solved, so per-run counts differ in "
          "size between the two collections; the per-question table above is the fair comparison.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", required=True, help="baseline collection (fixes off)")
    ap.add_argument("--b", required=True, help="treatment collection (fixes on)")
    ap.add_argument("--domain", required=True, choices=sorted(DOMAIN_SOURCES))
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args(argv)

    sources = DOMAIN_SOURCES[args.domain]
    res = compare(load(args.a, sources), load(args.b, sources))
    res.update(domain=args.domain, label_a=args.label_a, label_b=args.label_b, a=args.a, b=args.b)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    out.with_suffix(".md").write_text(
        render_md(res, args.domain, args.label_a, args.label_b, args.a, args.b))
    print(out.with_suffix(".md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
