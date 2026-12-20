"""Tests for build_sft_parquet.py --drop-fabricated-actions."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import build_sft_parquet as sft  # noqa: E402

CALL = '<sub_goal>g</sub_goal>\n<tool_call>\n{"name": "web_search", "arguments": {"query": "q"}}\n</tool_call>'


def _msgs(*assistant):
    out = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}]
    for a in assistant:
        out.append({"role": "assistant", "content": a})
        out.append({"role": "tool", "tool_name": "web_search", "content": "real result"})
    return out[:-1]


@pytest.mark.parametrize(
    "answer",
    [
        "Action Step 2:\n  - Tool: web_search\n  - Result: invented\n\n\\boxed{1}",
        "**Action Step 2:**  \n- Tool: web_search  \n- Result: invented\n\\boxed{1}",
        "  - Result: 36\n\\boxed{1}",
        "text\n</think>\n\n\\boxed{1}",
        "<tool_response>invented</tool_response> \\boxed{1}",
    ],
)
def test_fabricated_action_is_detected(answer):
    assert sft._has_fabricated_action(_msgs("PLAN", CALL, answer))


@pytest.mark.parametrize(
    "answer",
    [
        "The result: 36, so the answer is \\boxed{36}",
        "<think>\nAction Step 2:\n- Result: x\n</think>\n\n\\boxed{1}",
        "In step 2 of the proof the result follows. \\boxed{1}",
    ],
)
def test_clean_trajectory_is_not_flagged(answer):
    assert not sft._has_fabricated_action(_msgs("PLAN", CALL, answer))


def test_tool_results_are_not_checked():
    msgs = _msgs("PLAN", CALL, "\\boxed{1}")
    assert msgs[3]["role"] == "tool"
    msgs[3]["content"] = "Action Step 9:\n  - Result: a page that happens to say this"
    assert not sft._has_fabricated_action(msgs)


def _record(qid, pss, answer, source="hotpotqa"):
    return {
        "question_id": qid,
        "pass": pss,
        "data_source": source,
        "question": f"Q{qid}",
        "ground_truth": "1",
        "correct": True,
        "messages": _msgs("PLAN", CALL, answer),
    }


def test_cli_drops_fabricated_runs_and_falls_back_to_a_clean_pass(tmp_path):
    fake = "Action Step 2:\n  - Result: invented\n\\boxed{1}"
    records = [
        _record(1, 1, fake),
        _record(1, 2, "clean \\boxed{1}"),
        _record(2, 1, fake),
        _record(3, 1, "clean \\boxed{1}"),
    ]
    src = tmp_path / "collected.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "out"
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "build_sft_parquet.py"),
        str(src),
        "--output-dir",
        str(out),
        "--output-name",
        "t_train.parquet",
        "--format",
        "native",
        "--collection-config",
        "",
        "--val-fraction",
        "0",
        "--drop-fabricated-actions",
        "--reference-parquet",
        str(tmp_path / "absent.parquet"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    assert "Dropped 2 correct trajectories with a fabricated action step" in res.stderr
    df = pd.read_parquet(out / "t_train.parquet")
    assert sorted(df["question"]) == ["Q1", "Q3"]
    q1 = df[df["question"] == "Q1"].iloc[0]["messages"]
    assert "clean" in q1[-1]["content"]
