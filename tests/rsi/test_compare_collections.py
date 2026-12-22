"""Tests for scripts/failure_modes/rsi/compare_collections.py."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts/failure_modes/rsi/compare_collections.py"
_spec = importlib.util.spec_from_file_location("compare_collections", _PATH)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


def _row(qid, p, correct, **kw):
    return {"question_id": qid, "question": f"q{qid}", "pass": p, "correct": correct,
            "prediction": kw.pop("prediction", "x"), "data_source": "deepmath", **kw}


def test_mcnemar_matches_known_values():
    assert cc.mcnemar_p(0, 0) == 1.0
    assert cc.mcnemar_p(5, 5) == 1.0
    # 10 vs 0 discordant: 2 * 0.5**10
    assert cc.mcnemar_p(10, 0) == pytest.approx(2 / 1024)


def test_solved_within_counts_earlier_passes():
    a = [_row(1, 1, False), _row(1, 2, True), _row(2, 1, True)]
    b = [_row(1, 1, True), _row(2, 1, False), _row(2, 2, False)]
    res = cc.compare(a, b)
    assert res["solved_within"][1] == {"a": 1, "b": 1, "diff_pts": 0.0, "b_only": 1,
                                       "a_only": 1, "mcnemar_p": 1.0}
    assert res["solved_within"][2]["a"] == 2 and res["solved_within"][2]["b"] == 1


def test_run_stats_count_nudges_no_answers_and_code_outputs():
    calls = [{"tool": "code_generator", "output": ""},
             {"tool": "code_generator", "output": "[Code execution failed]\nSyntaxError"},
             {"tool": "code_generator", "output": "42"},
             {"tool": "code_generator", "output": "(No output)"},
             {"tool": "web_search", "output": ""}]
    rows = [_row(1, 1, True, answer_nudges=1, subagent_calls=calls),
            _row(2, 1, False, prediction="")]
    t = cc.run_stats(rows, 1)["total"]
    assert (t["nudged"], t["nudged_correct"], t["no_answer"]) == (1, 1, 1)
    assert (t["code_calls"], t["code_empty"], t["code_error_text"]) == (4, 1, 1)
    assert t["code_no_output_msg"] == 1


def test_mismatched_question_sets_are_refused():
    with pytest.raises(ValueError):
        cc.compare([_row(1, 1, True)], [_row(2, 1, True)])
