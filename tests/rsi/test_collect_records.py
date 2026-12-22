import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from agent_engine.core.state import ExecutionState
from rsi.intervention.records import set_sampling_seed, trajectory_messages

REPO = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "collect_sft_data", REPO / "scripts/collect_sft_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SCRIPT = _load_script()


def _state(answer="x"):
    return ExecutionState(
        question="q",
        question_id=0,
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
        query_analysis="plan",
        raw_query_analysis="<think>t</think>plan",
        action_history=[
            {"tool_name": "web_search", "sub_goal": "g", "command": "c", "result": "r"}
        ],
        output_messages=[
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "res"},
            {"role": "assistant", "content": "answer"},
        ],
        answer=answer,
        turn=2,
        tool_counts={"web_search": 1},
        metadata={"subagent_calls": [{"action_index": 0, "tool": "web_search"}]},
    )


def test_trajectory_messages_matches_old_builder():
    st = _state()
    msgs = trajectory_messages(st)
    assert msgs[:2] == st.messages[:2]
    assert msgs[2] == {"role": "assistant", "content": st.raw_query_analysis}
    assert msgs[3:] == st.output_messages
    assert SCRIPT._build_sft_messages(st) == msgs


def test_set_sampling_seed_sets_each_provider_once():
    class Cfg:
        def __init__(self):
            self.writes = 0
            self._seed = None

        @property
        def seed(self):
            return self._seed

        @seed.setter
        def seed(self, v):
            self.writes += 1
            self._seed = v

    shared = SimpleNamespace(config=Cfg())
    other = SimpleNamespace(config=Cfg())
    set_sampling_seed([shared, shared, other, None], 7)
    assert shared.config.seed == 7 and shared.config.writes == 1
    assert other.config.seed == 7 and other.config.writes == 1


def test_make_record_has_resume_fields():
    st = _state()
    row = {"_qid": 4, "question": "q", "data_source": "nq", "result": "a"}
    rec = SCRIPT.make_record(row, st, 1, 3, ["al"], "x", False)
    assert rec["query_analysis"] == st.query_analysis
    assert rec["raw_query_analysis"] == st.raw_query_analysis
    assert rec["action_history"] == st.action_history
    assert rec["subagent_calls"] == st.metadata["subagent_calls"]
    assert rec["seed"] == 3 and rec["aliases"] == ["al"]
    assert rec["pass"] == 2 and rec["question_id"] == 4
    assert rec["turns"] == 2 and rec["tool_counts"] == {"web_search": 1}
    assert rec["messages"] == trajectory_messages(st)
    st.metadata = {}
    assert SCRIPT.make_record(row, st, 0, 0, [], "x", True)["subagent_calls"] == []


def _setup_main(tmp_path, monkeypatch, rows, predict):
    parquet = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(parquet)
    cfg = {
        "name": "t",
        "models": {
            "orchestrator": {
                "name": "Qwen3-8B",
                "family": "qwen3",
                "path_or_id": "Qwen/Qwen3-8B",
                "role": "orchestrator",
            }
        },
        "tools": {"enabled_tools": ["code_generator"]},
        "max_turns": 3,
        "batch_size": -1,
        "seed": 10,
        "thinking_mode": "NO",
        "cache_dir": str(tmp_path / "cache"),
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    provider = SimpleNamespace(config=SimpleNamespace(seed=None))
    seeds = []

    class FakeOrch:
        def __init__(self, **kw):
            pass

        def run_batch(self, questions, question_ids, system_prompts):
            seeds.append(provider.config.seed)
            return [predict(q) for q in questions]

    monkeypatch.setattr(SCRIPT, "_setup_model_provider", lambda *a, **k: provider)
    monkeypatch.setattr(
        SCRIPT, "_setup_tools", lambda *a, **k: SimpleNamespace(get_all_schemas=lambda: [])
    )
    monkeypatch.setattr(SCRIPT, "AgenticOrchestrator", FakeOrch)
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "x",
            "--config",
            str(cfg_path),
            "--parquet",
            str(parquet),
            "--output-dir",
            str(out),
            "--n-samples",
            "3",
        ],
    )
    return seeds, out


def _records(out):
    (path,) = list(out.glob("collected_*.jsonl"))
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_passes_use_distinct_seeds(monkeypatch, tmp_path):
    rows = [{"question": "q", "result": "gold", "data_source": "nq", "extra_info": None}]
    seeds, out = _setup_main(tmp_path, monkeypatch, rows, lambda q: _state(answer="wrong"))
    SCRIPT.main()
    # config.seed is 10, so pass k uses 10 + k
    assert seeds == [10, 11, 12]
    recs = _records(out)
    assert [r["seed"] for r in recs] == [10, 11, 12]
    assert [r["pass"] for r in recs] == [1, 2, 3]


def test_grading_accepts_alias(monkeypatch, tmp_path):
    rows = [
        {
            "question": "q",
            "result": "NYC",
            "data_source": "nq",
            "extra_info": {"golden_answers": ["NYC", "New York City"]},
        }
    ]
    seeds, out = _setup_main(tmp_path, monkeypatch, rows, lambda q: _state(answer="New York City"))
    SCRIPT.main()
    recs = _records(out)
    assert len(recs) == 1 and recs[0]["correct"] is True
    assert recs[0]["aliases"] == ["NYC", "New York City"]


def test_make_record_carries_answer_recovery_fields_only_when_set():
    row = {"_qid": 4, "question": "q", "data_source": "nq", "result": "a"}
    st = _state()
    assert "answer_nudges" not in SCRIPT.make_record(row, st, 0, 0, [], "x", True)
    st.metadata.update(answer_nudges=1, nudged_reply="we now compute", recovered_tool_calls=2)
    rec = SCRIPT.make_record(row, st, 0, 0, [], "x", True)
    assert rec["answer_nudges"] == 1 and rec["recovered_tool_calls"] == 2
    assert rec["nudged_reply"] == "we now compute"


def _df():
    src = ["deepmath", "hotpotqa", "deepmath", "nq", "deepmath"]
    return pd.DataFrame({"data_source": src, "question": [f"q{i}" for i in range(5)]})


def test_select_rows_without_filter_keeps_old_ids():
    assert [r["_qid"] for r in SCRIPT.select_rows(_df())] == [0, 1, 2, 3, 4]
    assert [r["_qid"] for r in SCRIPT.select_rows(_df(), subset=2)] == [0, 1]


def test_select_rows_filter_keeps_full_parquet_ids():
    rows = SCRIPT.select_rows(_df(), data_sources=["deepmath"])
    assert [r["_qid"] for r in rows] == [0, 2, 4]
    assert [r["question"] for r in rows] == ["q0", "q2", "q4"]
    # filter first, then subset: the first two math questions
    assert [r["_qid"] for r in SCRIPT.select_rows(_df(), 2, ["deepmath"])] == [0, 2]


def test_select_rows_rejects_unknown_source():
    with pytest.raises(ValueError, match="deepmth"):
        SCRIPT.select_rows(_df(), data_sources=["deepmth"])


@pytest.mark.parametrize("flag", [False, True])
def test_setup_tools_passes_code_error_feedback(tmp_path, flag):
    tools = SimpleNamespace(enabled_tools=["code_generator"], return_code=False,
                            code_error_feedback=flag)
    cfg = SimpleNamespace(tools=tools, cache_dir=tmp_path, use_subagent_thinking=lambda: False)
    registry = SCRIPT._setup_tools(cfg, None, {}, {"code_generator": None})
    assert registry.get("code_generator").error_feedback is flag


def test_resume_appends_only_missing_runs(monkeypatch, tmp_path):
    rows = [
        {"question": f"q{i}", "result": "gold", "data_source": "nq", "extra_info": None}
        for i in range(3)
    ]
    asked = []

    def predict(q):
        asked.append(q)
        return _state(answer="wrong")

    seeds, out = _setup_main(tmp_path, monkeypatch, rows, predict)
    out.mkdir()
    old = out / "collected_old.jsonl"
    done = [
        {"question_id": 0, "pass": 1, "correct": True},
        {"question_id": 1, "pass": 1, "correct": False},
        # a failed batch leaves an error row; it is run again
        {"question_id": 2, "pass": 1, "correct": False, "error": "boom"},
    ]
    old.write_text("".join(json.dumps(r) + "\n" for r in done))
    monkeypatch.setattr("sys.argv", [*__import__("sys").argv, "--resume", str(old)])
    SCRIPT.main()

    assert list(out.glob("collected_*.jsonl")) == [old]
    recs = [json.loads(line) for line in old.read_text().splitlines()]
    new = [(r["question_id"], r["pass"], r["seed"]) for r in recs[len(done):]]
    # q0 is solved; q1 resumes at pass 2; q2 reruns pass 1. Seeds stay seed + pass index.
    assert new == [(2, 1, 10), (1, 2, 11), (2, 2, 11), (1, 3, 12), (2, 3, 12)]
    assert asked == ["q2", "q1", "q2", "q1", "q2"]


def test_resume_skips_a_finished_pass(monkeypatch, tmp_path):
    # Pass 1 is complete in the file, so pass 1 has nothing to run. That must not end the
    # collection: unsolved questions still get passes 2 and 3.
    rows = [
        {"question": f"q{i}", "result": "gold", "data_source": "nq", "extra_info": None}
        for i in range(2)
    ]
    seeds, out = _setup_main(tmp_path, monkeypatch, rows, lambda q: _state(answer="wrong"))
    out.mkdir()
    old = out / "collected_old.jsonl"
    done = [
        {"question_id": 0, "pass": 1, "correct": True},
        {"question_id": 1, "pass": 1, "correct": False},
    ]
    old.write_text("".join(json.dumps(r) + "\n" for r in done))
    monkeypatch.setattr("sys.argv", [*__import__("sys").argv, "--resume", str(old)])
    SCRIPT.main()

    recs = [json.loads(line) for line in old.read_text().splitlines()]
    assert [(r["question_id"], r["pass"]) for r in recs[len(done):]] == [(1, 2), (1, 3)]
    assert seeds == [11, 12]
