"""Two opt-in behaviours, both off by default:

- ``tools.code_error_feedback``: code_generator tells the orchestrator why a run failed
  (traceback tail, or a timeout notice plus what was printed before it) instead of "".
- ``answer_recovery``: a turn with neither a tool call nor an extractable answer gets a
  lenient tool-call parse, then at most one nudge turn.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_engine.config.loader import config_fingerprint, load_experiment_config
from agent_engine.config.schema import ExperimentConfig
from agent_engine.core.orchestrator import ANSWER_NUDGE, AgenticOrchestrator
from agent_engine.core.tool import ToolRegistry, ToolResult
from agent_engine.tools.code_generator import CodeGeneratorTool, build_code_generator
from agent_engine.utils.parsing import parse_tool_call, parse_tool_call_lenient

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- code feedback


def _tool(tmp_path, feedback, timeout=60):
    return CodeGeneratorTool(
        timeout_seconds=timeout, temp_dir=str(tmp_path), error_feedback=feedback
    )


def test_crash_returns_empty_output_when_off(tmp_path):
    res = _tool(tmp_path, False).execute_code("x = 1 / 0")
    assert res.output == "" and not res.success
    assert "ZeroDivisionError" in res.error


def test_crash_returns_traceback_tail_when_on(tmp_path):
    res = _tool(tmp_path, True).execute_code("def f():\n    return 1 / 0\nf()")
    assert not res.success
    assert res.output.startswith("[Code execution failed]")
    assert "ZeroDivisionError: division by zero" in res.output
    assert str(tmp_path) not in res.output  # temp path hidden


def test_traceback_hides_path_with_relative_temp_dir(tmp_path, monkeypatch):
    # The collector passes a relative temp dir; Python prints the script path absolute.
    monkeypatch.chdir(tmp_path)
    tool = CodeGeneratorTool(temp_dir="cache/code_temp", error_feedback=True)
    res = tool.execute_code("def f():\n    return 1 / 0\nf()")
    assert 'File "solution.py", line 2' in res.output
    assert str(tmp_path) not in res.output and "code_temp" not in res.output


def test_crash_after_printing_keeps_stdout_and_error_when_on(tmp_path):
    res = _tool(tmp_path, True).execute_code("print('partial 42')\nraise ValueError('bad')")
    assert "partial 42" in res.output
    assert "ValueError: bad" in res.output


def test_timeout_returns_partial_stdout_and_notice_when_on(tmp_path):
    code = "import time\nprint('best so far 3')\nwhile True:\n    time.sleep(0.1)"
    res = _tool(tmp_path, True, timeout=2).execute_code(code)
    assert not res.success
    assert "best so far 3" in res.output
    assert "timed out after 2 seconds" in res.output


def test_timeout_silent_when_off(tmp_path):
    code = "import time\nprint('best so far 3')\nwhile True:\n    time.sleep(0.1)"
    res = _tool(tmp_path, False, timeout=2).execute_code(code)
    assert res.output == ""


def test_syntax_error_reported_when_on(tmp_path):
    res = _tool(tmp_path, True).execute_code("def f(:\n    pass")
    assert res.output.startswith("[Code execution failed]")
    assert "SyntaxError" in res.output


def test_success_unchanged_by_flag(tmp_path):
    for flag in (False, True):
        res = _tool(tmp_path, flag).execute_code("print(6 * 7)")
        assert res.success and res.output.strip() == "42"
        assert _tool(tmp_path, flag).execute_code("x = 1").output == "(No output)"


def test_factory_reads_flag_from_config(tmp_path):
    for flag in (False, True):
        cfg = ExperimentConfig.model_validate(
            {"name": "x", "cache_dir": str(tmp_path), "tools": {"code_error_feedback": flag}}
        )
        deps = SimpleNamespace(
            config=cfg, provider_for=lambda name: None, use_subagent_thinking=False
        )
        assert build_code_generator(deps).error_feedback is flag


# ---------------------------------------------------------------- lenient parse

BAD_ESCAPE = (
    '<tool_call>\n{"name": "web_search", "arguments": {"query": "max of |\\cos(c)|"}}\n'
    "</tool_call>"
)


def test_lenient_parse_repairs_stray_backslash():
    assert parse_tool_call(BAD_ESCAPE) is None
    call = parse_tool_call_lenient(BAD_ESCAPE)
    assert call == {"name": "web_search", "arguments": {"query": "max of |\\cos(c)|"}}


def test_lenient_parse_keeps_valid_escapes_and_rejects_garbage():
    mixed = '<tool_call>{"name": "web_search", "arguments": {"query": "a\\\\b \\cos \\"q\\""}}</tool_call>'
    assert parse_tool_call_lenient(mixed)["arguments"]["query"] == 'a\\b \\cos "q"'
    assert parse_tool_call_lenient("<tool_call>{not json</tool_call>") is None
    assert parse_tool_call_lenient("no call here") is None


# ---------------------------------------------------------------- answer recovery

CALL = '<tool_call>\n{"name": "web_search", "arguments": {"query": "%s"}}\n</tool_call>'
ANNOUNCE = "We now proceed to compute this with the code generator."


class FakeModel:
    def __init__(self, script):
        self.script = list(script)
        self.prompts_seen = []
        self.config = SimpleNamespace(supports_thinking=False, family="qwen3")

    def apply_chat_template(self, messages, use_thinking=False, force_tool_call=False):
        return "\n".join(m["content"] for m in messages)

    def generate(self, prompts):
        out = []
        for p in prompts:
            self.prompts_seen.append(p)
            text = self.script.pop(0) if self.script else "still thinking"
            out.append(SimpleNamespace(text=text, usage={}))
        return out

    def cleanup(self):
        pass


class FakeSearch:
    name = "web_search"

    def __init__(self):
        self.queries = []

    def execute(self, query, **kw):
        self.queries.append(query)
        return ToolResult(output="result for " + query, success=True)


def make_orch(script, recovery, max_turns=10):
    reg = ToolRegistry()
    search = FakeSearch()
    reg.register(search)
    model = FakeModel(script)
    orch = AgenticOrchestrator(
        model_provider=model, tool_registry=reg, max_turns=max_turns, answer_recovery=recovery
    )
    return orch, model, search


def batch(orch):
    return orch.run_batch(questions=["Q?"], question_ids=[0], system_prompts=["SYS"])[0]


def single(orch):
    return orch.run("Q?", 0, "SYS")


@pytest.mark.parametrize("run", [batch, single])
def test_off_finishes_on_announcement_as_before(run):
    orch, model, _ = make_orch(["plan", ANNOUNCE, "\\boxed{7}"], recovery=False)
    st = run(orch)
    assert st.finished and st.answer is None and st.turn == 1
    assert "answer_nudges" not in st.metadata


@pytest.mark.parametrize("run", [batch, single])
def test_on_nudges_once_then_takes_the_answer(run):
    orch, model, _ = make_orch(["plan", ANNOUNCE, "\\boxed{7}"], recovery=True)
    st = run(orch)
    assert st.answer == "7" and st.turn == 2
    assert st.metadata["answer_nudges"] == 1
    assert ANSWER_NUDGE in model.prompts_seen[2] and ANNOUNCE in model.prompts_seen[2]
    assert ANSWER_NUDGE not in model.prompts_seen[1]
    assert all(ANSWER_NUDGE not in m["content"] for m in st.messages)
    assert "_answer_nudge" not in st.metadata


@pytest.mark.parametrize("run", [batch, single])
def test_on_nudged_turn_can_make_the_call(run):
    orch, model, search = make_orch(["plan", ANNOUNCE, CALL % "q1", "\\boxed{A}"], recovery=True)
    st = run(orch)
    assert search.queries == ["q1"] and st.answer == "A"
    assert ANSWER_NUDGE not in model.prompts_seen[3]  # nudge used for one prompt only


@pytest.mark.parametrize("run", [batch, single])
def test_on_nudges_at_most_once(run):
    orch, _, _ = make_orch(["plan", ANNOUNCE, "still no answer"], recovery=True)
    st = run(orch)
    assert st.finished and st.answer is None and st.metadata["answer_nudges"] == 1


@pytest.mark.parametrize("run", [batch, single])
def test_on_no_nudge_without_a_turn_left(run):
    orch, _, _ = make_orch(["plan", ANNOUNCE], recovery=True, max_turns=1)
    st = run(orch)
    assert st.finished and st.answer is None and "answer_nudges" not in st.metadata


@pytest.mark.parametrize("run", [batch, single])
def test_on_recovers_a_call_with_a_stray_backslash(run):
    orch, _, search = make_orch(["plan", BAD_ESCAPE, "\\boxed{A}"], recovery=True)
    st = run(orch)
    assert search.queries == ["max of |\\cos(c)|"]
    assert st.answer == "A" and st.metadata["recovered_tool_calls"] == 1


def test_off_leaves_a_call_with_a_stray_backslash_unparsed():
    orch, _, search = make_orch(["plan", BAD_ESCAPE, "\\boxed{A}"], recovery=False)
    st = batch(orch)
    assert search.queries == [] and st.answer is None


def test_on_turn_with_an_answer_is_not_nudged():
    orch, model, _ = make_orch(["plan", "Final Answer: 5"], recovery=True)
    st = batch(orch)
    assert st.answer == "5" and "answer_nudges" not in st.metadata


# ---------------------------------------------------------------- config


@pytest.mark.parametrize(
    "path, expected",
    [
        (
            "experiments/configs/qwen3/agentflow/aime/qwen8B_subagent_tools_none.yaml",
            "57a87b68086202a9d2c5151bbda7e173bf99fcd0c2997b557fb187f8debd7835",
        ),
        (
            "experiments/configs/rsi/phase2/collect_qwen3_8b.yaml",
            "967ff4ba2c073eaf6fd4f44fb96150bcf9d525ba60fc2796b7fef26c10fb32e8",
        ),
    ],
)
def test_existing_fingerprints_unchanged(path, expected):
    """Hashes recorded before the flags existed."""
    assert config_fingerprint(load_experiment_config(REPO / path)) == expected


def test_flags_change_the_fingerprint():
    base = ExperimentConfig.model_validate({"name": "x"})
    a = ExperimentConfig.model_validate({"name": "x", "answer_recovery": True})
    b = ExperimentConfig.model_validate({"name": "x", "tools": {"code_error_feedback": True}})
    assert len({config_fingerprint(base), config_fingerprint(a), config_fingerprint(b)}) == 3
    assert base.answer_recovery is False and base.tools.code_error_feedback is False


def test_recovery_metadata_prefix_and_empty_default():
    from agent_engine.core.orchestrator import recovery_metadata
    from agent_engine.core.state import ExecutionState

    st = ExecutionState(question="q", question_id=0, messages=[])
    assert recovery_metadata(st) == {}
    st.metadata.update(answer_nudges=1, _answer_nudge=[{}], subagent_calls=[])
    assert recovery_metadata(st, prefix="control_") == {"control_answer_nudges": 1}
