"""Jobs 004 to 010 take an optional SUBSET that points them at a subset folder."""

import re
import subprocess
from pathlib import Path

JOBS = Path(__file__).resolve().parents[2] / "jobs" / "rsi"
VARS = ("COLLECT_DIR", "RESCUE_DIR", "SUBSET_ARG")


def _resolve(job, env):
    """Run the job's SUBSET handling lines (everything that sets one of VARS) and echo them."""
    text = (JOBS / job).read_text()
    start = text.index("# --- subset handling begin")
    end = text.index("# --- subset handling end")
    block = text[start:end]
    script = block + "\n" + "\n".join(f'echo "{v}=[${{{v}:-}}]"' for v in VARS)
    out = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return dict(re.fullmatch(r"(\w+)=\[(.*)\]", line).groups() for line in out.splitlines())


def test_bash_syntax():
    for job in ("004_collect_8b.job", "005_rescue_8b.job", "006_rescue_32b.job"):
        subprocess.run(["bash", "-n", str(JOBS / job)], check=True)


def test_collect_job_paths():
    got = _resolve("004_collect_8b.job", {})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b" and got["SUBSET_ARG"] == ""
    got = _resolve("004_collect_8b.job", {"SUBSET": "200"})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_subset200"
    assert got["SUBSET_ARG"] == "--subset 200"


def test_rescue_jobs_paths():
    for job, name in (("005_rescue_8b.job", "rescue_8b"), ("006_rescue_32b.job", "rescue_32b")):
        got = _resolve(job, {})
        assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b"
        assert got["RESCUE_DIR"] == f"experiments/results/rsi/phase2/{name}"
        assert got["SUBSET_ARG"] == ""
        got = _resolve(job, {"SUBSET": "50"})
        assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_subset50"
        assert got["RESCUE_DIR"] == f"experiments/results/rsi/phase2/{name}_subset50"
        assert got["SUBSET_ARG"] == "--subset 50"


def test_jobs_use_the_variables():
    collect = (JOBS / "004_collect_8b.job").read_text()
    assert '--output-dir "$COLLECT_DIR"' in collect and "$SUBSET_ARG" in collect
    for job in ("005_rescue_8b.job", "006_rescue_32b.job"):
        text = (JOBS / job).read_text()
        assert '"$COLLECT_DIR"/collected_*.jsonl' in text
        assert '--out-dir "$RESCUE_DIR"' in text and "$SUBSET_ARG" in text


def test_subset_must_be_a_positive_integer():
    for job in ("004_collect_8b.job", "005_rescue_8b.job", "006_rescue_32b.job"):
        for bad in ("0", "007", "abc", "-1"):
            try:
                _resolve(job, {"SUBSET": bad})
            except subprocess.CalledProcessError:
                continue
            raise AssertionError(f"{job} accepted SUBSET={bad}")
        assert _resolve(job, {"SUBSET": "10"})["SUBSET_ARG"] == "--subset 10"


def test_math_recovery_pilot_job():
    job = "007_collect_8b_math_recovery.job"
    subprocess.run(["bash", "-n", str(JOBS / job)], check=True)
    got = _resolve(job, {})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_math_recovery"
    assert got["SUBSET_ARG"] == ""
    got = _resolve(job, {"SUBSET": "20"})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_math_recovery_subset20"
    assert got["SUBSET_ARG"] == "--subset 20"
    text = (JOBS / job).read_text()
    assert "--config experiments/configs/rsi/phase2/collect_qwen3_8b_recovery.yaml" in text
    assert "--data-sources deepmath" in text and "--n-samples 3" in text
    assert '--output-dir "$COLLECT_DIR"' in text and "$SUBSET_ARG" in text


def test_math_recovery_pilot_config_matches_job_004_plus_flags():
    from agent_engine.config.loader import load_experiment_config

    root = JOBS.parents[1] / "experiments/configs/rsi/phase2"
    base = load_experiment_config(root / "collect_qwen3_8b.yaml").model_dump()
    pilot = load_experiment_config(root / "collect_qwen3_8b_recovery.yaml").model_dump()
    assert pilot.pop("answer_recovery") is True and base.pop("answer_recovery") is False
    assert pilot["tools"].pop("code_error_feedback") is True
    assert base["tools"].pop("code_error_feedback") is False
    pilot.pop("name"), base.pop("name")
    assert pilot == base


def test_math_recovery_rescue_job():
    job = "008_rescue_8b_math_recovery.job"
    subprocess.run(["bash", "-n", str(JOBS / job)], check=True)
    got = _resolve(job, {})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_math_recovery"
    assert got["RESCUE_DIR"] == "experiments/results/rsi/phase2/rescue_8b_math_recovery"
    got = _resolve(job, {"SUBSET": "20"})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_math_recovery_subset20"
    assert got["RESCUE_DIR"] == "experiments/results/rsi/phase2/rescue_8b_math_recovery_subset20"
    assert got["SUBSET_ARG"] == "--subset 20"
    text = (JOBS / job).read_text()
    assert "--config experiments/configs/rsi/phase2/rescue_qwen3_8b_recovery.yaml" in text
    assert '--out-dir "$RESCUE_DIR"' in text and '"$COLLECT_DIR"/collected_*.jsonl' in text



def test_search_recovery_collection_job():
    job = "009_collect_8b_search_recovery.job"
    subprocess.run(["bash", "-n", str(JOBS / job)], check=True)
    got = _resolve(job, {})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_search_recovery"
    got = _resolve(job, {"SUBSET": "20"})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_search_recovery_subset20"
    assert got["SUBSET_ARG"] == "--subset 20"
    text = (JOBS / job).read_text()
    assert "--config experiments/configs/rsi/phase2/collect_qwen3_8b_recovery.yaml" in text
    assert "--data-sources hotpotqa nq" in text and "--n-samples 3" in text
    assert '--output-dir "$COLLECT_DIR"' in text and "$SUBSET_ARG" in text


def test_search_recovery_collection_job_resume(tmp_path):
    text = (JOBS / "009_collect_8b_search_recovery.job").read_text()
    assert "$RESUME_ARG" in text.split("python scripts/collect_sft_data.py")[1]
    block = text[text.index("# --- resume handling begin") : text.index("# --- resume handling end")]

    def run(env):
        return subprocess.run(
            ["bash", "-c", block + '\necho "[$RESUME_ARG]"'],
            env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True,
        )

    assert run({}).stdout.strip() == "[]"
    done = tmp_path / "collected_x.jsonl"
    done.write_text("")
    assert run({"RESUME": str(done)}).stdout.strip() == f"[--resume {done}]"
    missing = run({"RESUME": str(tmp_path / "nope.jsonl")})
    assert missing.returncode == 1 and "not found" in missing.stdout


def test_search_recovery_rescue_job():
    job = "010_rescue_8b_search_recovery.job"
    subprocess.run(["bash", "-n", str(JOBS / job)], check=True)
    got = _resolve(job, {})
    assert got["COLLECT_DIR"] == "data/training/rsi_phase2/collect_8b_search_recovery"
    assert got["RESCUE_DIR"] == "experiments/results/rsi/phase2/rescue_8b_search_recovery"
    got = _resolve(job, {"SUBSET": "20"})
    assert got["RESCUE_DIR"] == "experiments/results/rsi/phase2/rescue_8b_search_recovery_subset20"
    text = (JOBS / job).read_text()
    assert "--config experiments/configs/rsi/phase2/rescue_qwen3_8b_recovery.yaml" in text
    assert '--out-dir "$RESCUE_DIR"' in text and '"$COLLECT_DIR"/collected_*.jsonl' in text
