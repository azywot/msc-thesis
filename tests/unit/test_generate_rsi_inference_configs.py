import pathlib
import subprocess
import sys

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCHES = ["gaia", "hle", "gpqa", "aime", "musique"]


def _generate(tmp_path):
    for suite in ("rsi_arm_c_inference", "rsi_arm_i_inference"):
        r = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/generate_configs.py"),
                "--suite",
                suite,
                "--output-root",
                str(tmp_path),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr


def _load(root, arm, bench):
    p = root / "qwen3" / "rsi_inference" / arm / bench / "qwen8B_sub8B_none.yaml"
    return yaml.safe_load(p.read_text())


def test_rsi_suites_generate_ten_configs(tmp_path):
    _generate(tmp_path)
    n = 0
    for arm in ("arm_c", "arm_i"):
        for b in BENCHES:
            cfg = _load(tmp_path, arm, b)
            n += 1
            models = cfg["models"]
            assert (
                f"qwen3-8b-rsi-{arm.replace('_', '-')}"
                in models["orchestrator"]["lora_adapter_path"]
            )
            assert models["orchestrator"]["path_or_id"] == "Qwen/Qwen3-8B"
            subs = {k: v for k, v in models.items() if k != "orchestrator"}
            assert subs
            for v in subs.values():
                assert v["path_or_id"] == "Qwen/Qwen3-8B"
                assert "lora_adapter_path" not in v
            assert cfg["thinking_mode"] == "NO"
    assert n == 10


def test_rsi_configs_match_base_reference_splits(tmp_path):
    _generate(tmp_path)
    for arm in ("arm_c", "arm_i"):
        for b in BENCHES:
            ref = yaml.safe_load(
                (
                    REPO
                    / "experiments/configs/qwen3/agentflow"
                    / b
                    / "qwen8B_subagent_tools_none.yaml"
                ).read_text()
            )
            assert _load(tmp_path, arm, b)["dataset"]["split"] == ref["dataset"]["split"]


def test_recovery_suites_are_the_arm_suites_plus_the_flags(tmp_path):
    _generate(tmp_path)
    for suite in ("rsi_arm_c_recovery_inference", "rsi_arm_i_recovery_inference"):
        r = subprocess.run(
            [sys.executable, str(REPO / "scripts/generate_configs.py"), "--suite", suite,
             "--output-root", str(tmp_path)],
            cwd=REPO, capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
    for arm in ("arm_c", "arm_i"):
        for b in BENCHES:
            old = _load(tmp_path, arm, b)
            p = tmp_path / "qwen3" / "rsi_inference_recovery" / arm / b / "qwen8B_sub8B_none.yaml"
            new = yaml.safe_load(p.read_text())
            assert new.pop("answer_recovery") is True and "answer_recovery" not in old
            assert new["tools"].pop("code_error_feedback") is True
            assert "code_error_feedback" not in old["tools"]
            adapter = new["models"]["orchestrator"].pop("lora_adapter_path")
            assert f"qwen3-8b-rsi-{arm.replace('_', '-')}-recovery/" in adapter
            assert "/rsi_inference_recovery/" in new.pop("output_dir")
            for key in ("name", "description", "output_dir"):
                new.pop(key, None), old.pop(key, None)
            old["models"]["orchestrator"].pop("lora_adapter_path")
            new["models"]["orchestrator"].pop("name"), old["models"]["orchestrator"].pop("name")
            assert new == old
