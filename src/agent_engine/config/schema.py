"""Configuration schema for agent_engine experiments."""

from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, field_validator, model_validator

from ..models.base import ModelConfig


class ThinkingMode(Enum):
    """Controls which components use extended thinking (for models that support it)."""
    NO = "NO"
    ORCHESTRATOR_ONLY = "ORCHESTRATOR_ONLY"
    SUBAGENTS_ONLY = "SUBAGENTS_ONLY"
    ALL = "ALL"


class SlurmConfig(BaseModel):
    """SLURM job resource configuration."""
    partition: str = "gpu_h100"
    num_gpus: Optional[int] = 1
    ntasks: int = 1
    cpus_per_task: int = 8
    time: str = "04:00:00"
    conda_env: str = "agent_engine"


class ToolsConfig(BaseModel):
    """Tool enablement and behaviour configuration.

    Attributes:
        enabled_tools: Names of tools to register. Valid values are
            ``"web_search"``, ``"code_generator"``, ``"mind_map"``,
            ``"text_inspector"``, and ``"image_inspector"``.
        direct_tool_call: When ``True`` the orchestrator calls tools directly
            (no sub-agent LLM). When ``False`` each tool spins up its own
            sub-agent LLM for analysis (requires corresponding model entries).
        web_tool_provider: Search API backend — ``"serper"`` or ``"tavily"``.
        max_search_limit: Maximum number of ``web_search`` calls per question.
        top_k_results: Number of search results returned per query.
        max_doc_len: Maximum characters per fetched document snippet.
        max_search_content_chars: Maximum total characters of formatted search results
        passed to the sub-agent LLM before truncation.
        code_error_feedback: When ``True`` a failed ``code_generator`` run returns the
            traceback tail (or a timeout notice plus what was printed before it) to the
            orchestrator instead of an empty string. Off by default so earlier runs stay
            comparable.
    """
    enabled_tools: List[str] = ["web_search", "code_generator"]
    direct_tool_call: bool = True
    return_code: bool = False
    web_tool_provider: str = "serper"
    max_search_limit: int = 10
    top_k_results: int = 5
    max_doc_len: int = 3000
    max_search_content_chars: int = 14000
    code_error_feedback: bool = False


class DatasetConfig(BaseModel):
    """Dataset loading configuration.

    Attributes:
        name: Registered dataset name (e.g. ``"gaia"``, ``"gpqa"``, ``"math500"``).
        split: Dataset split to load (e.g. ``"validation"``, ``"test"``).
        data_dir: Root directory that contains downloaded dataset files.
        subset_num: Number of examples to sample. ``-1`` uses the full split.
    """
    name: str
    split: str
    data_dir: Path = Path("./data")
    subset_num: int = -1

    @field_validator("data_dir", mode="before")
    @classmethod
    def _coerce_data_dir(cls, v):
        if isinstance(v, str):
            return Path(v)
        return v


class ExperimentConfig(BaseModel):
    """Complete experiment configuration loaded from a YAML file.

    This is the top-level config object populated by
    :func:`~agent_engine.config.loader.load_experiment_config`.  Every field
    maps one-to-one to a YAML key; nested objects (``models``, ``tools``,
    ``dataset``, ``slurm``) are automatically parsed into their Pydantic
    counterparts.

    Attributes:
        name: Short experiment identifier (used in output directory names).
        description: Free-text description of the experiment.
        models: Role → :class:`~agent_engine.models.base.ModelConfig` mapping.
            Required roles: ``"orchestrator"``.  Optional roles correspond to
            enabled tool sub-agents (e.g. ``"web_search"``, ``"code_generator"``).
        tools: Tool enablement and behaviour settings.
        dataset: Dataset to evaluate on.
        max_turns: Maximum reasoning turns per question before forcing an answer.
        batch_size: Number of questions to process in one batched generation call.
            ``-1`` groups the entire dataset into a single batch; ``1`` disables
            batching (equivalent to sequential processing).
        seed: Global random seed propagated to all model configs.
        thinking_mode: Which components (if any) use extended ``<think>`` output.
        baseline: When ``True`` the orchestrator skips the planning turn and uses
            a standard growing conversation instead of the structured AgentFlow
            memory prompt. Used as the baseline in the experiments; Defaults to ``False``.
        output_dir: Root directory for experiment result subdirectories.
        use_wandb: Whether to log results to Weights & Biases.
        wandb_project: W&B project name (required when ``use_wandb=True``).
        cache_dir: Root directory for search and URL caches.
        slurm: SLURM resource configuration for HPC job submission.
        answer_recovery: When ``True`` a turn with neither a tool call nor an extractable
            answer gets a lenient tool-call parse (stray LaTeX backslashes escaped) and
            otherwise one nudge turn asking for the call or a ``\\boxed{}`` answer. Off by
            default so earlier runs stay comparable.
    """

    name: str
    description: str = ""
    models: Dict[str, ModelConfig] = {}
    tools: ToolsConfig = ToolsConfig()
    dataset: Optional[DatasetConfig] = None
    max_turns: int = 15
    batch_size: int = -1
    seed: int = 0
    thinking_mode: ThinkingMode = ThinkingMode.NO
    baseline: bool = False
    output_dir: Path = Path("./experiments/results")
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    cache_dir: Path = Path("./cache")
    slurm: SlurmConfig = SlurmConfig()
    gepa_prompt_path: Optional[Path] = None
    prompt_bundle_path: Optional[Path] = None
    answer_recovery: bool = False

    @field_validator(
        "output_dir", "cache_dir", "gepa_prompt_path", "prompt_bundle_path", mode="before"
    )
    @classmethod
    def _coerce_paths(cls, v):
        if isinstance(v, str):
            return Path(v)
        return v

    @model_validator(mode="after")
    def _one_prompt_source(self):
        if self.prompt_bundle_path is not None and self.gepa_prompt_path is not None:
            raise ValueError("prompt_bundle_path and gepa_prompt_path are mutually exclusive")
        if self.prompt_bundle_path is not None and (
            self.baseline or self.tools.direct_tool_call
        ):
            raise ValueError(
                "prompt_bundle_path requires sub-agent mode: baseline and "
                "tools.direct_tool_call must be false"
            )
        return self

    def get_model(self, role: str) -> Optional[ModelConfig]:
        """Return the :class:`ModelConfig` for *role*, or ``None`` if not configured."""
        return self.models.get(role)

    def has_model(self, role: str) -> bool:
        """Return ``True`` if a model is configured for *role*."""
        return role in self.models

    def use_orchestrator_thinking(self) -> bool:
        """Return ``True`` when the orchestrator should generate ``<think>`` output."""
        return self.thinking_mode in (ThinkingMode.ORCHESTRATOR_ONLY, ThinkingMode.ALL)

    def use_subagent_thinking(self) -> bool:
        """Return ``True`` when tool sub-agents should generate ``<think>`` output."""
        return self.thinking_mode in (ThinkingMode.SUBAGENTS_ONLY, ThinkingMode.ALL)
