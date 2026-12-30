from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from benchmarks.utils.laminar import LaminarEvalMetadata
from openhands.sdk import LLM, Event, get_logger
from openhands.sdk.critic import CriticBase
from openhands.sdk.llm import Metrics
from openhands.sdk.utils.models import OpenHandsModel


logger = get_logger(__name__)


# Tool preset type for selecting which file editing toolset to use
ToolPresetType = Literal["default", "gemini", "gpt5", "planning"]


class PublicSkillSet(BaseModel, frozen=True):
    """Public skills observed at context creation, without their bodies or paths."""

    extensions_ref: str
    names: tuple[str, ...]
    content_sha256: str


class EvalMetadata(BaseModel):
    llm: LLM
    dataset: str
    dataset_split: str = Field(default="test")
    max_iterations: int
    eval_output_dir: str
    details: dict[str, Any] | None = None
    prompt_path: str | None = Field(
        default=None, description="Path to the prompt template file"
    )
    env_setup_commands: list[str] | None = None
    eval_limit: int = Field(
        default=0, description="Number of instances to evaluate, 0 means all"
    )
    n_critic_runs: int = Field(
        default=1,
        ge=1,
        description="Number of critic evaluation runs for iterative mode",
    )
    critic: CriticBase = Field(
        description=(
            "Critic instance to use for evaluation. "
            "Critics determine whether an agent's output is considered successful "
            "and whether another attempt should be made in iterative evaluation mode. "
            "If None, a PassCritic will be used (always accepts the output)."
        ),
    )
    selected_instances_file: str | None = Field(
        default=None,
        description="Path to text file containing instance IDs to select "
        "(one per line)",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of retries for instances that throw exceptions",
    )
    workspace_type: Literal["docker", "remote", "apptainer"] = Field(
        default="docker",
        description="Type of workspace to use, e.g., 'docker', 'remote', or 'apptainer'",
    )
    base_resource_factor: int = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "Base resource factor for runtime allocation. "
            "When a runtime crashes, this will be exponentially increased "
            "(2^runtime_failure_count) up to max_resource_factor."
        ),
    )
    max_resource_factor: int = Field(
        default=8,
        ge=1,
        le=16,
        description="Maximum resource factor to use after retries.",
    )
    enable_delegation: bool = Field(
        default=False,
        description="Enable sub-agent delegation tools for the agent",
    )
    enable_condenser: bool = Field(
        default=True,
        description="Enable the context condenser to manage conversation history",
    )
    condenser_max_size: int = Field(
        default=240,
        ge=1,
        description="Maximum number of events before the condenser activates",
    )
    condenser_max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of prompt tokens before the condenser activates",
    )
    condenser_max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum output tokens for LLM-generated condenser summaries",
    )
    condenser_keep_first: int = Field(
        default=2,
        ge=0,
        description="Number of initial events to always keep when condensing",
    )
    lmnr: LaminarEvalMetadata | None = Field(
        default=None,
        description="Laminar evaluation metadata",
    )
    tool_preset: ToolPresetType = Field(
        default="default",
        description=(
            "Tool preset for file editing. 'default' uses FileEditorTool, "
            "'gemini' uses read_file/write_file/edit/list_directory, "
            "'gpt5' uses apply_patch tool, "
            "'planning' uses planning-mode tools."
        ),
    )
    agent_type: Literal["default", "acp-claude", "acp-codex", "acp-gemini"] = Field(
        default="default",
        description=(
            "Agent type to use: 'default' for standard Agent, "
            "'acp-claude' for ACPAgent with Claude Code, "
            "'acp-codex' for ACPAgent with Codex, "
            "'acp-gemini' for ACPAgent with Gemini CLI"
        ),
    )
    openhands_sdk_version: str | None = Field(
        default=None,
        description=(
            "Version of the openhands-sdk package executing this evaluation, "
            "as reported by importlib.metadata.version('openhands-sdk'). Set "
            "automatically by Evaluation.model_post_init(). Downstream tooling "
            "(e.g. push-to-index) reads this to populate the index repo's "
            "agent_version field for default-agent runs without needing the "
            "operator to type it as a workflow input."
        ),
    )
    public_skill_sets: list[PublicSkillSet] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Distinct public skill sets observed in this instance attempt, "
            "or across the attempt files for run-level metadata. Absent if "
            "the public skill loader was never called or provenance is unknown."
        ),
    )
    acp_agent_name: str | None = Field(
        default=None,
        description=(
            "ACP agent package name (e.g. '@agentclientprotocol/claude-agent-"
            "acp'), reported by the ACP server during its initialize "
            "handshake. Only set for agent_type values starting with 'acp-'. "
            "Back-written to metadata.json by Evaluation."
            "_stamp_acp_metadata_from_outputs() from the first completed "
            "instance's test_result; the authoritative capture path is "
            "benchmarks.utils.acp.add_acp_agent_metadata()."
        ),
    )
    acp_agent_version: str | None = Field(
        default=None,
        description=(
            "ACP agent version (e.g. '0.25.0'), reported by the ACP server "
            "during its initialize handshake. Only set for agent_type values "
            "starting with 'acp-'. Back-written to metadata.json by Evaluation"
            "._stamp_acp_metadata_from_outputs() from the first completed "
            "instance's test_result. For ACP runs this is the value "
            "downstream tooling (push-to-index) should use as the index "
            "repo's agent_version, NOT openhands_sdk_version."
        ),
    )


EvalInstanceID = str


class EvalInstance(BaseModel):
    """
    Represents a single evaluation instance.

    This class provides a structured way to represent instances across different
    benchmarks while maintaining flexibility through the generic data field.
    """

    id: EvalInstanceID = Field(..., description="Mandatory unique identifier")
    data: dict[str, Any] = Field(
        ..., description="Generic data field for benchmark-specific content"
    )


class RemoteRuntimeAllocation(BaseModel):
    """Mapping of instance → remote runtime (pod) for correlation/debugging.

    Only populated for APIRemoteWorkspace allocations to capture the pod/runtime_id
    used for an attempt/retry so logs can be tied back to instance runs even after
    the pod is gone. Requires at least a runtime_id or session_id to avoid
    meaningless records.
    """

    runtime_id: str | None = Field(
        default=None, description="Runtime/pod identifier from the runtime API"
    )
    session_id: str | None = Field(
        default=None, description="Session identifier used when creating the runtime"
    )
    runtime_url: str | None = Field(
        default=None, description="Base URL for the runtime, if available"
    )
    resource_factor: int | None = Field(
        default=None, description="Resource factor requested for the runtime"
    )
    critic_attempt: int | None = Field(
        default=None, description="Outer critic attempt (1-indexed)"
    )
    retry: int | None = Field(
        default=None, description="Inner retry within the critic attempt (1-indexed)"
    )
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the runtime was allocated",
    )

    @model_validator(mode="after")
    def _require_identifier(self):
        if not self.runtime_id and not self.session_id:
            raise ValueError("runtime_id or session_id is required for remote runtime")
        return self


class EvalOutput(OpenHandsModel):
    """
    Evaluation output model.

    Uses OpenHandsModel to ensure pydantic schemas are properly rebuilt when
    new discriminated union types (like Browser actions/observations) are registered.
    This prevents deserialization errors when loading results that contain
    dynamically registered event types.
    """

    # NOTE: User-specified
    instance_id: str
    attempt: int = Field(
        default=1,
        ge=1,
        description="Attempt number for iterative runs (1-indexed)",
    )
    # output of the evaluation
    # store anything that is needed for the score calculation
    test_result: dict[str, Any]

    instruction: str | None = None

    # Interaction info
    metadata: EvalMetadata | None = None
    history: list[Event] = Field(default_factory=list)
    metrics: Metrics | None = None
    error: str | None = None

    # Optionally save the input test instance
    instance: dict[str, Any] | None = None
    runtime_runs: list[RemoteRuntimeAllocation] | None = Field(
        default=None,
        description=(
            "Remote runtime allocations (pod/session mapping) for this instance"
        ),
    )
