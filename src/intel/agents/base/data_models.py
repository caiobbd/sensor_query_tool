"""
Data models for intel agents.
"""

import uuid

from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field

try:
    from lighthouse_ml.master.config import config
except Exception:  # pragma: no cover - fallback for standalone local tests
    config = {
        "intel": {
            "endpoint_url": "",
            "api_openai": "",
        }
    }

from intel.models.analysis_context import AnalysisContext
from intel.agents.tools.base import ToolType, get_tool


def _safe_config_value(scope: str, key: str, default: str = "") -> str:
    """Safely read a config value without crashing module import.

    The original `shape-intel` model reads from Lighthouse config at import
    time. In this standalone repository, those env scopes may be unavailable.
    """

    try:
        return str(config[scope][key])
    except Exception:
        return default


class AgentStatus(Enum):
    """
    Agent status flags.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_INPUT = "waiting_input"


class PromptLocation(Enum):
    """
    Prompt location.
    """

    LOCAL = "local"
    LANGFUSE = "langfuse"
    MODULE = "module"


class AgentType(Enum):
    """
    Agent type.
    """

    LLM_ONLY = "llm_only"
    TOOL_ONLY = "tool_only"
    LLM_WITH_TOOLS = "llm_with_tools"
    HYBRID = "hybrid"
    UNDEF = "undefined"


class AnalysisResult(AnalysisContext):
    """
    Extended context with agents results.

    This model extends the AnalysisContext to include results produced by agents,
    such as execution history, final analysis, recommendations, confidence levels,
    risk assessments, and additional metadata.

    Attributes:
        agents_execution (list[dict[str, Any]]): History of agent executions.
        final_analysis (str | None): The final analysis produced by the agents.
        recommendations (list[str]): List of recommendations from the agents.
        confidence (str | None): Confidence level of the analysis.
    """

    agents_execution: list[dict[str, Any]] = Field(default_factory=list)
    final_analysis: str | None = None
    confidence: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """
    State passed between agents.

    This model encapsulates the current state of an agent's execution,
    including input context, execution history, accumulated outputs, and tracking information.

    Attributes:
        analysis_context (AnalysisContext): The input analysis context.
        current_agent (str | None): The name of the currently executing agent.
        previous_agents (list[str]): List of previously executed agents.
        agent_results (dict[str, Any]): Results produced by agents.
        analyses (dict[str, str]): Accumulated analyses from agents.
        recommendations (list[str]): Accumulated recommendations from agents.
        execution_id (str): Unique identifier for the execution instance.
        iteration (int): Current iteration count.
        max_iterations (int): Maximum allowed iterations.
        status (AgentStatus): Current status of the agent.
        should_stop (bool): Flag indicating if execution should stop based on agent results.
    """

    # Input info
    analysis_context: AnalysisContext

    # Current execution state
    current_agent: str | None = None
    previous_agents: list[str] = Field(default_factory=list)
    agent_results: dict[str, Any] = Field(default_factory=dict)

    # Accumulated outputs
    analyses: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)
    intermediate_data: dict[str, Any] = Field(default_factory=dict)

    # Tracking
    execution_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    iteration: int = 0
    max_iterations: int = 10
    status: AgentStatus = AgentStatus.PENDING
    should_stop: bool = False

    class Config:
        arbitrary_types_allowed = True

    def model_copy(self, **kwargs):
        """
        Creates a copy with updated fields.
        """

        data = self.model_dump()
        data.update(**kwargs)

        return self.__class__(**data)
    

class AgentSpec(BaseModel):
    """
    Agent specification model.
    
    This model defines the configuration and specifications for an intel agent,
    including its identity, prompt configuration, tool usage, LLM settings, execution
    parameters, dependencies, and metadata. 

    Attributes:
        agent_name (str): Name of the agent.
        agent_description (str): Description of the agent.
        agent_version (str): Version of the agent.
        prompt_name (str): Name of the system prompt.
        prompt_description (str | None): Description of the system prompt.
        prompt_version (str | None): Version of the system prompt.
        prompt_location (PromptLocation | None): Location of the prompt. 
        prompt_path (str | None): Path to the prompt if applicable.
        prompt_label (str | None): Label for the prompt.
        tools (list[str]): List of tool names the agent can use.
        required_inputs (list[str]): List of required input fields.
        produces_outputs (list[str]): List of output fields produced by the agent.
        model_name (str): Name of the LLM model to use.
        api_endpoint (str): API endpoint for the LLM.
        api_key (str): API key for the LLM.
        api_version (str): API version for the LLM.
        temperature (float): Temperature setting for the LLM.
        max_tokens (int): Maximum tokens for the LLM response.
        max_iterations (int): Maximum iterations for agent execution.
        timeout_seconds (int): Timeout in seconds for agent execution.
        retry_attempts (int): Number of retry attempts for execution.
        output_format (BaseModel | None): Expected output format model for structured outputs.
        stopping_condition (callable | None): Optional callable that determines if execution should stop.
            Receives the agent result dict and returns True to stop execution, False to continue.
        depends_on (list[str]): List of agent dependencies.
        optional_dependencies (list[str]): List of optional dependencies.
        tags (list[str]): Tags associated with the agent.
        metadata (dict[str, Any]): Additional metadata for the agent.
    """
    
    # Agent identity
    agent_name: str
    agent_description: str
    agent_version: str = "0.0.1"

    # System prompt configuration [Option A: Langfuse Prompt]
    prompt_name: str | None = None
    prompt_description: str | None = None
    prompt_version: str | None = None
    prompt_location: PromptLocation | None = None
    prompt_path: str | None = None
    prompt_label: str | None = None

    # System prompt configuration [Option B: Local Prompt]
    prompt_text: str | None = None

    # Tool configuration
    tools: list[str] = Field(default_factory=list)
    required_inputs: list[str] = Field(default_factory=list)
    produces_outputs: list[str] = Field(default_factory=list)

    # LLM configuration
    model_name: str = "gpt-4o-mini"
    api_endpoint: str = _safe_config_value("intel", "endpoint_url", "")
    api_key: str = _safe_config_value("intel", "api_openai", "")
    api_version: str = "2024-08-01-preview"
    temperature: float = 0.0
    max_tokens: int = 2500

    # Output configuration
    output_format: type[BaseModel] | None = None
    
    # Stopping condition
    stopping_condition: Callable | None = None
    max_iterations: int = 3
    timeout_seconds: int = 30
    retry_attempts: int = 2

    # Dependencies
    depends_on: list[str] = Field(default_factory=list)
    optional_dependencies: list[str] = Field(default_factory=list)

    activation: Callable[[AgentState], bool] | None = None

    # Metadata
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    class Config:
        use_enum_values = True

    @property
    def has_state_tools(self) -> bool:
        return any(
            get_tool(t) and get_tool(t)["type"] == ToolType.STATE_TRANSFORM
            for t in self.tools
        )

    @property
    def has_llm_tools(self) -> bool:
        return any(
            get_tool(t) and get_tool(t)["type"] == ToolType.LLM_TOOL
            for t in self.tools
        )

    @property
    def agent_type(self) -> AgentType:
        if not self.tools:
            return AgentType.LLM_ONLY
        elif self.has_state_tools and not self.has_llm_tools:
            return AgentType.TOOL_ONLY
        elif self.has_llm_tools and not self.has_state_tools:
            return AgentType.LLM_WITH_TOOLS
        elif self.has_state_tools and self.has_llm_tools:
            return AgentType.HYBRID
        else:
            return AgentType.UNDEF
        

class AgentResponse(BaseModel):
    """
    Standardized response from an agent execution.
    This model defines the structure of the response returned by an agent after execution,
    including the main response content, any tool calls made during execution, timestamps,
    and status information.

    Attributes:
        response (Any): The main response content produced by the agent.
        tools_executed (list[str]): List of tools executed during the agent's operation.
        tool_calls (int): Number of tool calls made during the agent's operation.
        timestamp (str): ISO-formatted timestamp of when the response was generated.
        agent (str): Name of the agent that produced the response.
        status (str): Status of the agent execution (e.g., "completed", "failed").
    """

    response: Any
    tools_executed: list[str] = Field(default_factory=list)
    tool_calls: int = 0
    timestamp: str
    agent: str
    status: str


class LLMInput(BaseModel):
    """
    Input for LLM calls.
    This model defines the structure of input data for LLM calls, including the human input,
    optional image data, and any additional system prompt inputs required for the LLM to generate a response
    based on the provided context.

    Attributes:
        human_input (str): The input provided by the user or agent to the LLM.
        image_base64 (str | None): Optional base64-encoded image data to be included in the LLM input.
        system_prompt_input (dict[str, Any]): Additional inputs for the system prompt, allowing for dynamic data to be passed to the LLM based on the agent's context and requirements.
    """

    human_input: str
    image_base64: str | None = None
    system_prompt_input: dict[str, Any] = Field(default_factory=dict)
