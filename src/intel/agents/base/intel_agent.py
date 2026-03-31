"""
Intel Agent Base Class.
"""

import json
import re

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

try:
    from langchain_core.messages import (
        SystemMessage, 
        HumanMessage, 
        ToolMessage, 
        ToolCall
    )
    from langchain_core.messages.base import BaseMessage
    from langchain_openai.chat_models import AzureChatOpenAI
except Exception:  # pragma: no cover - standalone fallback
    SystemMessage = HumanMessage = ToolMessage = ToolCall = object  # type: ignore
    BaseMessage = object  # type: ignore
    AzureChatOpenAI = None  # type: ignore

from langfuse import Langfuse, LangfuseSpan
from langfuse.model import TextPromptClient
from langfuse.types import TraceContext
from pydantic import BaseModel

from intel.agents.base.data_models import (
    AgentState, 
    AgentSpec, 
    AgentStatus, 
    AgentType, 
    AgentResponse,
    ToolType, 
    PromptLocation, 
    LLMInput
)
from intel.agents.tools.base import get_tool
from intel.agents.prompts import PromptLoadingError, get_prompt


class IntelAgent(ABC):
    """
    Base class for constructing intel agents.

    An intel agent is constructed by specifying an 'AgentSpec' object, which encapsulates
    all its main configs.
    
    The 'build_state' method must be developed to parse an 'AgentState' object
    into an object that will be passed as 'HumanMessage' to the LLM.
    """

    def __init__(self, spec: AgentSpec, langfuse_client: Langfuse | None = None) -> None:
        """
        Initializes the IntelAgent class.

        Args:
            spec (AgentSpec): The specification for the agent.
            langfuse_client (Langfuse | None): An optional Langfuse client for tracing.
        """
        
        self.spec = spec
        self.langfuse_client = langfuse_client

    @property
    def llm(self) -> AzureChatOpenAI:
        """
        Returns the LLM instance.
        """

        if not hasattr(self, "_llm"):
            if AzureChatOpenAI is None:
                raise RuntimeError(
                    "langchain_openai is not available in this environment."
                )
            self._llm = AzureChatOpenAI(
                azure_endpoint=self.spec.api_endpoint,
                api_key=self.spec.api_key,
                api_version=self.spec.api_version,
                deployment_name=self.spec.model_name,
                temperature=self.spec.temperature,
                max_tokens=self.spec.max_tokens
            )

            llm_tools = [
                get_tool(tool_name)["function"]
                for tool_name in self.spec.tools
                if get_tool(tool_name)
                and get_tool(tool_name)["type"] == ToolType.LLM_TOOL
            ]

            if llm_tools:
                self._llm = self._llm.bind_tools(
                    llm_tools, 
                    strict=True,
                    response_format=self.spec.output_format
                )
            elif self.spec.output_format:
                self._llm = self._llm.with_structured_output(self.spec.output_format)

        return self._llm
    
    @property
    def agent_type(self) -> AgentType:
        """
        Returns the agent type.
        """

        return self.spec.agent_type
    
    @property
    def system_prompt(self) -> str | TextPromptClient:
        """
        Returns the system prompt.
        """

        if not hasattr(self, "_system_prompt"):
            match self.spec.prompt_location:
                case None:
                    if not self.spec.prompt_text:
                        raise PromptLoadingError("Prompt text must be provided if prompt location is None.")
                    
                    self._system_prompt = self.spec.prompt_text

                case PromptLocation.LANGFUSE.value:
                    if not self.langfuse_client:
                        raise PromptLoadingError("Langfuse client required for LANGFUSE prompts")
                    
                    if (not self.spec.prompt_path 
                        or not self.spec.prompt_label 
                        ):
                        raise PromptLoadingError(
                            "Prompt path, label, and version must be specified for LANGFUSE prompts."
                        )
                    
                    self._system_prompt = self.langfuse_client.get_prompt(
                        name=self.spec.prompt_path,
                        label=self.spec.prompt_label,
                        version=self.spec.prompt_version
                    )
                
                case PromptLocation.LOCAL.value:
                    if not self.spec.prompt_path:
                        raise PromptLoadingError(
                            "Prompt path must be specified for LOCAL prompts."
                        )
                    with open(self.spec.prompt_path, "r") as f:
                        self._system_prompt = f.read()
                
                case PromptLocation.MODULE.value:
                    self._system_prompt = get_prompt(self.spec.prompt_name)
                
                case _:
                    raise PromptLoadingError(
                        "Failed to load the prompt."
                        f" Location: {self.spec.prompt_location}."
                        f" Name: {self.spec.prompt_name}."
                    )
        
        return self._system_prompt
    
    @abstractmethod
    def build_input(self, state: AgentState) -> LLMInput:
        """
        Build the input for the LLM from the agent state.

        Args:
            state (AgentState): The current state of the agent.
        
        Returns:
            The input to be passed to the LLM.
        """
    
    def _check_dependencies(self, state: AgentState) -> bool:
        """
        Check if all dependencies are met in the current state.
        """

        for dep in self.spec.depends_on:
            if dep not in state.agent_results:
                return False
            if state.agent_results[dep].get("status") != "completed":
                return False
        
        return True
    
    def _run_state_tools(self, state: AgentState, trace: LangfuseSpan | None = None) -> AgentResponse:
        """
        Execute state transformation tools sequentially.
        """

        tools_executed = []
        for tool_name in self.spec.tools:
            tool_info = get_tool(tool_name)
            
            if tool_info and tool_info["type"] == ToolType.STATE_TRANSFORM:
                tool_span: LangfuseSpan | None = None
                if trace:
                    trace_context = TraceContext(
                        trace_id=trace.trace_id,
                        parent_span_id=trace.id
                    )
                    tool_span = self.langfuse_client.start_as_current_observation(
                        trace_context=trace_context,
                        as_type="span",
                        name=f"tool:{tool_name}",
                        input=state.model_dump(),
                        metadata={"tool": tool_name}
                    )
                
                try:
                    result = tool_info["function"](state)

                    if tool_span:
                        tool_span.update(
                            output=result
                        )
                        tool_span.end()
                
                except Exception as e:
                    if tool_span:
                        tool_span.update(
                            status_message=f"Tool failed: {str(e)}",
                            level="ERROR"
                        )
                        tool_span.end()
                    raise
            
                tools_executed.append(tool_name)
        
        return AgentResponse(
            response=result,
            tool_executed=tools_executed,
            timestamp=datetime.now().isoformat(),
            agent=self.spec.agent_name,
            status="completed"
        )
    
    def _format_llm_payload(self, llm_input: LLMInput) -> list[BaseMessage]:
        """
        Format the LLM input into a list of messages to be passed to the LLM,
        langchain-style.
        """
        
        human_input = llm_input.human_input
        image_base64 = llm_input.image_base64
        system_prompt_input = llm_input.system_prompt_input or {}

        match self.spec.prompt_location:
            case PromptLocation.LANGFUSE.value:
                system_prompt_payload = self.system_prompt.compile(**system_prompt_input)
            case PromptLocation.LOCAL.value:
                system_prompt_payload = self.system_prompt.format(**system_prompt_input)
            case PromptLocation.MODULE.value:
                system_prompt_payload = self.system_prompt.format(**system_prompt_input)
            case None:
                system_prompt_payload = self.system_prompt.format(**system_prompt_input)
            case _:
                raise PromptLoadingError(
                    "Failed to format the prompt."
                    f" Location: {self.spec.prompt_location}."
                    f" Name: {self.spec.prompt_name}."
                    f" Inputs: {system_prompt_input}."
                )
        
        human_message_payload = [
            {
                "type": "text",
                "text": human_input
            }
        ]
        if image_base64 is not None:
            human_message_payload.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_base64}"
                    }
                }
            )

        messages = [
            SystemMessage(content=system_prompt_payload),
            HumanMessage(content=human_message_payload)
        ]

        return messages
    
    def _run_llm(self, state: AgentState, trace: LangfuseSpan | None = None) -> AgentResponse:
        """
        Execute the LLM with the built input.
        """

        llm_input = self.build_input(state)
        
        messages = self._format_llm_payload(llm_input)

        generation: LangfuseSpan | None = None
        if trace:
            trace_context = TraceContext(
                trace_id=trace.trace_id,
                parent_span_id=trace.id
            )
            generation = self.langfuse_client.start_as_current_observation(
                trace_context=trace_context,
                as_type="generation",
                name=f"llm_generation:{self.spec.agent_name}",
                input=messages,
                model=self.spec.model_name
            )

        try:
            tool_call_count = 0
            while True:
                response = self.llm.invoke(messages)
                messages.append(response)
                
                if not hasattr(response, "tool_calls") or not response.tool_calls:
                    break
                
                tool_results = self._run_llm_tools(response.tool_calls, trace)
                
                step_tool_messages = []
                for tool_result in tool_results:
                    step_tool_messages.append(
                        ToolMessage(
                            tool_call_id=tool_result["id"],
                            content=json.dumps(tool_result["result"])
                        )
                    )
                tool_call_count += len(step_tool_messages)

                messages.extend(step_tool_messages)

            # If using structured output, response may already be a model/dict.
            # If using regular LLM output, response has .content attribute.
            if isinstance(response, (str, dict)) or not hasattr(response, "content"):
                response_content = response
            else:
                response_content = response.content
            response_content = self._normalize_response_content(response_content)

            if generation:
                generation.update(
                    output=response_content,
                    metadata={
                        "tool_calls": tool_call_count,
                        "has_tools": self.spec.has_llm_tools
                    }
                )
                generation.end()

            return AgentResponse(
                response=response_content,
                tool_calls=tool_call_count,
                timestamp=datetime.now().isoformat(),
                agent=self.spec.agent_name,
                status="completed"
            )
        
        except Exception as e:
            if generation:
                generation.update(
                    status_message=f"LLM execution failed: {str(e)}",
                    level="ERROR"
                )
                generation.end()
            raise

    def _extract_text_from_response_content(self, content: Any) -> str | None:
        """Extract plain text from LLM response content variants."""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_chunks: list[str] = []
            for item in content:
                if isinstance(item, str):
                    text_chunks.append(item)
                    continue
                if isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        text_chunks.append(str(item.get("text")))
                    elif item.get("text"):
                        text_chunks.append(str(item.get("text")))
            joined = "\n".join(chunk.strip() for chunk in text_chunks if chunk.strip())
            return joined or None
        if isinstance(content, dict):
            if content.get("text"):
                return str(content.get("text"))
        return None

    def _parse_json_payload(self, text: str) -> Any | None:
        """Parse JSON payload from raw text, including fenced/code-style output."""

        if not text or not isinstance(text, str):
            return None

        raw = text.strip()
        if not raw:
            return None

        # Remove markdown fences when present.
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
            raw = raw.strip()

        for candidate in (raw,):
            try:
                return json.loads(candidate)
            except Exception:
                pass

        # Fallback: extract the first JSON object/array fragment.
        obj_start = raw.find("{")
        obj_end = raw.rfind("}")
        if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
            fragment = raw[obj_start : obj_end + 1]
            try:
                return json.loads(fragment)
            except Exception:
                pass

        arr_start = raw.find("[")
        arr_end = raw.rfind("]")
        if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
            fragment = raw[arr_start : arr_end + 1]
            try:
                return json.loads(fragment)
            except Exception:
                pass

        return None

    def _normalize_response_content(self, response_content: Any) -> Any:
        """Normalize LLM response content to structured payload when possible.

        Behavior:
        - Preserves plain content when no `output_format` is configured.
        - Parses JSON-string outputs into dict/list.
        - Validates/coerces parsed payloads through `output_format` when provided.
        """

        output_model = self.spec.output_format

        if isinstance(response_content, BaseModel):
            return (
                response_content.model_dump()
                if hasattr(response_content, "model_dump")
                else response_content.dict()
            )

        parsed: Any = response_content
        if isinstance(response_content, str):
            json_payload = self._parse_json_payload(response_content)
            if json_payload is not None:
                parsed = json_payload
        elif isinstance(response_content, (list, dict)):
            parsed = response_content
        else:
            extracted = self._extract_text_from_response_content(response_content)
            if extracted is not None:
                json_payload = self._parse_json_payload(extracted)
                parsed = json_payload if json_payload is not None else extracted

        if output_model is None:
            return parsed

        try:
            if isinstance(parsed, BaseModel):
                model_obj = parsed
            else:
                model_obj = output_model.model_validate(parsed)
            return (
                model_obj.model_dump()
                if hasattr(model_obj, "model_dump")
                else model_obj.dict()
            )
        except Exception:
            return parsed

    def _run_llm_tools(self, tool_calls: list[ToolCall], trace: LangfuseSpan = None) -> list[dict]:
        """
        Execute tools called by the LLM.
        """
        
        results = []
        
        for tool_call in tool_calls:
            tool_call_id = tool_call.get('id')
            tool_name = tool_call.get('name')
            tool_args = tool_call.get('args', {})
            
            tool_span = None
            if trace:
                trace_context = TraceContext(
                    trace_id=trace.trace_id,
                    parent_span_id=trace.id
                )
                tool_span = self.langfuse_client.start_observation(
                    trace_context=trace_context,
                    as_type="span",
                    name=f"llm_tool:{tool_name}",
                    input=tool_args,
                    metadata={"llm_tool": tool_name}
                )
            
            try:
                tool_info = get_tool(tool_name)
                
                if tool_info and tool_info["type"] == ToolType.LLM_TOOL:
                    result = tool_info["function"](**tool_args)
                    results.append({
                        "id": tool_call_id,
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result
                    })
                    
                    if tool_span:
                        tool_span.update(
                            output={"result": result}
                        )
                        tool_span.end()
                        
            except Exception as e:
                error_result = f"Tool execution failed: {str(e)}"
                results.append({
                    "id": tool_call_id,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": error_result,
                    "error": True
                })
                
                if tool_span:
                    tool_span.update(
                        output={"error": error_result},
                        level="ERROR"
                    )
                    tool_span.end()
        
        return results

    def run(self, state: AgentState, config: dict[str, dict[str, Any]] | None = None) -> AgentState:
        """
        Execute the agent over the given state.

        Args:
            state (AgentState): The current state of the system.
            config (dict[str, dict[str, Any]] | None): Optional configuration for execution.

        Returns:
            AgentState: The updated state after agent execution.
        """
        # Check if the state depends on other agents
        # If yes, and they are not present, return waiting state
        if not self._check_dependencies(state):
            return state.model_copy(
                status=AgentStatus.WAITING_INPUT,
                current_agent=self.spec.agent_name
            )
        if state.iteration >= state.max_iterations:
            return state.model_copy(
                status=AgentStatus.FAILED,
                agent_results={
                    **state.agent_results,
                    f"{self.spec.agent_name}_error": "Max iterations exceeded"
                }
            )
        
        # Prepare new state with updated agent info
        new_state = state.model_copy(
            current_agent=self.spec.agent_name,
            previous_agents=state.previous_agents + [self.spec.agent_name],
            iteration=state.iteration + 1
        )
    
        try:
            trace_id = None
            parent_id = None

            if config:
                cfg = config.get("configurable", {})
                trace_id = cfg.get("langfuse_trace_id")
                parent_id = cfg.get("langfuse_parent_observation_id")
            
            trace_context = TraceContext(trace_id=trace_id, parent_span_id=parent_id)
            agent_span: LangfuseSpan | None = None
            
            if trace_id and parent_id:
                with self.langfuse_client.start_as_current_observation(
                    as_type="span",
                    name=f"agent:{self.spec.agent_name}",
                    trace_context=trace_context
                ) as agent_span:
                    try:
                        # Generate new state by applying tools if applicable 
                        if self.spec.has_state_tools:
                            state_tool_result = self._run_state_tools(new_state, agent_span)
                            new_state = new_state.model_copy(
                                agent_results={
                                    **new_state.agent_results, 
                                    self.spec.agent_name: state_tool_result
                                },
                                analyses={
                                    **new_state.analyses, 
                                    self.spec.agent_name: state_tool_result.response
                                }
                            )

                        # Generate llm results
                        if self.agent_type == AgentType.LLM_ONLY or self.spec.has_llm_tools:
                            llm_result = self._run_llm(new_state, agent_span)
                            new_state = new_state.model_copy(
                                agent_results={
                                    **new_state.agent_results, 
                                    self.spec.agent_name: llm_result
                                },
                                analyses={
                                    **new_state.analyses, 
                                    self.spec.agent_name: llm_result.response
                                }
                            )
                        
                        agent_span.update(output=new_state.model_dump())
                        
                        return new_state.model_copy(
                            status=AgentStatus.COMPLETED
                        )
                    except Exception as e:
                        agent_span.update(
                            status_message=f"Error in executing the agent: {str(e)}",
                            level="ERROR"
                        )
                        raise
            else:
                # Execute without langfuse tracing
                try:
                    # Generate new state by applying tools if applicable 
                    if self.spec.has_state_tools:
                        state_tool_result = self._run_state_tools(new_state)
                        new_state = new_state.model_copy(
                            agent_results={
                                **new_state.agent_results, 
                                self.spec.agent_name: state_tool_result
                            },
                            analyses={
                                **new_state.analyses, 
                                self.spec.agent_name: state_tool_result.response
                            }
                        )

                    # Generate llm results
                    if self.agent_type == AgentType.LLM_ONLY or self.spec.has_llm_tools:
                        llm_result = self._run_llm(new_state)
                        new_state = new_state.model_copy(
                            agent_results={
                                **new_state.agent_results, 
                                self.spec.agent_name: llm_result
                            },
                            analyses={
                                **new_state.analyses, 
                                self.spec.agent_name: llm_result.response
                            }
                        )
                    
                    return new_state.model_copy(
                        status=AgentStatus.COMPLETED
                    )
                except Exception as e:
                    raise
            
        except Exception as e:
            error_state = state.model_copy(
                status=AgentStatus.FAILED,
                agent_results={
                    **state.agent_results,
                    f"{self.spec.agent_name}_error": str(e)
                }
            )
            
            return error_state
