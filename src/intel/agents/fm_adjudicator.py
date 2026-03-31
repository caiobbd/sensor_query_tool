"""Final adjudicator agent for failure mode decisions with sensor evidence."""

from __future__ import annotations

import json

from typing import Any

from pydantic import BaseModel, Field

from langfuse import Langfuse

from intel.agents.base.data_models import AgentSpec, AgentState, LLMInput
from intel.agents.base.intel_agent import IntelAgent
from intel.agents.tools.sensor_query_tool.playbooks import list_supported_failure_modes
from intel.agents.tools.sensor_query_tool.prompts import load_prompt_with_fallback
from intel.agents.tools.sensor_query_tool.schemas import (
    EvidenceSupportLevel,
    FMAdjudicationResult,
)
from intel.utils.agents.helpers import get_langfuse_client


class FMAdjudicatorAgentResult(FMAdjudicationResult):
    """Pydantic response model for `FMAdjudicatorAgent` outputs."""

    confidence_note: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0 and 1 for the adjudication decision.",
    )


def _coerce_payload_dict(payload: Any) -> dict[str, Any]:
    """Coerce arbitrary payload values into dictionaries when possible."""

    if isinstance(payload, BaseModel):
        if hasattr(payload, "model_dump"):
            return payload.model_dump()
        return payload.dict()

    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}

    if isinstance(payload, dict):
        return payload

    return {}


def _coerce_agent_response_payload(payload: Any) -> dict[str, Any]:
    """Coerce agent result payload and unwrap nested `response` content.

    Upstream agent results often arrive in one of these shapes:
    - Direct structured payload dict
    - AgentResponse-like dict with nested `response` dict
    - AgentResponse-like dict with nested `response` JSON string

    This helper normalizes all of them to the inner structured payload when
    possible, falling back to the outer dict if nested content is unavailable.
    """

    outer = _coerce_payload_dict(payload)
    if not outer:
        return {}

    nested = _coerce_payload_dict(outer.get("response"))
    if nested:
        return nested

    return outer


def _format_fmea_text_from_list(fmea_list: list[dict[str, Any]]) -> str:
    """Format canonical FMEA list into the same multiline text used by FMEA agent."""

    lines: list[str] = []
    for i, fm in enumerate(fmea_list, 1):
        symptoms = fm.get("symptoms", [])
        symptoms_text = ", ".join(symptoms) if isinstance(symptoms, list) else str(symptoms)
        lines.append(
            f"""
        {i}. {fm.get('name')}
        {fm.get('description')}
        Symptoms: {symptoms_text}
        """.rstrip()
        )
    return "\n".join(lines).strip()


def _get_formatted_fmea_text(
    *,
    equipment_type: str | None,
    langfuse_client: Langfuse | None,
) -> str:
    """Get canonical FM reference text from Langfuse with safe fallback."""

    if equipment_type and langfuse_client is not None:
        try:
            fmea_str = langfuse_client.get_prompt(
                name=f"fmea/{str(equipment_type).lower()}",
                label="production",
            ).compile()
            fmea_list = json.loads(fmea_str)
            if isinstance(fmea_list, list):
                normalized = [item for item in fmea_list if isinstance(item, dict)]
                if normalized:
                    return _format_fmea_text_from_list(normalized)
        except Exception:
            pass

    fallback_lines = [f"- {name}" for name in list_supported_failure_modes()]
    return "Fallback failure mode list:\n" + "\n".join(fallback_lines)


def _extract_analyzed_context_names(evidence_payload: dict[str, Any]) -> list[str]:
    """Extract analyzed sensor context names from evidence payload variants."""

    context_names: set[str] = set()

    resolved_roles = evidence_payload.get("resolved_roles", [])
    if isinstance(resolved_roles, dict):
        for sensors in resolved_roles.values():
            if isinstance(sensors, list):
                for sensor in sensors:
                    if sensor:
                        context_names.add(str(sensor))
    elif isinstance(resolved_roles, list):
        for item in resolved_roles:
            if not isinstance(item, dict):
                continue
            sensors = item.get("sensors", [])
            if isinstance(sensors, list):
                for sensor in sensors:
                    if sensor:
                        context_names.add(str(sensor))

    query_results = evidence_payload.get("query_results", [])
    if isinstance(query_results, list):
        for item in query_results:
            if not isinstance(item, dict):
                continue
            signals = item.get("signals", [])
            if isinstance(signals, list):
                for signal in signals:
                    if isinstance(signal, dict):
                        signal_name = signal.get("signal")
                        if signal_name:
                            context_names.add(str(signal_name))

    return sorted(context_names)


class FMAdjudicatorAgent(IntelAgent):
    """Agent that decides final FM output from hypothesis plus evidence payload."""

    def __init__(self, agent_spec: AgentSpec, langfuse_client: Langfuse | None):
        super().__init__(agent_spec, langfuse_client)

    def build_input(self, state: AgentState) -> LLMInput:
        """Build adjudication prompt from upstream hypothesis and evidence results.

        Args:
            state: Graph state containing prior hypothesis and evidence outputs.

        Returns:
            LLMInput describing upstream outputs and decision constraints.
        """

        hypothesis_key = self.spec.metadata.get("hypothesis_agent_key", "fmea_agent")
        evidence_key = self.spec.metadata.get("evidence_agent_key", "sensor_evidence_agent")

        hypothesis_payload = _coerce_agent_response_payload(state.agent_results.get(hypothesis_key))
        evidence_payload = _coerce_agent_response_payload(state.agent_results.get(evidence_key))

        equipment_type = getattr(state.analysis_context, "equipment_type", None)
        fms_text = _get_formatted_fmea_text(
            equipment_type=equipment_type,
            langfuse_client=self.langfuse_client,
        )

        hypothesis_fm = hypothesis_payload.get("failure_mode")
        initial_failure_mode = evidence_payload.get("initial_failure_mode")

        support_level = evidence_payload.get("support_level", EvidenceSupportLevel.INCONCLUSIVE.value)
        evidence_summary = evidence_payload.get("evidence_summary", "No evidence summary was provided.")
        query_results = evidence_payload.get("query_results", [])
        missing_roles = evidence_payload.get("missing_roles", [])
        warnings = evidence_payload.get("warnings", [])
        analyzed_context_names = _extract_analyzed_context_names(evidence_payload)

        content_text = f"""
ADJUDICATION REQUEST:
Initial hypothesis failure mode: {hypothesis_fm or "N/A"}
Evidence payload initial_failure_mode: {initial_failure_mode or "N/A"}
Evidence support level: {support_level}
Analyzed sensor context_names: {analyzed_context_names}

Canonical failure mode references:
{fms_text}

Evidence packet:
- query_results: {query_results}
- missing_roles: {missing_roles}
- warnings: {warnings}

Evidence summary:
{evidence_summary}

Rules:
- Make a case-by-case decision.
- You may revise failure_mode only within the Canonical failure mode references above.
- If evidence is inconclusive or weak, keep reasoning conservative and explain uncertainty.
- In `reasoning`, cite at least one exact context_name from `Analyzed sensor context_names` when the list is not empty.
- `confidence_note` must be a numeric score between 0 and 1.
- Return fields: is_failure_mode, failure_mode, reasoning, drop_reason, confidence_note.
"""
        return LLMInput(
            human_input=content_text.strip(),
            system_prompt_input={
                "hypothesis_agent_key": hypothesis_key,
                "evidence_agent_key": evidence_key,
            },
        )


FM_ADJUDICATOR_AGENT_NAME = "fm_adjudicator_agent"


fm_adjudicator_spec = AgentSpec(
    agent_name=FM_ADJUDICATOR_AGENT_NAME,
    agent_description="Produces final failure mode decision using hypothesis and evidence.",
    prompt_text="",
    tools=[],
    depends_on=["fmea_agent", "sensor_evidence_agent"],
    output_format=FMAdjudicatorAgentResult,
    model_name="gpt-4.1-mini",
    metadata={
        "hypothesis_agent_key": "fmea_agent",
        "evidence_agent_key": "sensor_evidence_agent",
    },
)


def get_fm_adjudicator_agent(
    *,
    hypothesis_agent_key: str = "fmea_agent",
    evidence_agent_key: str = "sensor_evidence_agent",
    langfuse_prompt_path: str = "fm_adjudicator",
    langfuse_prompt_label: str = "production",
) -> FMAdjudicatorAgent:
    """Factory that creates a configured `FMAdjudicatorAgent`.

    Args:
        hypothesis_agent_key: Upstream hypothesis result key in `agent_results`.
        evidence_agent_key: Upstream evidence result key in `agent_results`.
        langfuse_prompt_path: Langfuse prompt path to load when available.
        langfuse_prompt_label: Langfuse prompt label to load.

    Returns:
        Configured `FMAdjudicatorAgent` with prompt text resolved.
    """

    langfuse_client = get_langfuse_client()
    prompt_text = load_prompt_with_fallback(
        prompt_name="fm_adjudicator",
        langfuse_client=langfuse_client,
        langfuse_path=langfuse_prompt_path,
        langfuse_label=langfuse_prompt_label,
    )

    spec = fm_adjudicator_spec.model_copy(
        update={
            "prompt_text": prompt_text,
            "prompt_location": None,
            "depends_on": [hypothesis_agent_key, evidence_agent_key],
            "metadata": {
                **fm_adjudicator_spec.metadata,
                "hypothesis_agent_key": hypothesis_agent_key,
                "evidence_agent_key": evidence_agent_key,
            },
        }
    )
    return FMAdjudicatorAgent(spec, langfuse_client)


fm_adjudicator_agent = get_fm_adjudicator_agent()
