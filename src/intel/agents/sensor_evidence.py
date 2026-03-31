"""Sensor evidence agent definitions for HEX failure mode investigations."""

from __future__ import annotations

import json

from typing import Any

from pydantic import BaseModel, Field

from langfuse import Langfuse

from intel.agents.base.data_models import AgentSpec, AgentState, LLMInput
from intel.agents.base.intel_agent import IntelAgent
from intel.agents.tools.sensor_query_tool import register_sensor_query_tools
from intel.agents.tools.sensor_query_tool.playbooks import get_playbook
from intel.agents.tools.sensor_query_tool.prompts import load_prompt_with_fallback
from intel.agents.tools.sensor_query_tool.query_tool import query_sensor_context
from intel.agents.tools.sensor_query_tool.schemas import (
    MAX_SENSORS_PER_QUERY,
    EvidenceSupportLevel,
    SensorEvidenceResult,
)
from intel.utils.agents.helpers import get_langfuse_client


class SensorEvidenceAgentResult(SensorEvidenceResult):
    """Pydantic response model returned by `SensorEvidenceAgent`.

    This schema is intentionally explicit to make integration with downstream
    adjudication reliable and easy to validate in graph pipelines.
    """


def _coerce_payload_dict(payload: Any) -> dict[str, Any]:
    """Coerce arbitrary payload into a dictionary when possible."""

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


def _extract_failure_mode_from_payload(payload: Any) -> str | None:
    """Extract failure mode name from diverse upstream payload shapes."""

    if isinstance(payload, BaseModel):
        if hasattr(payload, "model_dump"):
            payload = payload.model_dump()
        else:
            payload = payload.dict()

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return None

    if not isinstance(payload, dict):
        return None

    if "failure_mode" in payload and payload.get("failure_mode"):
        return str(payload["failure_mode"])

    nested = payload.get("response")
    if isinstance(nested, dict) and nested.get("failure_mode"):
        return str(nested["failure_mode"])

    return None


def _coerce_role_resolution_list(value: Any) -> list[dict[str, Any]]:
    """Coerce resolved role payload to a safe list of dictionaries."""

    if not isinstance(value, list):
        return []

    out: list[dict[str, Any]] = []
    for item in value:
        item_dict = _coerce_payload_dict(item)
        if not item_dict:
            continue
        role = str(item_dict.get("role", "")).strip()
        sensors_raw = item_dict.get("sensors", [])
        sensors = [str(sensor).strip() for sensor in sensors_raw if str(sensor).strip()] if isinstance(sensors_raw, list) else []
        if role:
            out.append({"role": role, "sensors": sensors})
    return out


def _derive_missing_roles(
    *,
    required_roles: list[str],
    resolved_roles: list[dict[str, Any]],
    explicit_missing_roles: list[str],
) -> list[str]:
    """Derive missing roles from required-vs-resolved with explicit override merge."""

    normalized_required = [str(role).strip() for role in required_roles if str(role).strip()]
    resolved_role_names = {
        str(item.get("role", "")).strip()
        for item in resolved_roles
        if str(item.get("role", "")).strip() and item.get("sensors")
    }
    derived_missing = [role for role in normalized_required if role not in resolved_role_names]

    merged: list[str] = []
    for role in [*explicit_missing_roles, *derived_missing]:
        if role and role not in merged:
            merged.append(role)
    return merged


def _build_evidence_summary(payload: dict[str, Any]) -> str:
    """Build deterministic evidence summary that includes found/missing signals.

    The summary is intentionally explicit so downstream agents can reason even
    when support is inconclusive.
    """

    initial_fm = payload.get("initial_failure_mode") or "N/A"
    support_level = str(payload.get("support_level") or EvidenceSupportLevel.INCONCLUSIVE.value)
    resolved_roles = _coerce_role_resolution_list(payload.get("resolved_roles", []))
    missing_roles = payload.get("missing_roles", [])
    missing_roles = [str(role).strip() for role in missing_roles if str(role).strip()] if isinstance(missing_roles, list) else []
    query_results = payload.get("query_results", [])
    query_results = [str(item).strip() for item in query_results if str(item).strip()] if isinstance(query_results, list) else []

    resolved_lines: list[str] = []
    for item in resolved_roles:
        role = item.get("role", "")
        sensors = item.get("sensors", [])
        if sensors:
            resolved_lines.append(f"{role}: {', '.join(sensors)}")

    if resolved_lines:
        resolved_text = "Resolved sensors by role: " + "; ".join(resolved_lines) + "."
    else:
        resolved_text = "No required role was resolved to an exact sensor."

    if missing_roles:
        missing_text = "Attempted but unresolved roles (no exact sensor resolved): " + ", ".join(missing_roles) + "."
    else:
        missing_text = "No unresolved required roles."

    if query_results:
        query_text = "Retrieved sensor observations: " + " ".join(query_results)
    else:
        query_text = "No retrieved query observations were produced."

    conclusion_map = {
        EvidenceSupportLevel.SUPPORTS.value: "Current evidence supports the initial hypothesis.",
        EvidenceSupportLevel.REFUTES.value: "Current evidence refutes the initial hypothesis.",
        EvidenceSupportLevel.UNSUPPORTED_PLAYBOOK.value: "The initial hypothesis is outside the v1 playbook scope.",
        EvidenceSupportLevel.INCONCLUSIVE.value: "Current evidence is inconclusive for confirming the hypothesis.",
    }
    conclusion_text = conclusion_map.get(
        support_level,
        "Current evidence is inconclusive for confirming the hypothesis.",
    )

    return (
        f"Hypothesis: {initial_fm}. "
        f"{resolved_text} "
        f"{missing_text} "
        f"{query_text} "
        f"{conclusion_text}"
    ).strip()


def _chunked(values: list[str], size: int) -> list[list[str]]:
    """Split a list into fixed-size chunks preserving order."""

    if size <= 0:
        return [values]
    return [values[i : i + size] for i in range(0, len(values), size)]


def _collect_resolved_sensors(resolved_roles: list[dict[str, Any]]) -> list[str]:
    """Collect unique resolved sensors from role-resolution payload."""

    sensors: list[str] = []
    for item in resolved_roles:
        item_sensors = item.get("sensors", [])
        if not isinstance(item_sensors, list):
            continue
        for sensor in item_sensors:
            sensor_str = str(sensor).strip()
            if sensor_str and sensor_str not in sensors:
                sensors.append(sensor_str)
    return sensors


def _build_query_lines_from_tool_response(query_payload: dict[str, Any]) -> list[str]:
    """Convert query tool metrics into concise evidence lines."""

    lines: list[str] = []
    signals = query_payload.get("signals", [])
    if isinstance(signals, list):
        for signal in signals:
            if not isinstance(signal, dict):
                continue
            signal_name = str(signal.get("signal", "")).strip()
            if not signal_name:
                continue

            trend = str(signal.get("trend_direction", "flat")).lower()
            if trend == "up":
                trend_text = "increased"
            elif trend == "down":
                trend_text = "decreased"
            else:
                trend_text = "remained near baseline"

            delta_pct = signal.get("delta_pct")
            event_median = signal.get("event_median")
            baseline_median = signal.get("baseline_median")

            if delta_pct is not None and event_median is not None and baseline_median is not None:
                lines.append(
                    f"{signal_name} {trend_text} {float(delta_pct):.2f}% event median {event_median} vs baseline {baseline_median}"
                )
            elif delta_pct is not None:
                lines.append(f"{signal_name} {trend_text} {float(delta_pct):.2f}% versus baseline")
            else:
                lines.append(f"{signal_name} {trend_text} versus baseline")

    if not lines:
        conclusion = str(query_payload.get("conclusion", "")).strip()
        if conclusion:
            lines.append(conclusion)

    return lines


def _populate_query_results_from_resolved_sensors(data: dict[str, Any]) -> None:
    """Populate missing query_results using deterministic tool fallback.

    When the LLM returns no `query_results` but resolved sensors are available,
    this function calls `query_sensor_context` directly (in batches) so sensor
    behavior is still summarized for downstream adjudication.
    """

    query_results = data.get("query_results", [])
    if isinstance(query_results, list) and len(query_results) > 0:
        return

    resolved_roles = _coerce_role_resolution_list(data.get("resolved_roles", []))
    resolved_sensors = _collect_resolved_sensors(resolved_roles)
    if not resolved_sensors:
        return

    combined_results: list[str] = []
    combined_warnings: list[str] = []

    for batch in _chunked(resolved_sensors, MAX_SENSORS_PER_QUERY):
        try:
            query_payload = query_sensor_context(sensors=batch)
            if isinstance(query_payload, dict):
                combined_results.extend(_build_query_lines_from_tool_response(query_payload))

                tool_warnings = query_payload.get("warnings", [])
                if isinstance(tool_warnings, list):
                    for warning in tool_warnings:
                        warning_str = str(warning).strip()
                        if warning_str:
                            combined_warnings.append(warning_str)
        except Exception as exc:
            combined_warnings.append(f"Automatic query fallback failed for sensors {batch}: {exc}")

    if combined_results:
        deduped: list[str] = []
        for line in combined_results:
            if line not in deduped:
                deduped.append(line)
        data["query_results"] = deduped

    if combined_warnings:
        warnings = data.get("warnings", [])
        if not isinstance(warnings, list):
            warnings = []
        for warning in combined_warnings:
            prefixed = f"query_fallback: {warning}"
            if prefixed not in warnings:
                warnings.append(prefixed)
        data["warnings"] = warnings


def _enforce_sensor_evidence_payload(payload: Any) -> dict[str, Any]:
    """Normalize and enforce robust SensorEvidence payload defaults.

    Ensures:
    - `query_results` is always a list of strings.
    - `warnings` is always a list of strings.
    - `missing_roles` is auto-derived from required-vs-resolved roles.
    - `evidence_summary` is always populated.
    - Missing-role scenarios include an explicit summary of resolved/missing info.
    """

    data = _coerce_payload_dict(payload)
    if not data:
        fallback = build_inconclusive_evidence_result(
            initial_failure_mode=None,
            warning="Evidence payload was empty after model response normalization.",
        )
        return fallback.model_dump()

    if not isinstance(data.get("query_results"), list):
        data["query_results"] = []
    else:
        normalized_query_results = [
            str(item).strip() for item in data["query_results"] if str(item).strip()
        ]
        deduped_query_results: list[str] = []
        for line in normalized_query_results:
            if line not in deduped_query_results:
                deduped_query_results.append(line)
        data["query_results"] = deduped_query_results

    if not isinstance(data.get("warnings"), list):
        data["warnings"] = []
    else:
        data["warnings"] = [str(item).strip() for item in data["warnings"] if str(item).strip()]

    resolved_roles = _coerce_role_resolution_list(data.get("resolved_roles", []))
    data["resolved_roles"] = resolved_roles

    required_roles = data.get("required_roles", [])
    if not isinstance(required_roles, list):
        required_roles = []
    required_roles = [str(role).strip() for role in required_roles if str(role).strip()]
    data["required_roles"] = required_roles

    explicit_missing_roles = data.get("missing_roles", [])
    if not isinstance(explicit_missing_roles, list):
        explicit_missing_roles = []
    explicit_missing_roles = [str(role).strip() for role in explicit_missing_roles if str(role).strip()]
    data["missing_roles"] = _derive_missing_roles(
        required_roles=required_roles,
        resolved_roles=resolved_roles,
        explicit_missing_roles=explicit_missing_roles,
    )

    _populate_query_results_from_resolved_sensors(data)

    summary = str(data.get("evidence_summary") or "").strip()
    support_level = str(data.get("support_level") or EvidenceSupportLevel.INCONCLUSIVE.value)
    has_missing_roles = len(data["missing_roles"]) > 0

    must_rebuild_summary = (not summary) or has_missing_roles or support_level == EvidenceSupportLevel.INCONCLUSIVE.value
    if must_rebuild_summary:
        data["evidence_summary"] = _build_evidence_summary(data)
    else:
        data["evidence_summary"] = summary

    try:
        validated = SensorEvidenceAgentResult.model_validate(data)
        return validated.model_dump()
    except Exception:
        fallback = build_inconclusive_evidence_result(
            initial_failure_mode=str(data.get("initial_failure_mode") or "") or None,
            warning="Evidence payload validation failed; generated safe inconclusive response.",
        )
        return fallback.model_dump()


def build_inconclusive_evidence_result(
    *,
    initial_failure_mode: str | None,
    warning: str,
) -> SensorEvidenceAgentResult:
    """Create a defensive INCONCLUSIVE evidence payload.

    Args:
        initial_failure_mode: Hypothesis label, when available.
        warning: Human-readable warning explaining why evidence is inconclusive.

    Returns:
        Structured `SensorEvidenceAgentResult` with conservative defaults.
    """

    return SensorEvidenceAgentResult(
        initial_failure_mode=initial_failure_mode,
        support_level=EvidenceSupportLevel.INCONCLUSIVE,
        required_roles=[],
        resolved_roles=[],
        missing_roles=[],
        catalog_candidates=[],
        query_results=[],
        evidence_summary="Evidence could not be assembled reliably from upstream state.",
        warnings=[warning],
    )


class SensorEvidenceAgent(IntelAgent):
    """Agent that turns failure-mode hypotheses into structured sensor evidence.

    The agent uses playbook roles plus two LLM tools (`search_sensor_catalog`
    and `query_sensor_context`) to request supporting sensor data.
    """

    def __init__(self, agent_spec: AgentSpec, langfuse_client: Langfuse | None):
        super().__init__(agent_spec, langfuse_client)

    def _normalize_response_content(self, response_content: Any) -> Any:
        """Normalize LLM output and enforce robust evidence summary behavior.

        Args:
            response_content: Raw LLM response payload.

        Returns:
            A validated `SensorEvidenceAgentResult` dictionary that always
            includes a useful evidence summary and consistent list fields.
        """

        normalized = super()._normalize_response_content(response_content)
        return _enforce_sensor_evidence_payload(normalized)

    def build_input(self, state: AgentState) -> LLMInput:
        """Build evidence-request prompt from graph state and playbooks.

        Args:
            state: Current graph state including hypothesis agent output.

        Returns:
            LLMInput with context needed to run evidence collection logic.
        """

        hypothesis_key = self.spec.metadata.get("hypothesis_agent_key", "fmea_agent")
        hypothesis_payload = state.agent_results.get(hypothesis_key)
        failure_mode = _extract_failure_mode_from_payload(hypothesis_payload)
        playbook = get_playbook(failure_mode)

        anomaly_text = ""
        if getattr(state.analysis_context, "model_results", None):
            model_results = state.analysis_context.model_results
            if model_results and getattr(model_results[0], "model_explanation", None):
                anomaly_text = model_results[0].model_explanation.explanation or ""

        if playbook is None:
            content_text = f"""
EVIDENCE REQUEST:
Initial failure mode: {failure_mode or "N/A"}
This failure mode is not covered by v1 playbooks.

Anomaly description:
{anomaly_text}

Return support_level='unsupported_playbook' with a concise explanation.
"""
        else:
            roles = "\n".join(f"- {role}" for role in playbook.required_roles)
            content_text = f"""
EVIDENCE REQUEST:
Initial failure mode: {failure_mode}
Evidence goal: {playbook.evidence_goal}

Required roles:
{roles}

Anomaly description:
{anomaly_text}

Behavior focus (evidence handoff only):
- Use tool `search_sensor_catalog` to find candidate exact sensors for each role.
- Use tool `query_sensor_context` to retrieve supporting signal behavior.
- Even if some required roles are missing, still query and summarize behavior
  for all resolved sensors.
- Summarize clearly what sensor information was retrieved.
- Summarize clearly what was attempted but not found/resolved.
- Do not produce final investigation adjudication; provide evidence only for the next agent.
- If any required role cannot be satisfied, return support_level='inconclusive'
  and include missing_roles clearly.
"""

        return LLMInput(
            human_input=content_text.strip(),
            system_prompt_input={
                "hypothesis_agent_key": hypothesis_key,
            },
        )


SENSOR_EVIDENCE_AGENT_NAME = "sensor_evidence_agent"


sensor_evidence_spec = AgentSpec(
    agent_name=SENSOR_EVIDENCE_AGENT_NAME,
    agent_description="Collects supporting sensor evidence for a candidate failure mode.",
    prompt_text="",
    tools=["search_sensor_catalog", "query_sensor_context"],
    depends_on=["fmea_agent"],
    output_format=SensorEvidenceAgentResult,
    model_name="gpt-4.1-mini",
    metadata={"hypothesis_agent_key": "fmea_agent"},
)


def get_sensor_evidence_agent(
    *,
    hypothesis_agent_key: str = "fmea_agent",
    langfuse_prompt_path: str = "sensor_evidence",
    langfuse_prompt_label: str = "production",
) -> SensorEvidenceAgent:
    """Factory that creates a configured `SensorEvidenceAgent`.

    Args:
        hypothesis_agent_key: Key in `AgentState.agent_results` that stores
            initial failure-mode hypothesis output.
        langfuse_prompt_path: Langfuse prompt path to load when available.
        langfuse_prompt_label: Langfuse prompt label to load.

    Returns:
        Configured `SensorEvidenceAgent` instance with tools registered.
    """

    register_sensor_query_tools()
    langfuse_client = get_langfuse_client()
    prompt_text = load_prompt_with_fallback(
        prompt_name="sensor_evidence",
        langfuse_client=langfuse_client,
        langfuse_path=langfuse_prompt_path,
        langfuse_label=langfuse_prompt_label,
    )

    spec = sensor_evidence_spec.model_copy(
        update={
            "prompt_text": prompt_text,
            "prompt_location": None,
            "metadata": {
                **sensor_evidence_spec.metadata,
                "hypothesis_agent_key": hypothesis_agent_key,
            },
            "depends_on": [hypothesis_agent_key],
        }
    )
    return SensorEvidenceAgent(spec, langfuse_client)


sensor_evidence_agent = get_sensor_evidence_agent()
