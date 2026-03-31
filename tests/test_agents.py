"""Tests for sensor evidence and adjudicator agent input building."""

from __future__ import annotations

from intel.agents.base.data_models import AgentState
from intel.agents.fm_adjudicator import get_fm_adjudicator_agent
from intel.agents.sensor_evidence import get_sensor_evidence_agent
from intel.models.analysis_context import AnalysisContext, ModelResult
from intel.models.explainer.base import ModelExplainerResults


def _build_analysis_context() -> AnalysisContext:
    """Create minimal analysis context fixture for agent tests."""

    return AnalysisContext(
        analysis_start="2026-03-01T00:00:00+00:00",
        analysis_end="2026-03-29T18:00:00+00:00",
        anomaly_start="2026-03-14T18:00:00+00:00",
        asset="MV31-HBG-1120B (CRUDE HEATER)",
        asset_id="asset-1",
        equipment_type="HEX",
        category_name="Sensors - All",
        sensor_metadata=[],
        features_metadata=[],
        model_results=[
            ModelResult(
                model_name="dtree",
                model_explanation=ModelExplainerResults(
                    explanation="Delta pressure rose while outlet temperature drifted.",
                    causal_analysis=["Filter resistance", "Control mismatch"],
                ),
                scores={"precision": 0.9},
            )
        ],
    )


def test_sensor_evidence_build_input_with_supported_playbook() -> None:
    """Evidence agent should include playbook roles when FM is supported."""

    agent = get_sensor_evidence_agent()
    state = AgentState(
        analysis_context=_build_analysis_context(),
        agent_results={"fmea_agent": {"response": {"failure_mode": "Performance Loss - Ineffective Temperature Control"}}},
    )

    llm_input = agent.build_input(state)
    assert "Required roles" in llm_input.human_input
    assert "temperature setpoint" in llm_input.human_input.lower()


def test_sensor_evidence_build_input_for_unsupported_playbook() -> None:
    """Evidence agent should explicitly signal unsupported playbook context."""

    agent = get_sensor_evidence_agent()
    state = AgentState(
        analysis_context=_build_analysis_context(),
        agent_results={"fmea_agent": {"response": {"failure_mode": "Unknown FM"}}},
    )
    llm_input = agent.build_input(state)
    assert "not covered by v1 playbooks" in llm_input.human_input


def test_fm_adjudicator_build_input_uses_both_upstream_payloads() -> None:
    """Adjudicator prompt should include hypothesis and evidence summaries."""

    agent = get_fm_adjudicator_agent()
    state = AgentState(
        analysis_context=_build_analysis_context(),
        agent_results={
            "fmea_agent": {"response": {"failure_mode": "Strainer Blocked - High Pressure Drop"}},
            "sensor_evidence_agent": {
                "support_level": "supports",
                "evidence_summary": "Filter delta pressure increased while flow stayed stable.",
                "warnings": [],
            },
        },
    )
    llm_input = agent.build_input(state)
    assert "Strainer Blocked - High Pressure Drop" in llm_input.human_input
    assert "supports" in llm_input.human_input


def test_fm_adjudicator_build_input_parses_nested_json_response_payloads() -> None:
    """Adjudicator should parse nested JSON-string `response` payloads."""

    agent = get_fm_adjudicator_agent()
    state = AgentState(
        analysis_context=_build_analysis_context(),
        agent_results={
            "fmea_agent": {
                "response": (
                    "{\"failure_mode\": \"Strainer Blocked - High Pressure Drop\"}"
                )
            },
            "sensor_evidence_agent": {
                "response": (
                    "{\"support_level\":\"supports\","
                    "\"resolved_roles\":[{\"role\":\"flow rate\",\"sensors\":[\"Total Crude Oil Flow Rate [Fiscal Metering]\"]}],"
                    "\"evidence_summary\":\"Evidence supports blockage hypothesis.\","
                    "\"warnings\":[]}"
                )
            },
        },
    )

    llm_input = agent.build_input(state)
    assert "Strainer Blocked - High Pressure Drop" in llm_input.human_input
    assert "supports" in llm_input.human_input
    assert "Evidence supports blockage hypothesis." in llm_input.human_input


def test_sensor_evidence_agent_normalizes_json_string_to_structured_payload() -> None:
    """Base agent response normalization should parse JSON strings for tool agents."""

    agent = get_sensor_evidence_agent()
    raw = (
        "{\"initial_failure_mode\":\"Flow Restriction - High Pressure Drop Deviation\","
        "\"support_level\":\"supports\","
        "\"required_roles\":[\"cold side delta pressure\",\"hot side delta pressure\",\"flow rate\"],"
        "\"resolved_roles\":[{\"role\":\"flow rate\",\"sensors\":[\"Total Crude Oil Flow Rate [Fiscal Metering]\"]}],"
        "\"missing_roles\":[],"
        "\"catalog_candidates\":[],"
        "\"query_results\":[\"Compared 3 resolved sensors\"],"
        "\"evidence_summary\":\"Evidence supports the hypothesis.\","
        "\"warnings\":[]}"
    )

    normalized = agent._normalize_response_content(raw)
    assert isinstance(normalized, dict)
    assert normalized["support_level"] == "supports"
    assert normalized["evidence_summary"] == "Evidence supports the hypothesis."
