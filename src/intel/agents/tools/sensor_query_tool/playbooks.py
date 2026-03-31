"""Failure-mode supporting-sensor playbooks used by evidence workflows."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FailureModePlaybook(BaseModel):
    """Supporting-sensor playbook definition for one failure mode."""

    failure_mode: str
    required_roles: list[str] = Field(default_factory=list)
    evidence_goal: str


V1_PLAYBOOKS: dict[str, FailureModePlaybook] = {
    "Abnormal Instrument Reading": FailureModePlaybook(
        failure_mode="Abnormal Instrument Reading",
        required_roles=[
            "anomalous sensor signal",
            "correlated upstream process variable",
            "correlated downstream process variable",
            "related flow or pressure reference",
        ],
        evidence_goal=(
            "Confirm whether the anomalous signal is non-physical, flat-lined, stuck, or erratic, "
            "and separate instrumentation fault from real process behavior using correlated process variables."
        ),
    ),
    "Flow Restriction - High Pressure Drop Deviation": FailureModePlaybook(
        failure_mode="Flow Restriction - High Pressure Drop Deviation",
        required_roles=[
            "cold side delta pressure",
            "hot side delta pressure",
            "flow rate",
        ],
        evidence_goal=(
            "Confirm pressure-drop increase is disproportionate to flow variation, indicating hydraulic restriction "
            "rather than normal throughput change."
        ),
    ),
    "Strainer Blocked - High Pressure Drop": FailureModePlaybook(
        failure_mode="Strainer Blocked - High Pressure Drop",
        required_roles=[
            "cold side inlet filter delta pressure",
            "hot side inlet filter delta pressure",
            "cold side inlet pressure",
            "hot side inlet pressure",
            "flow rate",
        ],
        evidence_goal=(
            "Confirm sustained rise in inlet strainer delta pressure with supporting inlet-pressure behavior on both sides, "
            "and verify the rise is not explained by flow increase alone."
        ),
    ),
    "Strainer Failure - Low Pressure Drop": FailureModePlaybook(
        failure_mode="Strainer Failure - Low Pressure Drop",
        required_roles=[
            "cold side inlet filter delta pressure",
            "hot side inlet filter delta pressure",
            "cold side inlet pressure",
            "hot side inlet pressure",
            "flow rate",
        ],
        evidence_goal=(
            "Confirm abnormal reduction in inlet strainer delta pressure suggesting bypass or rupture, "
            "supported by inlet-pressure behavior on both sides and cross-checked against flow."
        ),
    ),
    "Performance Loss - Downstream Temperature": FailureModePlaybook(
        failure_mode="Performance Loss - Downstream Temperature",
        required_roles=[
            "hot side inlet temperature",
            "hot side outlet temperature",
            "cold side inlet temperature",
            "cold side outlet temperature",
            "hot side delta temperature",
            "cold side delta temperature",
            "flow rate",
        ],
        evidence_goal=(
            "Confirm thermal-duty degradation by verifying outlet-temperature deterioration against inlet conditions, "
            "including delta-temperature degradation under comparable flow context."
        ),
    ),
    "Performance Loss - HEx High Pressure Drop": FailureModePlaybook(
        failure_mode="Performance Loss - HEx High Pressure Drop",
        required_roles=[
            "hot side delta pressure",
            "cold side delta pressure",
            "hot side outlet pressure",
            "cold side outlet pressure",
            "flow rate",
        ],
        evidence_goal=(
            "Confirm exchanger hydraulic degradation with sustained high side delta pressure, reinforced by outlet-pressure "
            "behavior on both sides, and normalized against flow."
        ),
    ),
    "Performance Loss - Ineffective Temperature Control": FailureModePlaybook(
        failure_mode="Performance Loss - Ineffective Temperature Control",
        required_roles=[
            "temperature control valve opening command",
            "temperature setpoint",
            "temperature present value",
            "hot side delta temperature",
            "cold side delta temperature",
        ],
        evidence_goal=(
            "Confirm control saturation by showing valve command at or near maximum while process temperature fails "
            "to track setpoint, including poor delta-temperature response during the same window."
        ),
    ),
}


def get_playbook(failure_mode: str | None) -> FailureModePlaybook | None:
    """Get the v1 playbook for a failure mode name.

    Args:
        failure_mode: Initial hypothesis label from an upstream classifier.

    Returns:
        Playbook definition if supported in v1, otherwise `None`.
    """

    if not failure_mode:
        return None
    return V1_PLAYBOOKS.get(failure_mode)


def list_supported_failure_modes() -> list[str]:
    """Return failure-mode names supported by v1 playbooks."""

    return list(V1_PLAYBOOKS.keys())
