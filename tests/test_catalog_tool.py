"""Tests for catalog role-based sensor discovery tool."""

from __future__ import annotations

from intel.agents.tools.sensor_query_tool import search_sensor_catalog


def test_catalog_search_returns_setpoint_and_pv_candidates(active_context_id: str) -> None:
    """Role requests should return deterministic candidate lists."""

    response = search_sensor_catalog(
        requirements=["temperature setpoint", "temperature present value"],
        limit_per_requirement=3,
    )
    assert response["status"] in {"ok", "no_match"}
    assert len(response["matches_by_requirement"]) == 2

    first = response["matches_by_requirement"][0]
    second = response["matches_by_requirement"][1]
    assert first["requirement"] == "temperature setpoint"
    assert second["requirement"] == "temperature present value"


def test_catalog_search_rejects_invalid_inputs(active_context_id: str) -> None:
    """Invalid search payloads should return structured error response."""

    response = search_sensor_catalog(requirements=[], limit_per_requirement=3)
    assert response["status"] == "error"
    assert any("non-empty" in warning for warning in response["warnings"])


def test_catalog_search_includes_registry_only_derived_feature(active_context_id: str) -> None:
    """Catalog should include features sourced from feature_registry only."""

    response = search_sensor_catalog(
        requirements=["total gross outlet flow"],
        limit_per_requirement=5,
    )
    assert response["status"] in {"ok", "no_match"}
    matches = response["matches_by_requirement"][0]["candidates"]
    assert any(
        candidate["context_name"] == "Total Gross Outlet Flow [DERIVED_TOTAL_GROSS]"
        for candidate in matches
    )
