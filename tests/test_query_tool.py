"""Tests for strict sensor query tool behavior."""

from __future__ import annotations

from intel.agents.tools.sensor_query_tool import get_sensor_query_artifact, query_sensor_context


def test_query_sensor_context_accepts_exact_tag(active_context_id: str) -> None:
    """Exact tag should resolve and return analysis payload."""

    response = query_sensor_context(
        sensors=["MV31_TIC1103-17.PV", "MV31_TIC1103-17.SP"],
        lookback_days=30,
    )
    assert response["status"] in {"ok", "insufficient_data"}
    assert response["window"]["anomaly_start"].startswith("2026-03-14T18:00:00")

    if response["artifacts"]:
        artifact_id = response["artifacts"][0]["artifact_id"]
        artifact = get_sensor_query_artifact(artifact_id)
        assert artifact["mime_type"] == "image/png"
        assert isinstance(artifact["payload"], str)


def test_query_sensor_context_rejects_more_than_4_sensors(active_context_id: str) -> None:
    """Tool should reject oversized sensor lists with structured error."""

    response = query_sensor_context(
        sensors=[
            "MV31_TIC1103-17.PV",
            "MV31_TIC1103-17.SP",
            "MV31_PDI1103-14.PV",
            "MV31_PDI1103-15.PV",
            "MV31_PI1103-15A.PV",
        ],
        lookback_days=30,
    )
    assert response["status"] == "error"
    assert "maximum" in response["conclusion"].lower()


def test_query_sensor_context_does_not_use_fuzzy_matching(active_context_id: str) -> None:
    """Non-exact strings should not resolve in v1 strict mode."""

    response = query_sensor_context(
        sensors=["temperature control present value"],
        lookback_days=30,
    )
    assert response["status"] == "no_match"
    assert response["signals"] == []


def test_query_sensor_context_accepts_registry_only_derived_context_name(active_context_id: str) -> None:
    """Derived features from feature_registry should be queryable by context_name."""

    response = query_sensor_context(
        sensors=["Total Gross Outlet Flow [DERIVED_TOTAL_GROSS]"],
        lookback_days=30,
    )
    assert response["status"] in {"ok", "insufficient_data"}
    signal_names = [item.get("signal") for item in response.get("signals", [])]
    if signal_names:
        assert "Total Gross Outlet Flow [DERIVED_TOTAL_GROSS]" in signal_names
