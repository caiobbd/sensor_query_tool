"""Tests for sensor query runtime context registration and lifecycle."""

from __future__ import annotations

import pytest

from intel.data.features import FeatureMeta

from intel.agents.tools.sensor_query_tool import (
    activate_sensor_query_context,
    clear_active_sensor_query_context,
    get_active_sensor_catalog_context_names,
    get_sensor_query_artifact,
    release_sensor_query_context,
)
from intel.agents.tools.sensor_query_tool.runtime import (
    get_active_sensor_query_context,
    store_sensor_query_artifact,
)


def test_activate_context_stores_full_period(intel_input_data) -> None:
    """Activation should keep full analysis period and anomaly anchor metadata."""

    context_id = activate_sensor_query_context(
        intel_input_data=intel_input_data,
        asset_name="MV31-HBG-1120B (CRUDE HEATER)",
        anomaly_start="2026-03-14 18:00:00",
    )
    try:
        context = get_active_sensor_query_context()
        metadata = context["metadata"]
        assert metadata["analysis_start"] < metadata["analysis_end"]
        assert metadata["anomaly_start"].startswith("2026-03-14T18:00:00")
        assert metadata["catalog_source"] == "feature_registry"
        assert metadata["catalog_size"] == len(intel_input_data.feature_registry)
        catalog_context_names = get_active_sensor_catalog_context_names()
        assert "Total Gross Outlet Flow [DERIVED_TOTAL_GROSS]" in catalog_context_names
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_activate_context_rejects_unknown_asset(intel_input_data) -> None:
    """Activation should fail closed when asset is not found in sensor table."""

    with pytest.raises(ValueError, match="was not found in sensor_table"):
        activate_sensor_query_context(
            intel_input_data=intel_input_data,
            asset_name="UNKNOWN_ASSET",
            anomaly_start="2026-03-14 18:00:00",
        )


def test_activate_context_does_not_accept_analysis_end(intel_input_data) -> None:
    """API must not accept deprecated `analysis_end` argument in v1."""

    with pytest.raises(TypeError):
        activate_sensor_query_context(
            intel_input_data=intel_input_data,
            asset_name="MV31-HBG-1120B (CRUDE HEATER)",
            anomaly_start="2026-03-14 18:00:00",
            analysis_end="2026-03-20 00:00:00",  # type: ignore[arg-type]
        )


def test_activate_context_fails_when_feature_registry_missing(intel_input_data) -> None:
    """Activation should fail-fast when feature_registry has no entries."""

    intel_input_data.feature_registry = {}
    with pytest.raises(ValueError, match="feature_registry is empty"):
        activate_sensor_query_context(
            intel_input_data=intel_input_data,
            asset_name="MV31-HBG-1120B (CRUDE HEATER)",
            anomaly_start="2026-03-14 18:00:00",
        )


def test_activate_context_fails_when_registry_feature_missing_in_data(intel_input_data) -> None:
    """Activation should fail-fast when a derived registry feature is missing in data."""

    intel_input_data.feature_registry["Ghost Feature [MISSING.TAG]"] = FeatureMeta(
        context_name="Ghost Feature [MISSING.TAG]",
        categories=frozenset({"Sensors - All", "Derived"}),
        parents=["Flow - Oil Outlet (A) - Gross [MV31_FI1043-61A.PV]"],
        tag="MISSING.TAG",
        units="kPa",
        description="Invalid test feature not present in sensor_data.",
    )
    with pytest.raises(ValueError, match="derived feature_registry entries are missing"):
        activate_sensor_query_context(
            intel_input_data=intel_input_data,
            asset_name="MV31-HBG-1120B (CRUDE HEATER)",
            anomaly_start="2026-03-14 18:00:00",
        )


def test_activate_context_drops_missing_base_registry_features(intel_input_data) -> None:
    """Missing base/non-derived registry features should be dropped, not fatal."""

    ghost_name = "Ghost Base Signal [MISSING.BASE]"
    intel_input_data.feature_registry[ghost_name] = FeatureMeta(
        context_name=ghost_name,
        categories=frozenset({"Sensors - All"}),
        parents=[],
        tag="MISSING.BASE",
        units="kPa",
        description="Base signal absent from current window.",
    )
    context_id = activate_sensor_query_context(
        intel_input_data=intel_input_data,
        asset_name="MV31-HBG-1120B (CRUDE HEATER)",
        anomaly_start="2026-03-14 18:00:00",
    )
    try:
        context = get_active_sensor_query_context()
        metadata = context["metadata"]
        assert metadata["catalog_dropped_missing_in_data"] >= 1
        assert "Ghost Base Signal [MISSING.BASE]" not in get_active_sensor_catalog_context_names()
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_artifact_store_and_fetch_roundtrip() -> None:
    """Artifacts should be retrievable by id after storage."""

    artifact = store_sensor_query_artifact(
        kind="unit_test_plot",
        mime_type="image/png",
        payload="abc123",
        description="test artifact",
    )
    fetched = get_sensor_query_artifact(artifact["artifact_id"])
    assert fetched["artifact_id"] == artifact["artifact_id"]
    assert fetched["payload"] == "abc123"
