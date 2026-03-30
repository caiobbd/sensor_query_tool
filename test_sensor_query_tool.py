from __future__ import annotations

import pandas as pd

from pathlib import Path
from lighthouse_ml.master.config.default import default_timezone

from sensor_query_runtime import (
    clear_active_sensor_query_context,
    get_sensor_query_context,
    register_intel_input_data_context,
    release_sensor_query_context,
    set_active_sensor_query_context,
)
from sensor_query_tool import query_sensor_context


BASE_DIR = Path(__file__).resolve().parent
SENSOR_DATA_PATH = BASE_DIR / "sensor_data_example.csv"
SENSOR_TABLE_PATH = BASE_DIR / "sensor_table_example.csv"


class DummyIntelInputData:
    def __init__(self, sensor_data: pd.DataFrame, sensor_table: pd.DataFrame):
        self.sensor_data = sensor_data
        self.sensor_table = sensor_table


def _load_examples() -> DummyIntelInputData:
    sensor_data = pd.read_csv(SENSOR_DATA_PATH)
    sensor_table = pd.read_csv(SENSOR_TABLE_PATH)
    return DummyIntelInputData(sensor_data=sensor_data, sensor_table=sensor_table)


def test_registry_lifecycle() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input, asset_name=None)
    try:
        context = get_sensor_query_context(context_id)
        assert "sensor_data_df" in context
        assert "sensor_table_df" in context
        assert "metadata" in context
    finally:
        release_sensor_query_context(context_id)


def test_registry_handles_datetime_index_and_column_ambiguity() -> None:
    sensor_data = pd.read_csv(SENSOR_DATA_PATH)
    sensor_table = pd.read_csv(SENSOR_TABLE_PATH)

    dt = pd.to_datetime(sensor_data["datetime"])
    sensor_data = sensor_data.set_index(dt)
    sensor_data.index.name = "datetime"

    intel_input = DummyIntelInputData(sensor_data=sensor_data, sensor_table=sensor_table)
    context_id = register_intel_input_data_context(intel_input)
    try:
        context = get_sensor_query_context(context_id)
        normalized = context["sensor_data_df"]
        assert "datetime" in normalized.columns
        assert normalized.index.name is None
        assert normalized["datetime"].notna().all()
    finally:
        release_sensor_query_context(context_id)


def test_registry_keeps_timezone_when_datetime_only_in_index() -> None:
    sensor_data = pd.read_csv(SENSOR_DATA_PATH)
    sensor_table = pd.read_csv(SENSOR_TABLE_PATH)

    dt_index = pd.to_datetime(sensor_data["datetime"], errors="coerce").dt.tz_localize(default_timezone)
    sensor_data = sensor_data.drop(columns=["datetime"]).copy()
    sensor_data.index = dt_index
    sensor_data.index.name = "timestamp"

    intel_input = DummyIntelInputData(sensor_data=sensor_data, sensor_table=sensor_table)
    context_id = register_intel_input_data_context(intel_input)
    try:
        context = get_sensor_query_context(context_id)
        normalized = context["sensor_data_df"]
        assert "datetime" in normalized.columns
        assert normalized.index.name is None
        assert normalized["datetime"].notna().all()
        assert getattr(normalized["datetime"].dt, "tz", None) is not None
    finally:
        release_sensor_query_context(context_id)


def test_query_requires_active_context() -> None:
    clear_active_sensor_query_context()
    response = query_sensor_context(
        sensors=["Temperature - Hot Side Outlet [MV31_TI1103-21.PV]"],
        anomaly_start="2026-03-14 18:00:00",
        lookback_days=30,
    )
    assert response["status"] == "error"
    assert "No active sensor query context" in response["conclusion"]


def test_query_falls_back_to_single_registered_context() -> None:
    clear_active_sensor_query_context()
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    try:
        response = query_sensor_context(
            sensors=["MV31_PDI1103-14.PV"],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] in {"ok", "insufficient_data"}
        assert "Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]" in response["signals"]
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_resolve_exact_context_name() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        response = query_sensor_context(
            sensors=["Temperature - Hot Side Outlet [MV31_TI1103-21.PV]"],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] in {"ok", "insufficient_data"}
        assert "Temperature - Hot Side Outlet [MV31_TI1103-21.PV]" in response["signals"]
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_resolve_exact_tag() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        response = query_sensor_context(
            sensors=["MV31_PDI1103-14.PV"],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] in {"ok", "insufficient_data"}
        assert "Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]" in response["signals"]
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_mixed_resolved_and_unresolved() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        response = query_sensor_context(
            sensors=[
                "Temperature - Cold Side Outlet [MV31_TI1103-16.PV]",
                "completely unknown signal token",
            ],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] in {"ok", "insufficient_data"}
        assert "Temperature - Cold Side Outlet [MV31_TI1103-16.PV]" in response["signals"]
        assert any("not resolved" in w.lower() for w in response["warnings"])
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_ambiguous_fallback_warning_no_guess() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        response = query_sensor_context(
            sensors=["cold side pressure"],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] in {"no_match", "insufficient_data", "ok"}
        if response["status"] == "no_match":
            assert response["signals"] == []
        assert any("ambiguous" in w.lower() or "not resolved" in w.lower() for w in response["warnings"])
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_no_resolved_sensors() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        response = query_sensor_context(
            sensors=["totally unrelated phrase"],
            anomaly_start="2026-03-14 18:00:00",
            lookback_days=30,
        )
        assert response["status"] == "no_match"
        assert response["signals"] == []
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)


def test_query_window_boundaries() -> None:
    intel_input = _load_examples()
    context_id = register_intel_input_data_context(intel_input)
    set_active_sensor_query_context(context_id)
    try:
        anomaly_start = "2026-03-14 18:00:00"
        response = query_sensor_context(
            sensors=["Temperature - Hot Side Outlet [MV31_TI1103-21.PV]"],
            anomaly_start=anomaly_start,
            lookback_days=30,
        )
        assert response["window"]["event_start"].startswith("2026-03-14T18:00:00")
        assert response["window"]["lookback_days"] == 30
        context = get_sensor_query_context(context_id)
        assert response["window"]["event_end"] == context["sensor_data_df"]["datetime"].max().isoformat()
    finally:
        clear_active_sensor_query_context()
        release_sensor_query_context(context_id)
