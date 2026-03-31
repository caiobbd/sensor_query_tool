"""Shared pytest fixtures for sensor query tool tests."""

from __future__ import annotations

import sys

from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intel.data.features import FeatureMeta


class DummyIntelInputData:
    """Simple stand-in for IntelInputData used in local tests."""

    def __init__(
        self,
        sensor_data: pd.DataFrame,
        sensor_table: pd.DataFrame,
        feature_registry: dict[str, FeatureMeta],
    ):
        self.sensor_data = sensor_data
        self.sensor_table = sensor_table
        self.feature_registry = feature_registry


def _parse_categories(raw: object) -> frozenset[str]:
    """Parse serialized category text from fixture csv into a category set."""

    text = str(raw or "")
    tokens = [item.strip() for item in text.replace("frozenset", "").replace("{", "").replace("}", "").replace("(", "").replace(")", "").replace("'", "").split(",")]
    cleaned = [token for token in tokens if token]
    return frozenset(cleaned)


@pytest.fixture
def intel_input_data() -> DummyIntelInputData:
    """Load bundled CSV fixtures as a dummy IntelInputData object."""

    sensor_data = pd.read_csv(ROOT / "sensor_data_example.csv")
    sensor_table = pd.read_csv(ROOT / "sensor_table_example.csv")

    # Add one derived feature not present in sensor_table to validate registry-first catalog.
    derived_context_name = "Total Gross Outlet Flow [DERIVED_TOTAL_GROSS]"
    sensor_data[derived_context_name] = (
        sensor_data["Flow - Oil Outlet (A) - Gross [MV31_FI1043-61A.PV]"]
        + sensor_data["Flow - Oil Outlet (B) - Gross [MV31_FI1043-61B.PV]"]
        + sensor_data["Flow - Oil Outlet (C) - Gross [MV31_FI1043-61C.PV]"]
    )

    feature_registry: dict[str, FeatureMeta] = {}
    sensor_columns = {str(col).strip() for col in sensor_data.columns if str(col).strip()}
    for _, row in sensor_table.iterrows():
        context_name = str(row.get("context_name", "")).strip()
        if not context_name:
            continue
        if context_name not in sensor_columns:
            continue
        feature_registry[context_name] = FeatureMeta(
            context_name=context_name,
            categories=_parse_categories(row.get("category_names")),
            parents=[],
            tag=str(row.get("tag", "")).strip() or None,
            units=str(row.get("default_units_name", "")).strip() or None,
            description=str(row.get("description", "")).strip() or None,
        )

    feature_registry[derived_context_name] = FeatureMeta(
        context_name=derived_context_name,
        categories=frozenset({"Sensors - All", "Derived"}),
        parents=[
            "Flow - Oil Outlet (A) - Gross [MV31_FI1043-61A.PV]",
            "Flow - Oil Outlet (B) - Gross [MV31_FI1043-61B.PV]",
            "Flow - Oil Outlet (C) - Gross [MV31_FI1043-61C.PV]",
        ],
        tag=None,
        units="m3/h",
        description="Calculated sum of gross outlet flow meters.",
    )

    return DummyIntelInputData(
        sensor_data=sensor_data,
        sensor_table=sensor_table,
        feature_registry=feature_registry,
    )


@pytest.fixture
def active_context_id(intel_input_data: DummyIntelInputData) -> str:
    """Create and clean active context for tool tests."""

    from intel.agents.tools.sensor_query_tool import (
        activate_sensor_query_context,
        clear_active_sensor_query_context,
        release_sensor_query_context,
    )

    context_id = activate_sensor_query_context(
        intel_input_data=intel_input_data,
        asset_name="MV31-HBG-1120B (CRUDE HEATER)",
        anomaly_start="2026-03-14 18:00:00",
    )
    yield context_id
    clear_active_sensor_query_context()
    release_sensor_query_context(context_id)
