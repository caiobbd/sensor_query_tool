"""
Runtime registry for sensor query contexts.

This module keeps a process-local in-memory registry keyed by context_id.
Each context stores normalized copies of sensor_data and sensor_table so that
LLM tools can query the data later without rebuilding IntelInputData.
"""

from __future__ import annotations

import uuid

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from lighthouse_ml.master.config.default import default_timezone


_CONTEXT_REGISTRY: dict[str, dict[str, Any]] = {}
_ACTIVE_CONTEXT_ID: str | None = None


def _to_default_timezone(values: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """
    Coerces datetimes to default_timezone while preserving absolute time.
    """

    dt = pd.to_datetime(values, errors="coerce")
    if isinstance(dt, pd.DatetimeIndex):
        if dt.tz is None:
            dt = dt.tz_localize(default_timezone)
        else:
            dt = dt.tz_convert(default_timezone)
        return pd.Series(dt)

    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(default_timezone)
    else:
        dt = dt.dt.tz_convert(default_timezone)
    return dt


def _normalize_sensor_data(sensor_data_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes sensor_data to always include a 'datetime' column.
    """

    if sensor_data_df is None or sensor_data_df.empty:
        raise ValueError("sensor_data is empty.")

    normalized = sensor_data_df.copy()

    if "datetime" in normalized.columns:
        normalized["datetime"] = _to_default_timezone(normalized["datetime"])
    else:
        # Do not use .values here: it may strip timezone information.
        dt_series = _to_default_timezone(pd.Series(normalized.index)).reset_index(drop=True)
        normalized = normalized.reset_index(drop=True)
        normalized.insert(0, "datetime", dt_series)

    # Enforce timezone-aware datetimes with the project default timezone.
    normalized["datetime"] = _to_default_timezone(normalized["datetime"])

    # Reset index before sorting to avoid ambiguity when "datetime" exists both
    # as an index level name and a column label.
    normalized = normalized.dropna(subset=["datetime"]).reset_index(drop=True)
    normalized = normalized.sort_values("datetime").reset_index(drop=True)

    if normalized.empty:
        raise ValueError("sensor_data has no valid datetime rows after normalization.")

    return normalized


def _normalize_sensor_table(sensor_table_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes sensor_table and removes CSV-export helper columns.
    """

    if sensor_table_df is None or sensor_table_df.empty:
        raise ValueError("sensor_table is empty.")

    normalized = sensor_table_df.copy()
    unnamed = [c for c in normalized.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        normalized = normalized.drop(columns=unnamed)

    if "context_name" not in normalized.columns:
        if {"name", "tag"}.issubset(normalized.columns):
            normalized["context_name"] = (
                normalized["name"].astype(str) + " [" + normalized["tag"].astype(str) + "]"
            )
        else:
            raise ValueError("sensor_table missing required 'context_name' or ('name', 'tag').")

    return normalized.reset_index(drop=True)


def register_intel_input_data_context(
    intel_input_data: Any,
    *,
    asset_name: str | None = None,
) -> str:
    """
    Registers a query context from an IntelInputData object and returns context_id.
    """

    sensor_data_df = _normalize_sensor_data(intel_input_data.sensor_data)
    sensor_table_df = _normalize_sensor_table(intel_input_data.sensor_table)

    if asset_name and "asset_name" in sensor_table_df.columns:
        filtered = sensor_table_df[sensor_table_df["asset_name"] == asset_name].copy()
        if not filtered.empty:
            sensor_table_df = filtered

    if asset_name is None and "asset_name" in sensor_table_df.columns:
        unique_assets = sensor_table_df["asset_name"].dropna().unique().tolist()
        if len(unique_assets) == 1:
            asset_name = unique_assets[0]

    analysis_start = sensor_data_df["datetime"].min()
    analysis_end = sensor_data_df["datetime"].max()

    context_id = uuid.uuid4().hex
    _CONTEXT_REGISTRY[context_id] = {
        "sensor_data_df": sensor_data_df,
        "sensor_table_df": sensor_table_df,
        "metadata": {
            "asset_name": asset_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "analysis_start": analysis_start.isoformat() if pd.notna(analysis_start) else None,
            "analysis_end": analysis_end.isoformat() if pd.notna(analysis_end) else None,
        },
    }

    return context_id


def get_sensor_query_context(context_id: str) -> dict[str, Any]:
    """
    Retrieves a previously registered context.
    """

    context = _CONTEXT_REGISTRY.get(context_id)
    if context is None:
        raise KeyError(f"Sensor query context '{context_id}' not found.")

    return context


def set_active_sensor_query_context(context_id: str) -> None:
    """
    Sets the active context id used by tool calls that omit context_id.
    """

    global _ACTIVE_CONTEXT_ID

    if context_id not in _CONTEXT_REGISTRY:
        raise KeyError(f"Cannot set active context. '{context_id}' not found.")
    _ACTIVE_CONTEXT_ID = context_id


def get_active_sensor_query_context_id() -> str | None:
    """
    Returns the active context id, if any.
    """

    return _ACTIVE_CONTEXT_ID


def list_sensor_query_context_ids() -> list[str]:
    """
    Returns all currently registered context ids.
    """

    return list(_CONTEXT_REGISTRY.keys())


def debug_sensor_query_runtime_state() -> dict[str, Any]:
    """
    Returns a compact snapshot of runtime registry state for debugging.
    """

    return {
        "module_file": __file__,
        "active_context_id": _ACTIVE_CONTEXT_ID,
        "registered_context_ids": list_sensor_query_context_ids(),
        "registered_count": len(_CONTEXT_REGISTRY),
    }


def clear_active_sensor_query_context() -> None:
    """
    Clears the active context pointer.
    """

    global _ACTIVE_CONTEXT_ID
    _ACTIVE_CONTEXT_ID = None


def release_sensor_query_context(context_id: str) -> None:
    """
    Releases a context from the local registry.
    """

    global _ACTIVE_CONTEXT_ID

    _CONTEXT_REGISTRY.pop(context_id, None)
    if _ACTIVE_CONTEXT_ID == context_id:
        _ACTIVE_CONTEXT_ID = None
