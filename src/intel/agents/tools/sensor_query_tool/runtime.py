"""Runtime context and artifact registry for sensor query tools."""

from __future__ import annotations

import uuid

from datetime import datetime, timezone
from typing import Any

import pandas as pd


_CONTEXT_REGISTRY: dict[str, dict[str, Any]] = {}
_ACTIVE_CONTEXT_ID: str | None = None
_ARTIFACT_REGISTRY: dict[str, dict[str, Any]] = {}


def _get_default_timezone() -> Any:
    """Resolve the default timezone used for datetime normalization.

    Returns:
        Timezone object from `lighthouse_ml` when available. Falls back to UTC
        when the dependency is not installed in this standalone repository.
    """

    try:
        from lighthouse_ml.master.config.default import default_timezone  # type: ignore

        return default_timezone
    except Exception:
        return timezone.utc


def _to_default_timezone(values: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Convert datetimes to the default timezone while preserving absolute time."""

    default_timezone = _get_default_timezone()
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
    """Normalize sensor data and enforce timezone-aware datetime values.

    Args:
        sensor_data_df: Raw sensor dataframe from `intel_input_data.sensor_data`.

    Returns:
        Normalized dataframe with sorted `datetime` column.

    Raises:
        ValueError: If the input is empty or datetime values cannot be parsed.
    """

    if sensor_data_df is None or sensor_data_df.empty:
        raise ValueError("sensor_data is empty.")

    normalized = sensor_data_df.copy()

    if "datetime" in normalized.columns:
        normalized["datetime"] = _to_default_timezone(normalized["datetime"])
    else:
        dt_series = _to_default_timezone(pd.Series(normalized.index)).reset_index(drop=True)
        normalized = normalized.reset_index(drop=True)
        normalized.insert(0, "datetime", dt_series)

    normalized["datetime"] = _to_default_timezone(normalized["datetime"])
    normalized = normalized.dropna(subset=["datetime"]).reset_index(drop=True)
    normalized = normalized.sort_values("datetime").reset_index(drop=True)

    if normalized.empty:
        raise ValueError("sensor_data has no valid datetime rows after normalization.")

    return normalized


def _preview_items(values: list[str], limit: int = 8) -> str:
    """Return a compact preview string for readable validation errors."""

    if len(values) <= limit:
        return ", ".join(values)
    head = ", ".join(values[:limit])
    return f"{head} ... (+{len(values) - limit} more)"


def _normalize_sensor_table_for_asset_guard(sensor_table_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize sensor table used only for asset validation and metadata enrichment.

    Args:
        sensor_table_df: Raw sensor table from `intel_input_data.sensor_table`.

    Returns:
        Sanitized dataframe preserving asset metadata columns.

    Raises:
        ValueError: If the table is empty or lacks required asset information.
    """

    if sensor_table_df is None or sensor_table_df.empty:
        raise ValueError("sensor_table is empty.")

    normalized = sensor_table_df.copy()
    unnamed = [col for col in normalized.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        normalized = normalized.drop(columns=unnamed)

    if "asset_name" not in normalized.columns:
        raise ValueError(
            "sensor_table must include 'asset_name' for fail-closed asset filtering."
        )

    if "context_name" not in normalized.columns and {"name", "tag"}.issubset(normalized.columns):
        normalized["context_name"] = (
            normalized["name"].astype(str).str.strip()
            + " ["
            + normalized["tag"].astype(str).str.strip()
            + "]"
        )

    return normalized.reset_index(drop=True)


def _coerce_registry_dict(feature_registry: Any) -> dict[str, Any]:
    """Coerce feature registry payload to dictionary or raise a clear error."""

    if isinstance(feature_registry, dict):
        return feature_registry
    if feature_registry is None:
        raise ValueError(
            "intel_input_data.feature_registry is empty or missing. "
            "Build sensor_data with feature steps before activating context."
        )
    raise ValueError(
        "intel_input_data.feature_registry must be a dictionary keyed by context_name."
    )


def _derive_name_from_context(context_name: str, tag: str) -> str:
    """Derive a human-readable sensor name from context_name/tag values."""

    context = str(context_name).strip()
    tag_norm = str(tag).strip()
    if tag_norm and context.endswith(f"[{tag_norm}]"):
        return context[: -(len(tag_norm) + 2)].strip()
    if "[" in context and context.endswith("]"):
        return context.rsplit("[", 1)[0].strip()
    return context


def _normalize_categories(categories: Any) -> str:
    """Normalize feature categories into a single searchable string."""

    if categories is None:
        return ""
    if isinstance(categories, str):
        return categories
    if isinstance(categories, (set, frozenset, list, tuple)):
        cleaned = sorted(str(item).strip() for item in categories if str(item).strip())
        return ", ".join(cleaned)
    return str(categories)


def _feature_to_catalog_row(context_name: str, feature_meta: Any) -> dict[str, str]:
    """Convert one feature-registry entry into a catalog row."""

    if isinstance(feature_meta, dict):
        meta_context = feature_meta.get("context_name")
        meta_tag = feature_meta.get("tag")
        meta_units = feature_meta.get("units")
        meta_description = feature_meta.get("description")
        meta_categories = feature_meta.get("categories")
        meta_parents = feature_meta.get("parents", [])
    else:
        meta_context = getattr(feature_meta, "context_name", None)
        meta_tag = getattr(feature_meta, "tag", None)
        meta_units = getattr(feature_meta, "units", None)
        meta_description = getattr(feature_meta, "description", None)
        meta_categories = getattr(feature_meta, "categories", None)
        meta_parents = getattr(feature_meta, "parents", [])

    resolved_context_name = str(
        meta_context or context_name
    ).strip()
    if not resolved_context_name:
        raise ValueError("feature_registry contains an entry with empty context_name.")

    tag = str(meta_tag or "").strip()
    units = str(meta_units or "").strip()
    description = str(meta_description or "").strip()
    categories = _normalize_categories(meta_categories)
    name = _derive_name_from_context(resolved_context_name, tag)
    is_derived = bool(meta_parents)

    return {
        "context_name": resolved_context_name,
        "tag": tag,
        "name": name,
        "description": description,
        "default_units_name": units,
        "category_names": categories,
        "__is_derived": is_derived,
    }


def _build_catalog_from_feature_registry(
    *,
    sensor_data_df: pd.DataFrame,
    feature_registry: Any,
    asset_name: str,
    guard_table_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Build runtime catalog from feature_registry and validate data consistency.

    Args:
        sensor_data_df: Normalized sensor data including calculated feature columns.
        feature_registry: Registry payload from `intel_input_data.feature_registry`.
        asset_name: Target asset currently under analysis.
        guard_table_df: Asset-filtered sensor_table rows used for optional enrichment.

    Returns:
        Tuple of:
            - Catalog dataframe used by search/query tools.
            - Context names dropped because they were missing in sensor_data and
              classified as non-derived/base features.

    Raises:
        ValueError: If registry is empty/invalid or points to missing sensor_data columns.
    """

    registry = _coerce_registry_dict(feature_registry)
    if not registry:
        raise ValueError(
            "intel_input_data.feature_registry is empty. "
            "Build sensor_data with feature steps before activating context."
        )

    catalog_rows: list[dict[str, str]] = []
    for key, value in registry.items():
        catalog_rows.append(_feature_to_catalog_row(str(key), value))

    catalog_df = pd.DataFrame(catalog_rows)
    catalog_df = catalog_df.drop_duplicates(subset=["context_name"], keep="first")

    sensor_columns = {str(col).strip() for col in sensor_data_df.columns if str(col).strip()}
    sensor_columns.discard("datetime")
    missing_required: list[str] = []
    dropped_optional: list[str] = []
    for _, row in catalog_df.iterrows():
        context_name = str(row.get("context_name", "")).strip()
        if not context_name or context_name in sensor_columns:
            continue
        if bool(row.get("__is_derived", False)):
            missing_required.append(context_name)
        else:
            dropped_optional.append(context_name)

    if missing_required:
        raise ValueError(
            "derived feature_registry entries are missing from sensor_data columns. "
            f"missing={len(missing_required)} [{_preview_items(sorted(missing_required))}]"
        )
    if dropped_optional:
        dropped_set = set(dropped_optional)
        catalog_df = catalog_df[
            ~catalog_df["context_name"].astype(str).isin(dropped_set)
        ].copy()

    # Optional enrichment from sensor_table for base sensors. Derived features keep registry values.
    enrich_df = guard_table_df.copy()
    if "context_name" in enrich_df.columns:
        enrich_df = enrich_df.drop_duplicates(subset=["context_name"], keep="first")
        enrich_map = enrich_df.set_index("context_name")
        for col in ["name", "description", "default_units_name", "category_names", "tag"]:
            if col in enrich_map.columns:
                catalog_df[col] = catalog_df.apply(
                    lambda row: (
                        str(row[col]).strip()
                        if str(row[col]).strip()
                        else str(enrich_map.at[row["context_name"], col]).strip()
                        if row["context_name"] in enrich_map.index and pd.notna(enrich_map.at[row["context_name"], col])
                        else str(row[col]).strip()
                    ),
                    axis=1,
                )

    if "__is_derived" in catalog_df.columns:
        catalog_df = catalog_df.drop(columns=["__is_derived"])

    catalog_df["asset_name"] = asset_name
    return catalog_df.reset_index(drop=True), sorted(set(dropped_optional))


def activate_sensor_query_context(
    intel_input_data: Any,
    asset_name: str,
    anomaly_start: str,
) -> str:
    """Register and activate a sensor-query context for one asset.

    Args:
        intel_input_data: Object with `sensor_data`, `sensor_table`, and
            `feature_registry` attributes.
        asset_name: Asset name to select in `sensor_table.asset_name`.
        anomaly_start: Datetime string that anchors event windows for default
            comparisons.

    Returns:
        Generated context ID that is also set as active context.

    Raises:
        ValueError: If input data is missing, feature registry is invalid, asset
            filtering fails, anomaly date is invalid, or anomaly date falls
            outside available analysis period.

    Notes:
        The runtime catalog is built from `feature_registry`. Missing derived
        features fail-fast, while missing base features are dropped from catalog
        with diagnostics in metadata. The context always stores the full
        available sensor-data period
        (`analysis_start` to `analysis_end`) for downstream query windows.
    """

    if intel_input_data is None:
        raise ValueError("intel_input_data is required.")
    if not asset_name or not str(asset_name).strip():
        raise ValueError("asset_name must be a non-empty string.")

    if not hasattr(intel_input_data, "sensor_data"):
        raise ValueError("intel_input_data must expose a 'sensor_data' attribute.")
    if not hasattr(intel_input_data, "sensor_table"):
        raise ValueError("intel_input_data must expose a 'sensor_table' attribute.")
    if not hasattr(intel_input_data, "feature_registry"):
        raise ValueError(
            "intel_input_data must expose a 'feature_registry' attribute."
        )

    # Touch sensor_data first so feature-engineering columns are materialized
    # before reading feature_registry.
    sensor_data_df = _normalize_sensor_data(intel_input_data.sensor_data)
    sensor_table_df = _normalize_sensor_table_for_asset_guard(intel_input_data.sensor_table)

    filtered_table = sensor_table_df[sensor_table_df["asset_name"] == asset_name].copy()
    if filtered_table.empty:
        raise ValueError(
            f"Asset '{asset_name}' was not found in sensor_table. Context activation aborted."
        )

    catalog_df, dropped_optional = _build_catalog_from_feature_registry(
        sensor_data_df=sensor_data_df,
        feature_registry=intel_input_data.feature_registry,
        asset_name=asset_name,
        guard_table_df=filtered_table.reset_index(drop=True),
    )

    analysis_start = sensor_data_df["datetime"].min()
    analysis_end = sensor_data_df["datetime"].max()
    anomaly_ts = pd.Timestamp(pd.to_datetime(anomaly_start, errors="coerce"))
    if pd.isna(anomaly_ts):
        raise ValueError("anomaly_start could not be parsed as datetime.")

    anomaly_ts = _to_default_timezone(pd.Series([anomaly_ts])).iloc[0]
    if anomaly_ts < analysis_start or anomaly_ts > analysis_end:
        raise ValueError(
            "anomaly_start must be within the available sensor_data period."
        )

    context_id = uuid.uuid4().hex
    _CONTEXT_REGISTRY[context_id] = {
        "sensor_data_df": sensor_data_df,
        "sensor_table_df": catalog_df,
        "metadata": {
            "asset_name": asset_name,
            "analysis_start": analysis_start.isoformat(),
            "analysis_end": analysis_end.isoformat(),
            "anomaly_start": anomaly_ts.isoformat(),
            "catalog_source": "feature_registry",
            "catalog_size": int(catalog_df.shape[0]),
            "catalog_dropped_missing_in_data": int(len(dropped_optional)),
            "catalog_dropped_preview": _preview_items(dropped_optional) if dropped_optional else "",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }

    global _ACTIVE_CONTEXT_ID
    _ACTIVE_CONTEXT_ID = context_id
    return context_id


def get_active_sensor_query_context() -> dict[str, Any]:
    """Retrieve the currently active sensor-query context.

    Returns:
        Context dictionary containing normalized sensor data, sensor table, and
        metadata fields.

    Raises:
        KeyError: If no active context exists or registry state is inconsistent.
    """

    if _ACTIVE_CONTEXT_ID is None:
        raise KeyError("No active sensor query context is set.")
    context = _CONTEXT_REGISTRY.get(_ACTIVE_CONTEXT_ID)
    if context is None:
        raise KeyError(
            "Active sensor query context id is set but not found in registry."
        )
    return context


def get_active_sensor_catalog_context_names() -> list[str]:
    """Return sorted context_name values from the active runtime catalog.

    Returns:
        Sorted unique list of context names available for tool discovery/query.

    Raises:
        KeyError: If no active context is set.
        ValueError: If active context has no usable catalog rows.
    """

    context = get_active_sensor_query_context()
    catalog_df = context.get("sensor_table_df")
    if catalog_df is None or catalog_df.empty:
        raise ValueError("Active sensor query context has an empty catalog.")

    if "context_name" not in catalog_df.columns:
        raise ValueError("Active sensor query catalog is missing 'context_name'.")

    context_names = sorted(
        {
            str(value).strip()
            for value in catalog_df["context_name"].tolist()
            if str(value).strip()
        }
    )
    if not context_names:
        raise ValueError("Active sensor query catalog has no valid context_name values.")
    return context_names


def get_active_sensor_query_context_metadata() -> dict[str, Any]:
    """Return metadata for the currently active sensor query context.

    Returns:
        Shallow copy of active context metadata fields.

    Raises:
        KeyError: If no active context is set.
    """

    context = get_active_sensor_query_context()
    metadata = context.get("metadata", {})
    if isinstance(metadata, dict):
        return dict(metadata)
    return {}


def clear_active_sensor_query_context() -> None:
    """Clear the active context pointer without deleting stored contexts."""

    global _ACTIVE_CONTEXT_ID
    _ACTIVE_CONTEXT_ID = None


def release_sensor_query_context(context_id: str) -> None:
    """Remove a context from memory and clear active pointer when needed.

    Args:
        context_id: Context identifier returned by
            `activate_sensor_query_context`.
    """

    global _ACTIVE_CONTEXT_ID
    _CONTEXT_REGISTRY.pop(context_id, None)
    if _ACTIVE_CONTEXT_ID == context_id:
        _ACTIVE_CONTEXT_ID = None


def store_sensor_query_artifact(
    *,
    kind: str,
    mime_type: str,
    payload: str,
    description: str,
) -> dict[str, Any]:
    """Store an artifact payload in the process-local registry.

    Args:
        kind: Artifact category, for example `timeseries_plot`.
        mime_type: Artifact MIME type.
        payload: Serialized payload, for example base64 image.
        description: Short description shown in tool responses.

    Returns:
        Artifact metadata including generated `artifact_id`.
    """

    artifact_id = uuid.uuid4().hex
    artifact = {
        "artifact_id": artifact_id,
        "kind": kind,
        "mime_type": mime_type,
        "payload": payload,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _ARTIFACT_REGISTRY[artifact_id] = artifact
    return artifact


def get_sensor_query_artifact(artifact_id: str) -> dict[str, Any]:
    """Fetch a previously stored artifact by id.

    Args:
        artifact_id: Artifact identifier returned by tool responses.

    Returns:
        Artifact dictionary including original payload.

    Raises:
        KeyError: If the artifact does not exist.
    """

    artifact = _ARTIFACT_REGISTRY.get(artifact_id)
    if artifact is None:
        raise KeyError(f"Artifact '{artifact_id}' was not found.")
    return artifact
