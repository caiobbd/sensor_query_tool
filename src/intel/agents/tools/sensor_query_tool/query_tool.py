"""Strict sensor query tool with deterministic event-vs-baseline analysis."""

from __future__ import annotations

import json

from typing import Any

import pandas as pd

from intel.agents.tools.sensor_query_tool.analytics import (
    build_change_highlights,
    build_conclusion,
    build_signal_metrics,
)
from intel.agents.tools.sensor_query_tool.plotting import build_timeseries_plot_base64
from intel.agents.tools.sensor_query_tool.runtime import (
    get_active_sensor_query_context,
    store_sensor_query_artifact,
)
from intel.agents.tools.sensor_query_tool.schemas import (
    ArtifactRef,
    MAX_SENSORS_PER_QUERY,
    QuerySensorResponse,
    QueryWindow,
    ToolStatus,
)


def _error_response(
    *,
    conclusion: str,
    warnings: list[str],
    trace: list[str],
) -> dict[str, Any]:
    """Build a standardized error response for `query_sensor_context`."""

    return QuerySensorResponse(
        conclusion=conclusion,
        status=ToolStatus.ERROR,
        changes=[],
        signals=[],
        window=None,
        warnings=warnings,
        trace=trace,
        artifacts=[],
    ).model_dump(mode="json")


def _preview_items(values: list[str], limit: int = 8) -> list[str]:
    """Return a compact preview list for debug prints."""

    items = [str(v) for v in values]
    if len(items) <= limit:
        return items
    return items[:limit] + [f"...(+{len(items) - limit} more)"]


def _dedupe_strings(values: list[str]) -> list[str]:
    """Return de-duplicated string list preserving first-seen order."""

    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def _clone_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a safe deep-copy for cached response payloads."""

    try:
        return json.loads(json.dumps(payload, default=str))
    except Exception:
        return dict(payload)


def _build_cache_key(
    *,
    resolved_signals: list[str],
    lookback_days: int,
    metadata: dict[str, Any],
) -> str:
    """Build stable cache key for query requests within active context."""

    key_payload = {
        "signals": sorted(_dedupe_strings(resolved_signals)),
        "lookback_days": int(lookback_days),
        "analysis_start": metadata.get("analysis_start"),
        "analysis_end": metadata.get("analysis_end"),
        "anomaly_start": metadata.get("anomaly_start"),
    }
    return json.dumps(key_payload, sort_keys=True)


def _resolve_exact_signals(
    sensors: list[str],
    sensor_table_df: pd.DataFrame,
    warnings: list[str],
    trace: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Resolve requested sensors using exact tag/context_name matching only."""

    context_map = {}
    tag_map = {}

    for _, row in sensor_table_df.iterrows():
        context_name = str(row.get("context_name", "")).strip()
        tag = str(row.get("tag", "")).strip()
        if context_name:
            context_map[context_name] = context_name
        if tag and context_name:
            tag_map[tag] = context_name

    resolved: list[str] = []
    seen: set[str] = set()

    for raw_sensor in sensors:
        sensor = str(raw_sensor).strip()
        if sensor in context_map:
            context_name = context_map[sensor]
            if context_name not in seen:
                resolved.append(context_name)
                seen.add(context_name)
            continue

        if sensor in tag_map:
            context_name = tag_map[sensor]
            if context_name not in seen:
                resolved.append(context_name)
                seen.add(context_name)
            continue

        warnings.append(
            f"Sensor '{sensor}' was not resolved. Use exact tag or exact context_name."
        )
        trace.append(f"signal_not_resolved:{sensor}")

    context_tag_map = {value: key for key, value in tag_map.items()}
    return resolved, context_tag_map


def query_sensor_context(
    sensors: list[str],
    lookback_days: int = 30,
) -> dict[str, Any]:
    """Compare requested sensors across anomaly event and baseline windows.

    Args:
        sensors: Exact sensor identifiers. Each entry must match either a full
            `context_name` or exact `tag`.
        lookback_days: Baseline window length in days before `anomaly_start`.

    Returns:
        Structured tool response with deterministic signal metrics, movement
        highlights, warnings, trace logs, and artifact references.

    Notes:
        - Up to 4 sensors are recommended per call for LLM performance. When
          more are provided, inputs are still processed with a warning.
        - Event window starts at stored `anomaly_start` and ends at the latest
          available timestamp in the active context.
        - Full plot payload is stored in artifact registry and returned by
          reference to keep LLM responses compact.
    """

    trace: list[str] = []
    warnings: list[str] = []
    print(
        f"|-- [sensor_query_tool] query_sensor_context sensors={_preview_items(sensors if isinstance(sensors, list) else [sensors])} "
        f"lookback_days={lookback_days}",
        flush=True,
    )

    try:
        if not isinstance(sensors, list) or not sensors:
            return _error_response(
                conclusion="sensors must be a non-empty list.",
                warnings=["Invalid sensors payload."],
                trace=["validation_failed:empty_sensors"],
            )

        normalized_input_sensors = _dedupe_strings(sensors)
        if not normalized_input_sensors:
            return _error_response(
                conclusion="sensors must include at least one non-empty value.",
                warnings=["Invalid sensors payload."],
                trace=["validation_failed:no_valid_sensor_values"],
            )

        if len(normalized_input_sensors) > MAX_SENSORS_PER_QUERY:
            warnings.append(
                f"{len(normalized_input_sensors)} sensors were requested; recommended maximum is "
                f"{MAX_SENSORS_PER_QUERY}. Processing all resolved sensors."
            )
            trace.append(
                f"input_over_recommended_limit:requested={len(normalized_input_sensors)} "
                f"recommended_max={MAX_SENSORS_PER_QUERY}"
            )

        if lookback_days <= 0:
            return _error_response(
                conclusion="lookback_days must be a positive integer.",
                warnings=["Invalid lookback_days."],
                trace=["validation_failed:lookback_days"],
            )

        context = get_active_sensor_query_context()
        sensor_data_df = context["sensor_data_df"]
        sensor_table_df = context["sensor_table_df"]
        metadata = context["metadata"]
        trace.append(
            f"context_loaded:asset={metadata['asset_name']} period={metadata['analysis_start']}->{metadata['analysis_end']}"
        )

        resolved_signals, context_tag_map = _resolve_exact_signals(
            sensors=normalized_input_sensors,
            sensor_table_df=sensor_table_df,
            warnings=warnings,
            trace=trace,
        )

        if not resolved_signals:
            return QuerySensorResponse(
                conclusion="No requested sensors could be resolved for this asset context.",
                status=ToolStatus.NO_MATCH,
                changes=[],
                signals=[],
                window=None,
                warnings=warnings,
                trace=trace + ["query_finished:no_match"],
                artifacts=[],
            ).model_dump(mode="json")

        cache_key = _build_cache_key(
            resolved_signals=resolved_signals,
            lookback_days=lookback_days,
            metadata=metadata,
        )
        query_cache = context.setdefault("_query_cache", {})
        cached_response = query_cache.get(cache_key)
        if isinstance(cached_response, dict):
            cached = _clone_payload(cached_response)
            cached_trace = cached.get("trace", [])
            if not isinstance(cached_trace, list):
                cached_trace = []
            cached_trace = [str(item) for item in cached_trace]
            cached_trace.append("cache_hit:query_sensor_context")
            cached["trace"] = cached_trace
            return cached

        analysis_start = pd.Timestamp(metadata["analysis_start"])
        analysis_end = pd.Timestamp(metadata["analysis_end"])
        anomaly_start = pd.Timestamp(metadata["anomaly_start"])

        event_start = anomaly_start
        event_end = analysis_end
        baseline_start = max(analysis_start, anomaly_start - pd.Timedelta(days=lookback_days))
        baseline_end = anomaly_start
        trace.append(
            "windows_built:"
            f"event={event_start.isoformat()}->{event_end.isoformat()} "
            f"baseline={baseline_start.isoformat()}->{baseline_end.isoformat()}"
        )

        signal_metrics = build_signal_metrics(
            sensor_data_df=sensor_data_df,
            resolved_signals=resolved_signals,
            context_tag_map=context_tag_map,
            event_start=event_start,
            event_end=event_end,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            warnings=warnings,
        )
        trace.append(f"metrics_computed:signals={len(signal_metrics)}")

        if not signal_metrics:
            return QuerySensorResponse(
                conclusion="Resolved signals were found, but no valid metrics could be computed.",
                status=ToolStatus.INSUFFICIENT_DATA,
                changes=[],
                signals=[],
                window=QueryWindow(
                    analysis_start=analysis_start.isoformat(),
                    analysis_end=analysis_end.isoformat(),
                    anomaly_start=anomaly_start.isoformat(),
                    event_start=event_start.isoformat(),
                    event_end=event_end.isoformat(),
                    baseline_start=baseline_start.isoformat(),
                    baseline_end=baseline_end.isoformat(),
                    lookback_days=lookback_days,
                ),
                warnings=warnings,
                trace=trace + ["query_finished:insufficient_data"],
                artifacts=[],
            ).model_dump(mode="json")

        changes = build_change_highlights(signal_metrics=signal_metrics, topn=MAX_SENSORS_PER_QUERY)
        conclusion = build_conclusion(signal_metrics=signal_metrics)

        plot_b64 = build_timeseries_plot_base64(
            sensor_data_df=sensor_data_df,
            signals=[item.signal for item in signal_metrics],
            event_start=event_start,
            event_end=event_end,
            anomaly_start=anomaly_start,
        )
        artifact = store_sensor_query_artifact(
            kind="timeseries_plot",
            mime_type="image/png",
            payload=plot_b64,
            description=(
                f"Sensor comparison plot for {len(signal_metrics)} signal(s) "
                f"on asset {metadata['asset_name']}."
            ),
        )
        trace.append(f"artifact_stored:{artifact['artifact_id']}")

        response = QuerySensorResponse(
            conclusion=conclusion,
            status=ToolStatus.OK,
            changes=changes,
            signals=signal_metrics,
            window=QueryWindow(
                analysis_start=analysis_start.isoformat(),
                analysis_end=analysis_end.isoformat(),
                anomaly_start=anomaly_start.isoformat(),
                event_start=event_start.isoformat(),
                event_end=event_end.isoformat(),
                baseline_start=baseline_start.isoformat(),
                baseline_end=baseline_end.isoformat(),
                lookback_days=lookback_days,
            ),
            warnings=warnings,
            trace=trace + ["query_finished:ok"],
            artifacts=[
                ArtifactRef(
                    artifact_id=artifact["artifact_id"],
                    kind=artifact["kind"],
                    mime_type=artifact["mime_type"],
                    created_at=artifact["created_at"],
                    description=artifact["description"],
                )
            ],
        )
        response_payload = response.model_dump(mode="json")
        query_cache[cache_key] = _clone_payload(response_payload)
        return response_payload

    except Exception as exc:
        trace.append(f"unexpected_error:{exc}")
        return _error_response(
            conclusion=f"Failed to query sensor context: {exc}",
            warnings=warnings + ["Unexpected query error."],
            trace=trace,
        )
