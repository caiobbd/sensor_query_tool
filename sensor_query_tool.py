"""
Agent-agnostic sensor query tool (sensor-list driven).

Public entrypoint:
    query_sensor_context(sensors, anomaly_start=None, lookback_days=30)
"""

from __future__ import annotations

import math
import re

from typing import Any

import pandas as pd
from lighthouse_ml.master.config.default import default_timezone

from sensor_query_runtime import (
    debug_sensor_query_runtime_state,
    get_active_sensor_query_context_id,
    list_sensor_query_context_ids,
    get_sensor_query_context,
)


try:
    import duckdb  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    duckdb = None


STATUSES = {"ok", "no_match", "insufficient_data", "error"}
MIN_POINTS_PER_WINDOW = 3
MAX_CHANGES = 3
AMBIGUOUS_PREVIEW = 3


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _tokenize(text: str) -> set[str]:
    tokens = [t for t in _normalize_text(text).split() if len(t) > 1]
    return set(tokens)


def _to_default_timezone_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(pd.to_datetime(value, errors="coerce"))
    if pd.isna(ts):
        return ts
    if ts.tzinfo is None:
        return ts.tz_localize(default_timezone)
    return ts.tz_convert(default_timezone)


def _error_response(message: str, warnings: list[str] | None = None) -> dict[str, Any]:
    return {
        "conclusion": message,
        "changes": [],
        "status": "error",
        "signals": [],
        "window": {},
        "warnings": warnings or [],
    }


def _build_response(
    *,
    conclusion: str,
    changes: list[dict[str, Any]],
    status: str,
    signals: list[str],
    window: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    if status not in STATUSES:
        status = "error"
    return {
        "conclusion": conclusion,
        "changes": changes,
        "status": status,
        "signals": signals,
        "window": window,
        "warnings": warnings,
    }


def _log_tool_call(sensors: Any, lookback_days: int, anomaly_start: str | None) -> None:
    print(
        "    |==> Tool: query_sensor_context | "
        f"Requested sensors: {sensors} | lookback_days={lookback_days} | anomaly_start={anomaly_start}"
    )


def _log_tool_result(response: dict[str, Any]) -> None:
    status = str(response.get("status", "unknown"))
    conclusion = str(response.get("conclusion", ""))
    resolved = response.get("signals", [])
    print(
        "    |==> Tool: query_sensor_context | "
        f"Result ({status}) | resolved_signals={resolved} | conclusion={conclusion}"
    )


def _resolve_context_id_or_fallback() -> tuple[str | None, str | None]:
    """
    Returns an active context id when available.

    Fallback behavior:
    - If active context is missing and exactly one context is registered, use it.
    - Otherwise return no id plus an explanatory error message.
    """

    active_id = get_active_sensor_query_context_id()
    if isinstance(active_id, str) and active_id.strip():
        return active_id, None

    registered_ids = list_sensor_query_context_ids()
    if len(registered_ids) == 1:
        fallback_id = registered_ids[0]
        print(
            "    |==> Tool: query_sensor_context | "
            f"Active context missing. Falling back to single registered context '{fallback_id}'."
        )
        return fallback_id, None

    runtime_debug = debug_sensor_query_runtime_state()
    return None, (
        "No active sensor query context is set. Register and set active context before tool calls. "
        f"Runtime state: {runtime_debug}"
    )


def _build_signal_candidates(sensor_table_df: pd.DataFrame) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for _, row in sensor_table_df.iterrows():
        context_name = str(row.get("context_name", "")).strip()
        if not context_name:
            continue
        name = str(row.get("name", "")).strip()
        tag = str(row.get("tag", "")).strip()
        haystack = " ".join([context_name, name, tag])
        candidates.append(
            {
                "context_name": context_name,
                "name": name,
                "tag": tag,
                "normalized_context": _normalize_text(context_name),
                "normalized_name": _normalize_text(name),
                "normalized_tag": _normalize_text(tag),
                "tokens": _tokenize(haystack),
            }
        )
    return candidates


def _resolve_single_sensor(
    sensor: str,
    candidates: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    query = str(sensor).strip()
    if not query:
        return None, "Empty sensor identifier provided."

    # 1) Exact context_name
    exact_context = [c["context_name"] for c in candidates if c["context_name"] == query]
    if len(exact_context) == 1:
        return exact_context[0], None

    # 2) Exact tag
    exact_tag = [c["context_name"] for c in candidates if c["tag"] == query]
    exact_tag = list(dict.fromkeys(exact_tag))
    if len(exact_tag) == 1:
        return exact_tag[0], None
    if len(exact_tag) > 1:
        return None, f"Sensor '{query}' is ambiguous by exact tag."

    # 3) Exact name
    exact_name = [c["context_name"] for c in candidates if c["name"] == query]
    exact_name = list(dict.fromkeys(exact_name))
    if len(exact_name) == 1:
        return exact_name[0], None
    if len(exact_name) > 1:
        preview = ", ".join(exact_name[:AMBIGUOUS_PREVIEW])
        return None, f"Sensor '{query}' is ambiguous by exact name. Candidates: {preview}."

    normalized_query = _normalize_text(query)

    # 4) Normalized exact (context, tag, name)
    normalized_hits = []
    for c in candidates:
        if normalized_query in {
            c["normalized_context"],
            c["normalized_tag"],
            c["normalized_name"],
        }:
            normalized_hits.append(c["context_name"])

    normalized_hits = list(dict.fromkeys(normalized_hits))
    if len(normalized_hits) == 1:
        return normalized_hits[0], None
    if len(normalized_hits) > 1:
        preview = ", ".join(normalized_hits[:AMBIGUOUS_PREVIEW])
        return None, f"Sensor '{query}' is ambiguous after normalized exact match. Candidates: {preview}."

    # 5) Controlled fallback (single clear best token-overlap)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return None, f"Sensor '{query}' was not resolved."

    scored: list[tuple[float, int, str]] = []
    for c in candidates:
        overlap = len(query_tokens & c["tokens"])
        if overlap == 0:
            continue
        score = overlap / max(len(query_tokens), 1)
        scored.append((score, overlap, c["context_name"]))

    if not scored:
        return None, f"Sensor '{query}' was not resolved."

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_score, best_overlap, best_signal = scored[0]

    required_overlap = 1 if len(query_tokens) <= 2 else 2
    if best_overlap < required_overlap or best_score < 0.5:
        return None, f"Sensor '{query}' was not resolved."

    top = [(s, o, n) for s, o, n in scored if math.isclose(s, best_score, abs_tol=1e-12) and o == best_overlap]
    if len(top) > 1:
        preview = ", ".join([t[2] for t in top[:AMBIGUOUS_PREVIEW]])
        return None, f"Sensor '{query}' is ambiguous after fallback. Candidates: {preview}."

    return best_signal, None


def _resolve_sensors(
    sensors: list[str],
    sensor_table_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    candidates = _build_signal_candidates(sensor_table_df)
    resolved: list[str] = []
    warnings: list[str] = []
    seen = set()

    for sensor in sensors:
        signal, warning = _resolve_single_sensor(sensor, candidates)
        if signal:
            if signal not in seen:
                resolved.append(signal)
                seen.add(signal)
        elif warning:
            warnings.append(warning)

    return resolved, warnings


def _build_windows(
    sensor_data_df: pd.DataFrame,
    anomaly_start: str | None,
    lookback_days: int,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    if lookback_days <= 0:
        raise ValueError("lookback_days must be a positive integer.")

    min_time = _to_default_timezone_ts(sensor_data_df["datetime"].min())
    max_time = _to_default_timezone_ts(sensor_data_df["datetime"].max())
    if pd.isna(min_time) or pd.isna(max_time):
        raise ValueError("sensor_data has invalid datetime boundaries.")

    if anomaly_start is None:
        event_start = max_time - pd.Timedelta(days=min(lookback_days, 7))
    else:
        event_start = _to_default_timezone_ts(anomaly_start)
        if pd.isna(event_start):
            raise ValueError("anomaly_start could not be parsed as datetime.")

    if event_start > max_time:
        raise ValueError("anomaly_start is after the latest sensor_data timestamp.")
    if event_start < min_time:
        raise ValueError("anomaly_start is before the first sensor_data timestamp.")

    event_end = max_time
    comparison_end = event_start
    comparison_start = event_start - pd.Timedelta(days=lookback_days)
    if comparison_start < min_time:
        comparison_start = min_time

    return event_start, event_end, comparison_start, comparison_end


def _run_metrics_duckdb(
    sensor_data_df: pd.DataFrame,
    signals: list[str],
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    comparison_start: pd.Timestamp,
    comparison_end: pd.Timestamp,
) -> pd.DataFrame:
    selected = sensor_data_df[["datetime", *signals]].copy()
    melted = selected.melt(
        id_vars=["datetime"],
        value_vars=signals,
        var_name="context_name",
        value_name="value",
    ).dropna(subset=["value"])

    conn = duckdb.connect(database=":memory:")
    try:
        conn.register("readings", melted)
        placeholders = ",".join(["?"] * len(signals))

        event_sql = f"""
            SELECT context_name, COUNT(*) AS event_count, MEDIAN(value) AS event_median
            FROM readings
            WHERE datetime >= ? AND datetime <= ?
              AND context_name IN ({placeholders})
            GROUP BY context_name
        """
        base_sql = f"""
            SELECT context_name, COUNT(*) AS baseline_count, MEDIAN(value) AS baseline_median
            FROM readings
            WHERE datetime >= ? AND datetime < ?
              AND context_name IN ({placeholders})
            GROUP BY context_name
        """

        event_df = conn.execute(event_sql, [event_start, event_end, *signals]).fetchdf()
        base_df = conn.execute(base_sql, [comparison_start, comparison_end, *signals]).fetchdf()
    finally:
        conn.close()

    return event_df.merge(base_df, on="context_name", how="outer")


def _run_metrics_pandas(
    sensor_data_df: pd.DataFrame,
    signals: list[str],
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    comparison_start: pd.Timestamp,
    comparison_end: pd.Timestamp,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for signal in signals:
        series = sensor_data_df[["datetime", signal]].dropna(subset=[signal]).copy()
        if series.empty:
            rows.append({"context_name": signal})
            continue

        event_series = series[
            (series["datetime"] >= event_start) & (series["datetime"] <= event_end)
        ][signal]
        baseline_series = series[
            (series["datetime"] >= comparison_start) & (series["datetime"] < comparison_end)
        ][signal]

        rows.append(
            {
                "context_name": signal,
                "event_count": int(event_series.count()),
                "event_median": float(event_series.median()) if not event_series.empty else None,
                "baseline_count": int(baseline_series.count()),
                "baseline_median": (
                    float(baseline_series.median()) if not baseline_series.empty else None
                ),
            }
        )

    return pd.DataFrame(rows)


def _calculate_deltas(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return metrics_df

    out = metrics_df.copy()
    out["delta"] = out["event_median"] - out["baseline_median"]

    def _pct(row: pd.Series) -> float | None:
        base = row.get("baseline_median")
        if base is None or pd.isna(base) or base == 0:
            return None
        return (row["delta"] / abs(base)) * 100.0

    out["delta_pct"] = out.apply(_pct, axis=1)
    return out


def _round_num(value: Any, ndigits: int = 3) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), ndigits)


def _to_change_rows(metrics_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in metrics_df.head(MAX_CHANGES).iterrows():
        delta = row.get("delta")
        direction = "flat"
        if delta is not None and not pd.isna(delta):
            if delta > 0:
                direction = "up"
            elif delta < 0:
                direction = "down"

        rows.append(
            {
                "signal": str(row.get("context_name", "")),
                "direction": direction,
                "delta_pct": _round_num(row.get("delta_pct"), 2),
                "delta": _round_num(delta, 3),
                "event_median": _round_num(row.get("event_median"), 3),
                "baseline_median": _round_num(row.get("baseline_median"), 3),
            }
        )
    return rows


def _build_interpretation(
    resolved_signals: list[str],
    metrics_df: pd.DataFrame,
    lookback_days: int,
    warnings: list[str],
) -> tuple[str, str, list[dict[str, Any]], list[str]]:
    if metrics_df.empty:
        return (
            "insufficient_data",
            "No valid values were found for resolved sensors.",
            [],
            warnings,
        )

    valid = metrics_df[
        (metrics_df.get("event_count", 0) >= MIN_POINTS_PER_WINDOW)
        & (metrics_df.get("baseline_count", 0) >= MIN_POINTS_PER_WINDOW)
    ].copy()

    for _, row in metrics_df.iterrows():
        signal = str(row.get("context_name", ""))
        event_count = int(row.get("event_count") or 0)
        baseline_count = int(row.get("baseline_count") or 0)
        if event_count < MIN_POINTS_PER_WINDOW or baseline_count < MIN_POINTS_PER_WINDOW:
            warnings.append(
                f"Signal '{signal}' has low sample count (event={event_count}, baseline={baseline_count})."
            )

    if valid.empty:
        return (
            "insufficient_data",
            "Resolved sensors were found, but there is not enough data for reliable comparison.",
            [],
            warnings,
        )

    valid["abs_delta_pct"] = valid["delta_pct"].abs().fillna(0)
    valid = valid.sort_values("abs_delta_pct", ascending=False)
    changes = _to_change_rows(valid)

    top = valid.iloc[0]
    top_signal = str(top["context_name"])
    top_delta = top["delta"]
    top_delta_pct = top.get("delta_pct")

    if pd.isna(top_delta) or abs(float(top_delta)) < 1e-9:
        movement = "remained near baseline"
    elif float(top_delta) > 0:
        movement = "increased versus baseline"
    else:
        movement = "decreased versus baseline"

    pct_text = ""
    if top_delta_pct is not None and not pd.isna(top_delta_pct):
        pct_text = f" ({float(top_delta_pct):.2f}%)"

    if len(resolved_signals) > 1:
        conclusion = (
            f"Compared {len(resolved_signals)} resolved sensors; the largest movement was "
            f"'{top_signal}', which {movement}{pct_text}."
        )
    else:
        conclusion = (
            f"Signal '{top_signal}' {movement}{pct_text} in the event window versus "
            f"the prior {lookback_days} days."
        )

    return "ok", conclusion, changes, warnings


def query_sensor_context(
    sensors: list[str],
    anomaly_start: str | None = None,
    lookback_days: int = 30,
) -> dict[str, Any]:
    """
    Query sensor behavior for an explicit list of sensors.

    Args:
        sensors: List of sensor identifiers from the provided sensor catalog.
            Prefer exact `context_name` entries (e.g. "Delta Pressure ... [TAG]"),
            but exact `tag` and exact `name` are also supported.
        anomaly_start: Optional event start datetime string. Accepts ISO-8601
            or pandas-parseable datetime text. If omitted, tool uses a recent
            window ending at the latest available timestamp.
        lookback_days: Positive integer baseline length in days. Typical values:
            7, 30, 60, 90, 100.

    Returns:
        JSON-primitive dict with keys:
            `conclusion`, `changes`, `status`, `signals`, `window`, `warnings`.
    """
    _log_tool_call(sensors=sensors, lookback_days=lookback_days, anomaly_start=anomaly_start)

    try:
        if not isinstance(sensors, list) or len(sensors) == 0:
            response = _error_response("sensors must be a non-empty list of sensor identifiers.")
            _log_tool_result(response)
            return response

        if not all(isinstance(s, str) and s.strip() for s in sensors):
            response = _error_response("All sensors entries must be non-empty strings.")
            _log_tool_result(response)
            return response

        context_id, context_error = _resolve_context_id_or_fallback()
        if context_error:
            response = _error_response(
                context_error
            )
            _log_tool_result(response)
            return response

        context = get_sensor_query_context(context_id)
        sensor_data_df = context["sensor_data_df"]
        sensor_table_df = context["sensor_table_df"]

        resolved_signals, warnings = _resolve_sensors(sensors, sensor_table_df)
        if not resolved_signals:
            response = _build_response(
                conclusion="No requested sensors could be resolved for this asset context.",
                changes=[],
                status="no_match",
                signals=[],
                window={},
                warnings=warnings or ["Use exact context_name or tag from the provided sensor catalog."],
            )
            _log_tool_result(response)
            return response

        event_start, event_end, comparison_start, comparison_end = _build_windows(
            sensor_data_df=sensor_data_df,
            anomaly_start=anomaly_start,
            lookback_days=lookback_days,
        )

        if duckdb is not None:
            metrics_df = _run_metrics_duckdb(
                sensor_data_df=sensor_data_df,
                signals=resolved_signals,
                event_start=event_start,
                event_end=event_end,
                comparison_start=comparison_start,
                comparison_end=comparison_end,
            )
        else:
            metrics_df = _run_metrics_pandas(
                sensor_data_df=sensor_data_df,
                signals=resolved_signals,
                event_start=event_start,
                event_end=event_end,
                comparison_start=comparison_start,
                comparison_end=comparison_end,
            )

        metrics_df = _calculate_deltas(metrics_df)
        status, conclusion, changes, warnings = _build_interpretation(
            resolved_signals=resolved_signals,
            metrics_df=metrics_df,
            lookback_days=lookback_days,
            warnings=warnings,
        )

        window = {
            "event_start": event_start.isoformat(),
            "event_end": event_end.isoformat(),
            "lookback_days": int(lookback_days),
        }

        response = _build_response(
            conclusion=conclusion,
            changes=changes,
            status=status,
            signals=resolved_signals,
            window=window,
            warnings=warnings,
        )
        _log_tool_result(response)
        return response

    except Exception as exc:
        response = _error_response(
            message=f"Failed to query sensor context: {exc}",
            warnings=["Unexpected tool error."],
        )
        _log_tool_result(response)
        print(f"    |==> Tool: query_sensor_context | Error: {exc}")
        return response
