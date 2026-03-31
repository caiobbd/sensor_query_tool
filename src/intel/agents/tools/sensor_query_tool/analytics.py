"""Analytics helpers for event-vs-baseline sensor comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from intel.agents.tools.sensor_query_tool.schemas import (
    ChangeHighlight,
    MIN_POINTS_PER_WINDOW,
    SignalMetrics,
)


def _safe_float(value: Any, ndigits: int = 4) -> float | None:
    """Convert numeric values to rounded float when possible."""

    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    try:
        value_f = float(value)
    except Exception:
        return None
    if np.isnan(value_f):
        return None
    return round(value_f, ndigits)


def _compute_slope(series: pd.Series) -> float | None:
    """Compute simple linear slope for a sensor series.

    Args:
        series: Numeric pandas series with datetime ordering already applied.

    Returns:
        Least-squares slope as float or `None` when not enough valid points.
    """

    clean = series.dropna()
    if clean.shape[0] < 2:
        return None
    x = np.arange(clean.shape[0], dtype=float)
    y = clean.to_numpy(dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _variability_shift(event_std: float | None, baseline_std: float | None) -> str:
    """Classify relative variability change between event and baseline windows."""

    if event_std is None or baseline_std is None:
        return "unknown"
    if baseline_std == 0:
        return "up" if event_std > 0 else "flat"
    ratio = event_std / baseline_std
    if ratio > 1.15:
        return "up"
    if ratio < 0.85:
        return "down"
    return "flat"


def build_signal_metrics(
    *,
    sensor_data_df: pd.DataFrame,
    resolved_signals: list[str],
    context_tag_map: dict[str, str],
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    warnings: list[str],
) -> list[SignalMetrics]:
    """Build deterministic comparison metrics for each resolved sensor signal.

    Args:
        sensor_data_df: Full normalized sensor dataframe with datetime column.
        resolved_signals: Context names resolved from query input.
        context_tag_map: Mapping from context_name to tag.
        event_start: Inclusive event-window start.
        event_end: Inclusive event-window end.
        baseline_start: Inclusive baseline-window start.
        baseline_end: Exclusive baseline-window end.
        warnings: Mutable warning list to append non-fatal caveats.

    Returns:
        List of `SignalMetrics` entries ordered by resolved signal order.
    """

    metrics: list[SignalMetrics] = []

    for signal in resolved_signals:
        if signal not in sensor_data_df.columns:
            warnings.append(f"Signal '{signal}' is not present in sensor_data columns.")
            continue

        series_df = sensor_data_df[["datetime", signal]].dropna(subset=[signal]).copy()
        if series_df.empty:
            warnings.append(f"Signal '{signal}' has no valid numeric points.")
            continue

        event_series = series_df[
            (series_df["datetime"] >= event_start) & (series_df["datetime"] <= event_end)
        ][signal]
        baseline_series = series_df[
            (series_df["datetime"] >= baseline_start)
            & (series_df["datetime"] < baseline_end)
        ][signal]

        event_count = int(event_series.count())
        baseline_count = int(baseline_series.count())

        if event_count < MIN_POINTS_PER_WINDOW or baseline_count < MIN_POINTS_PER_WINDOW:
            warnings.append(
                f"Signal '{signal}' has low sample count "
                f"(event={event_count}, baseline={baseline_count})."
            )

        event_mean = _safe_float(event_series.mean())
        baseline_mean = _safe_float(baseline_series.mean())
        event_median = _safe_float(event_series.median())
        baseline_median = _safe_float(baseline_series.median())
        event_min = _safe_float(event_series.min())
        baseline_min = _safe_float(baseline_series.min())
        event_max = _safe_float(event_series.max())
        baseline_max = _safe_float(baseline_series.max())
        event_std = _safe_float(event_series.std())
        baseline_std = _safe_float(baseline_series.std())
        event_slope = _safe_float(_compute_slope(event_series))
        baseline_slope = _safe_float(_compute_slope(baseline_series))

        delta_abs = None
        if event_median is not None and baseline_median is not None:
            delta_abs = _safe_float(event_median - baseline_median)

        delta_pct = None
        if delta_abs is not None and baseline_median not in {None, 0}:
            delta_pct = _safe_float((delta_abs / abs(baseline_median)) * 100.0)

        trend_direction = "flat"
        if delta_abs is not None:
            if delta_abs > 0:
                trend_direction = "up"
            elif delta_abs < 0:
                trend_direction = "down"

        variability = _variability_shift(event_std, baseline_std)

        metrics.append(
            SignalMetrics(
                signal=signal,
                tag=context_tag_map.get(signal, signal),
                event_count=event_count,
                baseline_count=baseline_count,
                event_mean=event_mean,
                baseline_mean=baseline_mean,
                event_median=event_median,
                baseline_median=baseline_median,
                event_min=event_min,
                baseline_min=baseline_min,
                event_max=event_max,
                baseline_max=baseline_max,
                event_std=event_std,
                baseline_std=baseline_std,
                event_slope=event_slope,
                baseline_slope=baseline_slope,
                delta_abs=delta_abs,
                delta_pct=delta_pct,
                trend_direction=trend_direction,
                variability_shift=variability,
            )
        )

    return metrics


def build_change_highlights(signal_metrics: list[SignalMetrics], topn: int = 4) -> list[ChangeHighlight]:
    """Return top movement highlights sorted by absolute percent change."""

    sortable = list(signal_metrics)
    sortable.sort(
        key=lambda m: abs(m.delta_pct) if m.delta_pct is not None else 0,
        reverse=True,
    )

    highlights: list[ChangeHighlight] = []
    for metric in sortable[:topn]:
        highlights.append(
            ChangeHighlight(
                signal=metric.signal,
                direction=metric.trend_direction,
                delta_pct=metric.delta_pct,
                delta_abs=metric.delta_abs,
                event_median=metric.event_median,
                baseline_median=metric.baseline_median,
            )
        )
    return highlights


def build_conclusion(signal_metrics: list[SignalMetrics]) -> str:
    """Build a compact deterministic conclusion string from metrics."""

    if not signal_metrics:
        return "No resolved signals had enough data to compute meaningful comparisons."

    sortable = list(signal_metrics)
    sortable.sort(
        key=lambda m: abs(m.delta_pct) if m.delta_pct is not None else 0,
        reverse=True,
    )
    top = sortable[0]
    movement = "remained near baseline"
    if top.trend_direction == "up":
        movement = "increased versus baseline"
    elif top.trend_direction == "down":
        movement = "decreased versus baseline"

    pct_text = ""
    if top.delta_pct is not None:
        pct_text = f" ({top.delta_pct:.2f}%)."
    else:
        pct_text = "."

    if len(signal_metrics) == 1:
        return f"Signal '{top.signal}' {movement}{pct_text}"

    return (
        f"Compared {len(signal_metrics)} resolved sensors; the largest movement was "
        f"'{top.signal}', which {movement}{pct_text}"
    )

