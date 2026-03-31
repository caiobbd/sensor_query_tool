"""Plot helpers for sensor query artifacts."""

from __future__ import annotations

import base64

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd


def _matplotlib_to_base64(fig: plt.Figure, dpi: int = 180) -> str:
    """Convert a matplotlib figure into a base64 PNG string."""

    buf = BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        payload = buf.getvalue()
        if len(payload) == 0:
            raise ValueError("Empty plot payload.")
        return base64.b64encode(payload).decode("utf-8")
    finally:
        buf.close()


def build_timeseries_plot_base64(
    *,
    sensor_data_df: pd.DataFrame,
    signals: list[str],
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    anomaly_start: pd.Timestamp,
) -> str:
    """Build a stacked timeseries plot and return it as base64.

    Args:
        sensor_data_df: Full sensor dataframe including `datetime`.
        signals: Context names to plot, one subplot per signal.
        event_start: Event window start timestamp.
        event_end: Event window end timestamp.
        anomaly_start: Anomaly anchor timestamp.

    Returns:
        PNG image encoded as base64.

    Raises:
        ValueError: If no signals are available for plotting.
    """

    if not signals:
        raise ValueError("At least one signal is required to generate a plot.")

    fig, axes = plt.subplots(
        nrows=len(signals),
        ncols=1,
        figsize=(14, max(3.0, 2.8 * len(signals))),
        sharex=True,
    )
    if len(signals) == 1:
        axes = [axes]

    for idx, signal in enumerate(signals):
        axis = axes[idx]
        if signal not in sensor_data_df.columns:
            axis.set_title(f"{signal} (missing in sensor_data)")
            axis.grid(alpha=0.2)
            continue

        plot_df = sensor_data_df[["datetime", signal]].dropna(subset=[signal])
        if plot_df.empty:
            axis.set_title(f"{signal} (no valid points)")
            axis.grid(alpha=0.2)
            continue

        axis.plot(plot_df["datetime"], plot_df[signal], linewidth=1.2, color="#1f77b4")
        axis.axvspan(event_start, event_end, alpha=0.12, color="#ff7f0e", label="event window")
        axis.axvline(anomaly_start, linestyle="--", linewidth=1.0, color="#d62728", label="anomaly start")
        axis.set_title(signal)
        axis.grid(alpha=0.25)

        if idx == 0:
            axis.legend(loc="upper left")

    fig.tight_layout()
    payload_b64 = _matplotlib_to_base64(fig=fig, dpi=180)
    plt.close(fig)
    return payload_b64

