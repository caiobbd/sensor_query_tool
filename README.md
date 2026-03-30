# Sensor Query Tool (`v2`)

Agent-agnostic sensor investigation tool for `IntelInputData.sensor_data` and
`IntelInputData.sensor_table`, designed for notebook-first validation.

## Files

- `sensor_query_runtime.py`: process-local context registry
- `sensor_query_tool.py`: sensor-list query tool
- `test_sensor_query_tool.py`: contract/unit tests
- `sensor_data_example.csv`: sample time-series fixture
- `sensor_table_example.csv`: sample sensor metadata fixture
- `sample_sensor_plot.png`: plot used in this README
- `HEX_PDCA_tools.ipynb`: local integration notebook

## Runtime API

```python
register_intel_input_data_context(intel_input_data, asset_name=None) -> str
get_sensor_query_context(context_id: str) -> dict
release_sensor_query_context(context_id: str) -> None

set_active_sensor_query_context(context_id: str) -> None
get_active_sensor_query_context_id() -> str | None
clear_active_sensor_query_context() -> None
```

The tool resolves data from the active runtime context. It does not accept `context_id`
from the LLM call.

## Tool API

```python
query_sensor_context(
    sensors: list[str],
    anomaly_start: str | None = None,
    lookback_days: int = 30,
) -> dict[str, Any]
```

## Response Contract (`v2`)

Field order (most to least relevant for downstream agents):

1. `conclusion`
2. `changes`
3. `status`
4. `signals`
5. `window`
6. `warnings`

```json
{
  "conclusion": "Compared 2 resolved sensors; the largest movement was 'Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]', which increased versus baseline (0.79%).",
  "changes": [
    {
      "signal": "Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]",
      "direction": "up",
      "delta_pct": 0.79,
      "delta": 0.1,
      "event_median": 12.7,
      "baseline_median": 12.6
    }
  ],
  "status": "ok|no_match|insufficient_data|error",
  "signals": ["Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]"],
  "window": {
    "event_start": "ISO datetime",
    "event_end": "ISO datetime",
    "lookback_days": 30
  },
  "warnings": []
}
```

Values are JSON primitives only (string/number/list/object/bool/null).

## Resolution Rules

Each requested sensor is resolved in this order:

1. exact `context_name`
2. exact `tag`
3. exact `name`
4. normalized exact (lowercase + punctuation stripped)
5. controlled fallback token overlap (single clear best match only)

If fallback is ambiguous, the tool does not guess and adds a warning.

## Window Logic

All datetimes are normalized to:

```python
from lighthouse_ml.master.config.default import default_timezone
```

- Event window: `anomaly_start -> max(sensor_data datetime)`
- Baseline window: `anomaly_start - lookback_days -> anomaly_start`
- If `anomaly_start` is omitted, event starts at `max_time - min(lookback_days, 7 days)`

## Minimal Usage

```python
context_id = register_intel_input_data_context(intel_input_data, asset_name="MV31-HBG-1120B (CRUDE HEATER)")
set_active_sensor_query_context(context_id)

response = query_sensor_context(
    sensors=[
        "Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]",
        "Pressure - Cold Side Outlet [MV31_PI1103-15B.PV]",
    ],
    anomaly_start="2026-03-14 18:00:00",
    lookback_days=30,
)
```

## Sample Plot (Anomaly = End Date - 15 Days)

For the sample fixture context:

- `event_end = max(sensor_data datetime)`
- `anomaly_start = event_end - 15 days`

![Sample Sensor Data Plot](sample_sensor_plot.png)

Signals shown:

- `Delta Pressure - Cold Side Inlet Filter [MV31_PDI1103-14.PV]`
- `Pressure - Cold Side Outlet [MV31_PI1103-15B.PV]`
- `Temperature - Cold Side Outlet [MV31_TI1103-16.PV]`

## Investigation Steps

When called, the tool:

1. Validates active runtime context.
2. Resolves requested `sensors` deterministically from `sensor_table`.
3. Builds event/baseline windows.
4. Computes median deltas (DuckDB when available, pandas fallback otherwise).
5. Returns compact behavior interpretation for agent consumption.

Runtime logs include:

- `|==> Tool: query_sensor_context | Requested sensors: [...]`
- `|==> Tool: query_sensor_context | Result (status) | resolved_signals=[...] | conclusion=...`
- `|==> Tool: query_sensor_context | Error: ...` (exception path)
