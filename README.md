# Sensor Query Tool V1

Greenfield implementation of sensor-query tooling and agent scaffolding for
HEX failure mode investigations.

## Goals

- Keep full sensor-data periods available through an implicit active context.
- Provide strict query tooling that agents can call safely.
- Add dedicated evidence and adjudication agent modules following
  `shape-intel` conventions.
- Keep implementation simple, observable, and defensive.

## Package Layout

- `src/intel/agents/sensor_evidence.py`
- `src/intel/agents/fm_adjudicator.py`
- `src/intel/agents/tools/sensor_query_tool/`
- `tests/`

## Quick Usage

```python
from intel.agents.tools.sensor_query_tool import (
    activate_sensor_query_context,
    query_sensor_context,
    search_sensor_catalog,
)

context_id = activate_sensor_query_context(
    intel_input_data=intel_input_data,
    asset_name="MV31-HBG-1120B (CRUDE HEATER)",
    anomaly_start="2026-03-14 18:00:00",
)

catalog = search_sensor_catalog(
    requirements=["temperature setpoint", "temperature present value"],
    limit_per_requirement=3,
)

result = query_sensor_context(
    sensors=["MV31_TIC1103-17.PV", "MV31_TIC1103-17.SP"],
    lookback_days=30,
)
```

## Notes

- `query_sensor_context` accepts exact `tag` or exact `context_name` only.
- At most 4 sensors are allowed per call.
- Plot artifacts are generated for observability and returned by reference.
