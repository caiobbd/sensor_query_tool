# Sensor Query Tool Package

This folder contains context activation, sensor catalog discovery, strict sensor
query analysis, playbooks, prompt helpers, and response schemas used by the v1
sensor evidence workflow.

## Public Functions

- `activate_sensor_query_context(intel_input_data, asset_name, anomaly_start) -> context_id`
- `clear_active_sensor_query_context()`
- `release_sensor_query_context(context_id)`
- `get_active_sensor_catalog_context_names() -> list[str]`
- `get_active_sensor_query_context_metadata() -> dict`
- `get_sensor_query_artifact(artifact_id)`
- `search_sensor_catalog(requirements, limit_per_requirement=3) -> dict`
- `query_sensor_context(sensors, lookback_days=30) -> dict`

## Behavior Guarantees

- Catalog source is `intel_input_data.feature_registry` (fail-fast if missing).
- Asset filtering is fail-closed (`asset_name` must exist in sensor table rows).
- Full available sensor period is stored in context metadata.
- Query tool accepts exact `tag` or exact `context_name` only.
- Query tool allows up to 4 sensors per call.
- Plot artifact is always generated and returned by reference.
- Every response includes `warnings` and `trace` for observability.

## Typical Agent Usage

1. Context setup once before graph execution:
   - `activate_sensor_query_context(...)`
2. Evidence agent discovers candidate tags:
   - `search_sensor_catalog([...])`
3. Evidence agent requests comparison metrics:
   - `query_sensor_context([...])`
4. Adjudicator consumes evidence payload and returns final FM decision.
