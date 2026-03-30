from __future__ import annotations

import argparse
import json
import os
import sys

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from lighthouse_ml.master.config.default import default_timezone


def _coerce_to_fmea_model(payload: Any, model_cls):
    if isinstance(payload, model_cls):
        return payload

    if isinstance(payload, dict):
        try:
            return model_cls.model_validate(payload)
        except Exception:
            try:
                return model_cls.parse_obj(payload)
            except Exception:
                return None

    if isinstance(payload, str):
        raw = payload.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start : end + 1]

        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        return _coerce_to_fmea_model(parsed, model_cls)

    return None


def _fmea_model_to_dict(model_obj: Any) -> dict[str, Any]:
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump()
    if hasattr(model_obj, "dict"):
        return model_obj.dict()
    return {
        "is_failure_mode": bool(getattr(model_obj, "is_failure_mode", True)),
        "failure_mode": getattr(model_obj, "failure_mode", None),
        "reasoning": getattr(model_obj, "reasoning", ""),
        "drop_reason": getattr(model_obj, "drop_reason", None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug runner for MV30 graph_tools pipeline and response normalization."
    )
    parser.add_argument(
        "--asset",
        default="MV30-HBG-1120C (CRUDE HEATER)",
        help="Asset name to analyze.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=120,
        help="Number of days between start_date and end_date.",
    )
    parser.add_argument(
        "--past-data-window",
        type=int,
        default=100,
        help="IntelInputData window parameter.",
    )
    parser.add_argument(
        "--present-days-delta",
        type=int,
        default=15,
        help="Recent data availability check window.",
    )
    parser.add_argument(
        "--decision-tree-max-depth",
        type=int,
        default=7,
        help="Decision tree max depth.",
    )
    parser.add_argument(
        "--min-impurity-decrease",
        type=float,
        default=0.0005,
        help="Decision tree min_impurity_decrease.",
    )
    parser.add_argument(
        "--workspace-api-key",
        default=os.getenv("WORKSPACE_API_KEY", ""),
        help="Workspace API key.",
    )
    parser.add_argument(
        "--workspace-api-url",
        default=os.getenv("WORKSPACE_API_URL", ""),
        help="Workspace API base url.",
    )
    args = parser.parse_args()

    if not args.workspace_api_key or not args.workspace_api_url:
        raise ValueError(
            "Missing workspace API credentials. Provide --workspace-api-key and --workspace-api-url."
        )

    tool_dir = Path(r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\sensor_querry_tool")
    hex_root = Path(r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\HEX")
    if str(tool_dir) not in sys.path:
        sys.path.insert(0, str(tool_dir))
    if str(hex_root) not in sys.path:
        sys.path.insert(0, str(hex_root))

    from Intel_pipeline.intel_pipeline_utils import run_intel_hex
    from intel.agents import AgentsGraph
    from intel.agents.base.data_models import AgentSpec
    from intel.agents.failure_mode import FailureModeClassificationResult, FMEAAgent
    from intel.agents import failure_mode as failure_mode_module
    from intel.agents.tools.base import ToolType, register_tool

    from sensor_query_tool import query_sensor_context

    def should_stop_fmea_local(fmea_agent_result):
        response_payload = fmea_agent_result
        if isinstance(fmea_agent_result, dict):
            response_payload = fmea_agent_result.get("response", fmea_agent_result)

        fmea_model = _coerce_to_fmea_model(response_payload, FailureModeClassificationResult)
        if fmea_model is None:
            print(
                f"|-- Debug should_stop_fmea_local: unable to parse response type={type(response_payload)}"
            )
            return False

        if isinstance(fmea_agent_result, dict):
            fmea_agent_result["response"] = _fmea_model_to_dict(fmea_model)

        return not fmea_model.is_failure_mode

    register_tool(
        name="query_sensor_context",
        func=query_sensor_context,
        tool_type=ToolType.LLM_TOOL,
    )

    # Avoid dependency on langfuse prompt fetch for this debug runner.
    failure_mode_module.get_formatted_fmea = lambda equipment_type, langfuse_client: (
        "1. Strainer Blocked - High Pressure Drop\n"
        "Filter differential pressure increases while downstream pressure can decrease."
    )

    local_prompt = """
You are a failure mode classifier for HEX assets.
Use the tool when needed. Return ONLY JSON with keys:
is_failure_mode (bool), failure_mode (string|null), reasoning (string), drop_reason (string|null).
"""

    fmea_spec = AgentSpec(
        agent_name="fmea_agent",
        agent_description="FMEA classifier with sensor query tool",
        agent_version="0.1.0",
        prompt_text=local_prompt,
        tools=["query_sensor_context"],
        model_name="gpt-4.1-mini",
        output_format=FailureModeClassificationResult,
        stopping_condition=should_stop_fmea_local,
    )

    fmea_agent = FMEAAgent(agent_spec=fmea_spec, langfuse_client=None)
    graph_tools = AgentsGraph.build(name="debug_tools", agents=[fmea_agent], langfuse_client=None)

    end_date = datetime.now(tz=default_timezone)
    start_date = end_date - timedelta(days=args.lookback_days)

    print(f"|-- Running debug asset: {args.asset}")
    results = run_intel_hex(
        asset_name=args.asset,
        start_date=start_date,
        end_date=end_date,
        past_data_window=args.past_data_window,
        present_days_delta=args.present_days_delta,
        api_key=args.workspace_api_key,
        root_url=args.workspace_api_url,
        decision_tree_max_depth=args.decision_tree_max_depth,
        min_impurity_decrease=args.min_impurity_decrease,
        graph=graph_tools,
        dict_feature_engineering={},
    )

    print(f"|-- Analysis results count: {len(results)}")
    for i, res in enumerate(results, start=1):
        print(f"\n--- Result {i} | category={res.category_name} ---")
        fmea_exec = next(
            (
                ex
                for ex in res.agents_execution
                if isinstance(ex, dict) and ex.get("agent") == "fmea_agent"
            ),
            None,
        )
        if not fmea_exec:
            print("|-- No fmea_agent execution found.")
            continue

        result_payload = fmea_exec.get("result", {})
        response_payload = result_payload.get("response") if isinstance(result_payload, dict) else None
        print(f"|-- response raw type: {type(response_payload)}")
        print(f"|-- response preview: {str(response_payload)[:400]}")

        model_obj = _coerce_to_fmea_model(response_payload, FailureModeClassificationResult)
        if model_obj is None:
            print("|-- Could not normalize response to FailureModeClassificationResult.")
            continue

        normalized = _fmea_model_to_dict(model_obj)
        print(f"|-- normalized response: {json.dumps(normalized, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
