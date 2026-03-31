"""Public API for sensor query context activation and tool registration."""

from __future__ import annotations

from intel.agents.tools.base import ToolType, register_tool
from intel.agents.tools.sensor_query_tool.catalog_tool import search_sensor_catalog
from intel.agents.tools.sensor_query_tool.query_tool import query_sensor_context
from intel.agents.tools.sensor_query_tool.runtime import (
    activate_sensor_query_context,
    clear_active_sensor_query_context,
    get_active_sensor_catalog_context_names,
    get_active_sensor_query_context_metadata,
    get_sensor_query_artifact,
    release_sensor_query_context,
)


def register_sensor_query_tools() -> None:
    """Register LLM-callable sensor query tools in the local tool registry.

    Notes:
        This function is idempotent under the current registry implementation,
        because registering with the same name replaces the existing entry.
    """

    register_tool(
        name="search_sensor_catalog",
        func=search_sensor_catalog,
        tool_type=ToolType.LLM_TOOL,
    )
    register_tool(
        name="query_sensor_context",
        func=query_sensor_context,
        tool_type=ToolType.LLM_TOOL,
    )


register_sensor_query_tools()


__all__ = [
    "activate_sensor_query_context",
    "clear_active_sensor_query_context",
    "get_active_sensor_catalog_context_names",
    "get_active_sensor_query_context_metadata",
    "get_sensor_query_artifact",
    "query_sensor_context",
    "register_sensor_query_tools",
    "release_sensor_query_context",
    "search_sensor_catalog",
]
