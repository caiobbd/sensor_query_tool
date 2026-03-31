"""
Base module for intel tools registration and retrieval.
"""

import inspect

from enum import Enum
from functools import wraps
from typing import Any, Callable


_TOOLS: dict[str, dict[str, Any]] = {}


class ToolNotFound(Exception):
    """
    Raised when a tool is not found.
    """

class ToolType(Enum):
    """
    Tool type flags.
    """

    STATE_TRANSFORM = "state_transform"
    LLM_TOOL = "llm_tool"
    UTIL = "util"


def register_tool(name: str, func: Callable, tool_type: ToolType) -> None:
    """
    Registers a tool with the given name and function.
    
    Args:
        name (str): The name of the tool.
        func (Callable): The function implementing the tool.
        tool_type (ToolType): The type of the tool.
    """
    
    sig = inspect.signature(func)
    params = {}
    
    for param_name, param in sig.parameters.items():
        params[param_name] = {
            "type": param.annotation if param.annotation != inspect.Parameter.empty else Any,
            "default": param.default if param.default != inspect.Parameter.empty else None
        }

    _TOOLS[name] = {
        "function": func,
        "type": tool_type,
        "params": params,
        "description": func.__doc__ or "",
        "module": func.__module__
    }

def get_tool(name: str) -> dict[str, Any]:
    """
    Retrieves a registered tool by name.

    Args:
        name (str): The name of the tool.

    Returns:
        dict[str, Any]: The tool's details.
    """

    if name not in _TOOLS:
        raise ToolNotFound(f"Tool '{name}' not found.")
    
    return _TOOLS.get(name)

def list_tools() -> list[str]:
    """
    Retrieves a list of all registered tool names.

    Returns:
        list[str]: List of tool names.
    """

    return list(_TOOLS.keys())

def execute_tool(name: str, **kwargs) -> Any:
    """
    Executes a registered tool by name with the provided arguments.

    Args:
        name (str): The name of the tool.
        **kwargs: Arguments to pass to the tool function.
    
    Returns:
        Any: The result of the tool execution.
    """
    
    tool = get_tool(name)

    return tool["function"](**kwargs)

def intel_tool(name: str | None = None, tool_type: ToolType = ToolType.LLM_TOOL):
    """
    Decorator to register a function as an intel tool.

    Args:
        name (str | None): The name of the tool. If None, uses the function's name.
        tool_type (ToolType): The type of the tool.
    """
    
    def decorator(func):
        tool_name = name or func.__name__
        register_tool(tool_name, func, tool_type)

        @wraps
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        
        return wrapper
    
    return decorator