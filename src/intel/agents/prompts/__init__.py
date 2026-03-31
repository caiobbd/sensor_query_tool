"""Prompt registry compatibility module for local IntelAgent imports."""

from __future__ import annotations

from intel.agents.tools.sensor_query_tool.prompts import LOCAL_PROMPTS


class PromptLoadingError(Exception):
    """Raised when a requested local prompt cannot be found."""


def get_prompt(name: str) -> str:
    """Return a local fallback prompt by name.

    Args:
        name: Prompt key available in `LOCAL_PROMPTS`.

    Returns:
        Prompt text as string.

    Raises:
        PromptLoadingError: If the prompt key is not registered.
    """

    if name not in LOCAL_PROMPTS:
        raise PromptLoadingError(f"Prompt '{name}' not found.")
    return LOCAL_PROMPTS[name]

