"""Minimal explainer result model used by analysis context typing."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModelExplainerResults(BaseModel):
    """Serializable model explanation payload.

    Args:
        explanation: Human-readable explanation text.
        causal_analysis: Optional causal bullet list from explainer logic.
        explanation_plots_base64: Optional base64 plot payload.
    """

    explanation: str = ""
    causal_analysis: list[str] = Field(default_factory=list)
    explanation_plots_base64: str | None = None

