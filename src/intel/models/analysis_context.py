"""Analysis context models compatible with `shape-intel` conventions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from intel.data.features import FeatureMeta
from intel.models.explainer.base import ModelExplainerResults


class SensorMeta(BaseModel):
    """Metadata model for one sensor in analysis context."""

    asset: str
    name: str
    tag: str
    context_name: str
    units: str
    category: frozenset[str]
    description: str
    nested_attributes: dict[str, Any] = Field(default_factory=dict)


class ModelResult(BaseModel):
    """One model result entry embedded in analysis context."""

    model_name: str
    model_explanation: ModelExplainerResults
    scores: dict[str, float] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


class AnalysisContext(BaseModel):
    """Primary context object passed through the agent graph."""

    analysis_start: str
    analysis_end: str
    anomaly_start: str
    asset: str
    asset_id: str
    equipment_type: str
    category_name: str
    sensor_metadata: list[SensorMeta] = Field(default_factory=list)
    features_metadata: list[FeatureMeta] = Field(default_factory=list)
    model_results: list[ModelResult] = Field(default_factory=list)
    extra_context: dict[str, Any] = Field(default_factory=dict)

