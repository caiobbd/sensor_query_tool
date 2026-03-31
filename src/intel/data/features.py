"""Feature metadata classes used by analysis context models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FeatureMeta:
    """Feature metadata structure compatible with `shape-intel` context models.

    Args:
        context_name: Display name for the feature.
        categories: Category labels associated with the feature.
        parents: Parent features when this feature is derived.
        tag: Tag identifier when available.
        units: Engineering units for the feature.
        description: Optional explanation text.
    """

    context_name: str
    categories: frozenset[str]
    parents: list[str]
    tag: str | None
    units: str | None
    description: str | None

