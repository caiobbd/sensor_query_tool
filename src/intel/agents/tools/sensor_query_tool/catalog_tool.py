"""Catalog discovery tool for selecting candidate supporting sensors."""

from __future__ import annotations

import re

from typing import Any

from intel.agents.tools.sensor_query_tool.runtime import get_active_sensor_query_context
from intel.agents.tools.sensor_query_tool.schemas import (
    CatalogCandidate,
    CatalogRequirementResult,
    CatalogSearchResponse,
    ToolStatus,
)


ROLE_HINTS: dict[str, list[str]] = {
    "anomalous sensor signal": ["pv", "sensor", "reading", "signal", "value"],
    "correlated upstream process variable": ["inlet", "upstream", "process", "temperature", "pressure", "flow"],
    "correlated downstream process variable": ["outlet", "downstream", "process", "temperature", "pressure", "flow"],
    "related flow or pressure reference": ["flow", "pressure", "delta pressure", "pdi", "pi", "fi"],
    "valve opening command": ["valve", "opening", "command", ".mv", "control valve"],
    "temperature control valve opening command": ["temperature", "control", "valve", "opening", "command", ".mv"],
    "temperature setpoint": ["temperature", "set point", "setpoint", ".sp", "target"],
    "temperature present value": ["temperature", "present value", ".pv", "measured"],
    "flow rate": ["flow", "rate", "fi", "fic", "gross", "fiscal", "crude oil flow"],
    "cold side delta pressure": ["cold side", "delta pressure", "pdi"],
    "hot side delta pressure": ["hot side", "delta pressure", "pdi"],
    "cold side inlet filter delta pressure": ["cold side", "inlet filter", "delta pressure", "pdi"],
    "hot side inlet filter delta pressure": ["hot side", "inlet filter", "delta pressure", "pdi"],
    "cold side inlet pressure": ["cold side", "inlet", "pressure", "pi"],
    "hot side inlet pressure": ["hot side", "inlet", "pressure", "pi"],
    "cold side outlet pressure": ["cold side", "outlet", "pressure", "pi"],
    "hot side outlet pressure": ["hot side", "outlet", "pressure", "pi"],
    "cold side inlet temperature": ["cold side", "inlet", "temperature", "ti"],
    "cold side outlet temperature": ["cold side", "outlet", "temperature", "ti"],
    "hot side inlet temperature": ["hot side", "inlet", "temperature", "ti"],
    "hot side outlet temperature": ["hot side", "outlet", "temperature", "ti"],
    "cold side delta temperature": ["cold side", "delta temperature", "temperature difference", "dt"],
    "hot side delta temperature": ["hot side", "delta temperature", "temperature difference", "dt"],
}


def _preview_items(values: list[str], limit: int = 8) -> list[str]:
    """Return a compact preview list for debug prints."""

    items = [str(v) for v in values]
    if len(items) <= limit:
        return items
    return items[:limit] + [f"...(+{len(items) - limit} more)"]


def _normalize_text(text: str) -> str:
    """Normalize free text for deterministic token overlap scoring."""

    return re.sub(r"[^a-z0-9.]+", " ", str(text).lower()).strip()


def _tokenize(text: str) -> set[str]:
    """Tokenize text into normalized, non-empty tokens."""

    return {token for token in _normalize_text(text).split() if token}


def _expand_requirement_tokens(requirement: str) -> set[str]:
    """Expand requirement tokens with role hints when known."""

    normalized = _normalize_text(requirement)
    tokens = _tokenize(normalized)
    hints = ROLE_HINTS.get(normalized, [])
    for hint in hints:
        tokens.update(_tokenize(hint))
    return tokens


def _candidate_haystack(row: dict[str, Any]) -> str:
    """Build searchable candidate text from sensor metadata row."""

    fields = [
        row.get("context_name", ""),
        row.get("name", ""),
        row.get("tag", ""),
        row.get("description", ""),
        row.get("default_units_name", ""),
        row.get("category_names", ""),
    ]
    return " ".join(str(field) for field in fields if field is not None)


def search_sensor_catalog(
    requirements: list[str],
    limit_per_requirement: int = 3,
) -> dict[str, Any]:
    """Search sensor catalog for role-based supporting sensor candidates.

    Args:
        requirements: Role or intent descriptions, for example
            `["valve opening command", "temperature setpoint"]`.
        limit_per_requirement: Maximum number of candidates returned per role.

    Returns:
        Structured response with ranked candidates for each requirement, plus
        warnings and execution trace metadata.

    Notes:
        This tool does not resolve final query sensors automatically. It returns
        ranked exact candidates so callers can choose what to query next.
    """

    trace: list[str] = []
    warnings: list[str] = []
    print(
        f"|-- [sensor_query_tool] search_sensor_catalog requirements={_preview_items(requirements if isinstance(requirements, list) else [requirements])} "
        f"limit_per_requirement={limit_per_requirement}",
        flush=True,
    )

    try:
        if not isinstance(requirements, list) or not requirements:
            return CatalogSearchResponse(
                status=ToolStatus.ERROR,
                requirements=[],
                warnings=["requirements must be a non-empty list of strings."],
                trace=["validation_failed:empty_requirements"],
            ).model_dump(mode="json")

        if limit_per_requirement <= 0:
            return CatalogSearchResponse(
                status=ToolStatus.ERROR,
                requirements=requirements,
                warnings=["limit_per_requirement must be a positive integer."],
                trace=["validation_failed:invalid_limit"],
            ).model_dump(mode="json")

        context = get_active_sensor_query_context()
        sensor_table_df = context["sensor_table_df"]
        trace.append(
            f"context_loaded:asset={context['metadata']['asset_name']} rows={sensor_table_df.shape[0]}"
        )

        matches: list[CatalogRequirementResult] = []
        total_candidates = 0

        for requirement in requirements:
            req = str(requirement).strip()
            if not req:
                warnings.append("One empty requirement was ignored.")
                continue

            req_tokens = _expand_requirement_tokens(req)
            req_norm = _normalize_text(req)
            scored: list[CatalogCandidate] = []

            for _, row in sensor_table_df.iterrows():
                row_dict = row.to_dict()
                haystack = _candidate_haystack(row_dict)
                haystack_tokens = _tokenize(haystack)

                overlap = len(req_tokens & haystack_tokens)
                if overlap == 0:
                    continue

                score = overlap / max(len(req_tokens), 1)

                if req_norm in _normalize_text(str(row_dict.get("context_name", ""))):
                    score += 0.25
                if req_norm in _normalize_text(str(row_dict.get("name", ""))):
                    score += 0.15

                reason = f"token_overlap={overlap}/{len(req_tokens)}"
                scored.append(
                    CatalogCandidate(
                        tag=str(row_dict.get("tag", "")),
                        context_name=str(row_dict.get("context_name", "")),
                        name=str(row_dict.get("name", "")),
                        score=round(float(score), 4),
                        reason=reason,
                    )
                )

            scored.sort(key=lambda item: item.score, reverse=True)
            top = scored[:limit_per_requirement]
            total_candidates += len(top)
            if not top:
                warnings.append(f"No candidates found for requirement '{req}'.")

            matches.append(
                CatalogRequirementResult(
                    requirement=req,
                    candidates=top,
                )
            )
            trace.append(f"requirement_scored:{req} candidates={len(top)}")

        status = ToolStatus.OK if total_candidates > 0 else ToolStatus.NO_MATCH
        return CatalogSearchResponse(
            status=status,
            requirements=[str(item) for item in requirements],
            matches_by_requirement=matches,
            warnings=warnings,
            trace=trace,
        ).model_dump(mode="json")

    except Exception as exc:
        trace.append(f"unexpected_error:{exc}")
        return CatalogSearchResponse(
            status=ToolStatus.ERROR,
            requirements=[str(item) for item in requirements] if isinstance(requirements, list) else [],
            warnings=warnings + [f"search_sensor_catalog failed: {exc}"],
            trace=trace,
        ).model_dump(mode="json")
