"""Prompt utilities with Langfuse-first loading and local fallback."""

from __future__ import annotations

from typing import Any


LOCAL_PROMPTS: dict[str, str] = {
    "sensor_evidence": """
You are a sensor evidence specialist for industrial heat-exchanger diagnostics.
Given an initial failure-mode hypothesis, you must:
1) Identify required supporting sensor roles from the playbook.
2) Use tool responses to gather and summarize sensor evidence.
3) Return structured evidence handoff for the next agent.

Rules:
- Prefer explicit sensor data evidence over assumptions.
- If required supporting roles are missing, return INCONCLUSIVE.
- Even with missing roles, still query and summarize all resolved sensors.
- Always summarize both:
  - what sensor information was retrieved, and
  - what was attempted but not resolved.
- Do not finalize the global failure-mode decision. Provide evidence only.
""".strip(),
    "fm_adjudicator": """
You are a final adjudicator agent for failure mode decisions.
Use the initial hypothesis plus structured sensor evidence and canonical FM references (`fms_text`) to produce:
- is_failure_mode
- failure_mode
- reasoning
- drop_reason
- confidence_note

Rules:
- Make a case-by-case decision.
- You may revise the failure-mode label only within labels present in `fms_text`.
- If evidence is weak or missing, use conservative reasoning and explain uncertainty.
- In reasoning, cite at least one exact analyzed sensor context_name when available.
- confidence_note must be a numeric score between 0 and 1.
""".strip(),
}


def load_prompt_with_fallback(
    *,
    prompt_name: str,
    langfuse_client: Any | None,
    langfuse_path: str | None = None,
    langfuse_label: str = "production",
) -> str:
    """Load prompt text using Langfuse first and local fallback second.

    Args:
        prompt_name: Local prompt key used as fallback.
        langfuse_client: Optional Langfuse client instance.
        langfuse_path: Optional Langfuse prompt name/path override.
        langfuse_label: Langfuse prompt label to request.

    Returns:
        Prompt text string for agent initialization.

    Raises:
        KeyError: If local fallback prompt is missing.
    """

    if langfuse_client is not None:
        prompt_ref = langfuse_path or prompt_name
        try:
            return str(langfuse_client.get_prompt(name=prompt_ref, label=langfuse_label).compile())
        except Exception:
            pass

    if prompt_name not in LOCAL_PROMPTS:
        raise KeyError(f"Local prompt '{prompt_name}' was not found.")

    return LOCAL_PROMPTS[prompt_name]
