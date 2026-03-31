"""Helper utilities for creating optional Langfuse clients."""

from __future__ import annotations

import os

from langfuse import Langfuse


def get_langfuse_client() -> Langfuse | None:
    """Create a Langfuse client from environment variables when possible.

    Returns:
        A configured Langfuse instance when all required credentials are
        available. Returns `None` if credentials are missing or client
        initialization fails.

    Notes:
        This helper keeps local development resilient by making Langfuse
        optional. Callers should always support a `None` client and fall back to
        local prompt text when needed.
    """

    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    base_url = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    if not secret_key or not public_key:
        return None

    try:
        return Langfuse(secret_key=secret_key, public_key=public_key, base_url=base_url)
    except Exception:
        return None

