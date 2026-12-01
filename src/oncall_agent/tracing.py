"""Optional Langfuse tracing for the graph.

Enabled only if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are both set
(LANGFUSE_HOST is optional; Langfuse defaults to its cloud host if unset).
If neither key is set, get_callbacks() returns an empty list and this
module never imports `langfuse` -- zero impact, no network calls, no
package required. `langfuse` itself is an optional dependency (the
`tracing` extra in pyproject.toml), not a hard requirement of this project.
"""
from __future__ import annotations

from typing import Any


def get_callbacks() -> list[Any]:
    import os

    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return []

    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]
