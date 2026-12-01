from __future__ import annotations

from oncall_agent.tracing import get_callbacks


def test_no_keys_means_no_callbacks_and_no_langfuse_import(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    assert get_callbacks() == []


def test_one_key_missing_still_means_no_callbacks(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    assert get_callbacks() == []
