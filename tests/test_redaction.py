"""Tests for the log redaction helper in app/core/redaction.py."""

from __future__ import annotations

from app.core.redaction import LOG_REDACTION_STATE, redact_for_log


def test_log_redaction_preserves_only_the_configured_prefix(monkeypatch):
    monkeypatch.setitem(LOG_REDACTION_STATE, "enabled", True)
    monkeypatch.setitem(LOG_REDACTION_STATE, "keep", 10)
    assert redact_for_log("hi there") == "hi there"
    secret = "this is a very private transcript"
    result = redact_for_log(secret)
    assert result.startswith(secret[:10])
    assert "redacted" in result and "private transcript" not in result

    monkeypatch.setitem(LOG_REDACTION_STATE, "enabled", False)
    assert redact_for_log(secret) == secret
