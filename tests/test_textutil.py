"""Tests for app/core/textutil.py."""

from __future__ import annotations

from app.core.textutil import clean_model_name, demojibake, shorten


class TestDemojibake:
    def test_repairs_latin1_and_cp1252_without_changing_clean_text(self):
        assert demojibake("fÃ¼hrt") == "führt"
        assert demojibake("Ãœbersetzer") == "Übersetzer"
        assert demojibake("Über die Brücke") == "Über die Brücke"

    def test_non_string_passes_through(self):
        assert demojibake(42) == 42
        assert demojibake(None) is None
        assert demojibake(["Ã¼"]) == ["Ã¼"]


def test_clean_model_name_strips_provider_annotation():
    assert clean_model_name("whisper-large-v3-turbo (groq)") == "whisper-large-v3-turbo"


def test_shortening_collapses_whitespace_and_marks_truncation():
    assert shorten("hello\n\n   world\t!") == "hello world !"

    text = "x" * 300
    result = shorten(text, limit=100)
    assert result.endswith(" […]")
    assert len(result) <= 100 + len(" […]")
