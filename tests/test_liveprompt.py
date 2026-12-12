"""Tests for LivePrompt trigger detection/stripping in app/core/liveprompt.py."""

from __future__ import annotations

from app.core import liveprompt


def test_trigger_list_normalizes_case_and_skips_empty_entries():
    assert liveprompt.parse_trigger_words("Prompt, KI, ") == ["prompt", "ki"]
    assert liveprompt.parse_trigger_words(", ,") == []


class TestContainsTrigger:
    def test_trigger_beyond_scan_depth_is_ignored(self):
        text = "eins zwei drei vier fünf PROMPT sechs"
        assert not liveprompt.contains_trigger(text, ["prompt"], 5)
        assert liveprompt.contains_trigger(text, ["prompt"], 6)

    def test_no_triggers_configured(self):
        assert not liveprompt.contains_trigger("prompt do things", [], 5)

    def test_trigger_matches_whole_words_only(self):
        assert not liveprompt.contains_trigger("Die Kinder spielen", ["ki"], 5)
        assert liveprompt.contains_trigger("Hey KI: schreib was", ["ki"], 5)

    def test_multi_word_trigger(self):
        assert liveprompt.contains_trigger("Das als Anweisung: schreib was", ["als anweisung"], 5)
        assert not liveprompt.contains_trigger("Das als Anweisungen", ["als anweisung"], 5)


class TestStripTrigger:
    def test_earliest_trigger_end_wins(self):
        result = liveprompt.strip_trigger("ki: prompt schreib was", ["prompt", "ki"])
        assert result == "prompt schreib was"

    def test_empty_remainder_falls_back_to_full_text(self):
        assert liveprompt.strip_trigger("prompt", ["prompt"]) == "prompt"

    def test_trigger_inside_a_word_is_not_stripped(self):
        assert liveprompt.strip_trigger("Die Kinder spielen", ["ki"]) == "Die Kinder spielen"
        assert liveprompt.strip_trigger("Kinder, KI: schreib was", ["ki"]) == "schreib was"

    def test_multi_word_trigger_is_stripped(self):
        text = "Das als  \tAnweisung: schreib was"
        assert not liveprompt.contains_trigger(text, ["als anweisung"], 2)
        assert liveprompt.contains_trigger(text, ["als anweisung"], 3)
        assert liveprompt.strip_trigger(text, ["als anweisung"]) == "schreib was"
