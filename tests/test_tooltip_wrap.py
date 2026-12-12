"""Tests for app/ui/tooltip_wrap.py."""

from __future__ import annotations

import pytest

QtGui = pytest.importorskip("PyQt6.QtGui")
from app.ui.tooltip_wrap import wrap_lines, wrapped


@pytest.fixture
def metrics(qapp):
    return QtGui.QFontMetrics(QtGui.QFont("Arial", 10))


def test_lines_stay_within_width_and_keep_every_word(metrics):
    text = "Wenn aktiviert, erscheint die Prompt-Auswahl während einer Aufnahme unter Windows beim Infobereich. " * 3
    lines = wrap_lines(text.strip(), metrics, 300)
    assert len(lines) > 1
    assert all(metrics.horizontalAdvance(line) <= 300 for line in lines)
    assert " ".join(lines).split() == text.split()


def test_explicit_newlines_and_html_are_kept_safe(metrics):
    assert wrap_lines("a\nb", metrics, 300) == ["a", "b"]
    assert wrapped("a < b & c", metrics) == '<p style="white-space:nowrap">a &lt; b &amp; c</p>'
