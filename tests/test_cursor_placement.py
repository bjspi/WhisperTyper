"""Balloons and palettes next to the cursor stay on the screen, also at the tray icon in its corner."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QPoint, QRect  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from app.ui import cursor_placement  # noqa: E402
from app.ui.tooltip import MouseFollowerTooltip  # noqa: E402


@pytest.mark.parametrize("corner", ["topLeft", "topRight", "bottomLeft", "bottomRight"])
@pytest.mark.parametrize("message", ["Copied", "Rephrasing failed: " + "a long API error " * 60])
def test_balloon_stays_on_screen_without_covering_the_cursor(qapp, monkeypatch, corner, message):
    area = QApplication.primaryScreen().availableGeometry()
    cursor: QPoint = getattr(area, corner)()
    monkeypatch.setattr(cursor_placement.QCursor, "pos", lambda: cursor)
    try:
        MouseFollowerTooltip.show_tooltip(message, 1000)
        balloon = MouseFollowerTooltip._instance
        assert balloon is not None
        shown = QRect(balloon.pos(), balloon.size())
        assert area.contains(shown)
        assert not shown.contains(cursor)
    finally:
        MouseFollowerTooltip.hide_tooltip()
