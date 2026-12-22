"""Tray menu: a click right after the menu opens does not trigger the entry under the pointer."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

from app.ui import theme, tray_menu  # noqa: E402
from app.ui.tray_menu import CLICK_GUARD_S, STILL_CLICK_GUARD_S, BadgeTrayMenu  # noqa: E402

pytestmark = pytest.mark.usefixtures("delete_windows_after_test")


def test_a_stray_click_right_after_opening_does_not_quit(qapp, monkeypatch):
    now = 100.0
    monkeypatch.setattr(tray_menu, "time", Mock(monotonic=lambda: now))
    menu = BadgeTrayMenu(None, lambda: theme.palette(False))
    quits = []
    quit_action = menu.addAction("Quit")
    quit_action.triggered.connect(lambda: quits.append(True))
    menu.popup(QPoint(200, 200))
    QTest.qWaitForWindowExposed(menu)
    menu.repaint()  # the guard counts from the first paint
    center = menu.actionGeometry(quit_action).center()
    menu._opened_pos = menu.mapToGlobal(center)  # it opened with the entry under the pointer

    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=center)
    assert not quits

    # A press that came too early does not count when it is released later.
    QTest.mousePress(menu, Qt.MouseButton.LeftButton, pos=center)
    now += CLICK_GUARD_S + 0.1
    QTest.mouseRelease(menu, Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=center)  # the pointer has not moved
    assert not quits

    now += STILL_CLICK_GUARD_S
    QTest.mouseClick(menu, Qt.MouseButton.RightButton, pos=center)
    assert not quits
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=center)
    assert quits == [True]


def test_a_click_after_moving_to_an_entry_counts_sooner(qapp, monkeypatch):
    now = 100.0
    monkeypatch.setattr(tray_menu, "time", Mock(monotonic=lambda: now))
    menu = BadgeTrayMenu(None, lambda: theme.palette(False))
    clicked = Mock()
    action = menu.addAction("Settings")
    action.triggered.connect(lambda: clicked())
    menu.popup(QPoint(200, 200))
    QTest.qWaitForWindowExposed(menu)
    menu.repaint()  # the guard counts from the first paint
    center = menu.actionGeometry(action).center()
    menu._opened_pos = menu.mapToGlobal(center) + QPoint(0, 60)
    now += CLICK_GUARD_S + 0.1
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=center)
    clicked.assert_called_once()
