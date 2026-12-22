"""Place a small window next to the mouse cursor without leaving the screen or covering the cursor."""
from __future__ import annotations

from PyQt6.QtCore import QPoint, QSize
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QApplication

#: Distance between the cursor and the window, on both axes.
_CURSOR_GAP = 15


def position_near_cursor(size: QSize) -> QPoint:
    """Top-left corner for a window of ``size``: below-right of the cursor, on its other side where that does not fit."""
    cursor = QCursor.pos()
    screen = QApplication.screenAt(cursor) or QApplication.primaryScreen()
    if screen is None:
        return cursor + QPoint(_CURSOR_GAP, _CURSOR_GAP)
    area = screen.availableGeometry()
    return QPoint(
        _along_axis(cursor.x(), size.width(), area.left(), area.left() + area.width()),
        _along_axis(cursor.y(), size.height(), area.top(), area.top() + area.height()),
    )


def _along_axis(cursor: int, length: int, start: int, end: int) -> int:
    """Position on one axis of a screen area reaching from ``start`` to ``end``."""
    position = cursor + _CURSOR_GAP
    if position + length > end:
        position = cursor - _CURSOR_GAP - length
    return max(start, min(position, end - length))
