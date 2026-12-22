"""Tray context menu: a header with logo, name and hotkey, line icons, and letter accelerators.

Each entry shows its accelerator letter as a quiet hint at its right edge; pressing the letter
while the menu is open triggers the entry, also one in a submenu that is not open.

Only a deliberate click triggers an entry: the menu opens upwards from the tray, so its last
entry (Quit) sits under the pointer, and a bouncing button or a touchpad tap that lands just
after the right-click would trigger it by accident (see ``BadgeTrayMenu._deliberate``).
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Dict, Optional

from PyQt6.QtCore import QPoint, QRect, QRectF, Qt
from PyQt6.QtGui import QAction, QColor, QCursor, QIcon, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QShowEvent
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QMenu, QVBoxLayout, QWidget, QWidgetAction

from app.ui.line_icons import round_corners

#: Gap between the accelerator hint and the item's right edge, and the header logo size.
_HINT_MARGIN = 14
_HEADER_ICON_SIZE = 30
#: How long a click on an entry is ignored once the menu is visible, in seconds; longer while the
#: pointer still rests where the menu opened.
CLICK_GUARD_S = 0.4
STILL_CLICK_GUARD_S = 1.0
#: Pointer travel since opening that counts as moved, in pixels.
_MOVED_PX = 6


class BadgeTrayMenu(QMenu):
    """Paint each item's accelerator letter as a hint on its far right, and trigger that item
    directly when its letter is pressed while the menu is open.

    The hint is drawn in ``paintEvent`` (on top of the normal QSS render) rather than via a
    custom ``QStyle``: wrapping the widget's stylesheet style in a QProxyStyle recurses at the
    C++ level and hard-crashes on first paint. Painting over the finished menu is crash-safe and
    keeps the full QSS look (panel, rounded corners, full-width highlight, icon indent) intact.
    """

    def __init__(self, parent: Optional[QWidget], palette: Callable[[], Dict[str, str]]) -> None:
        """``palette`` returns the live theme colors at paint time."""
        super().__init__(parent)
        self._palette = palette
        self.setObjectName("tray")
        self._badge_keys: Dict[str, QAction] = {}
        self._visible_since: Optional[float] = None
        self._opened_pos = QPoint()
        self._pressed = False

    def register_badge(self, key: str, action: QAction) -> None:
        """Map a lowercase accelerator letter to the action it triggers and stamp it for paint."""
        key = key.lower()
        self._badge_keys[key] = action
        action.setData(key)  # read back in paintEvent to render the hint

    def clear_entries(self) -> None:
        """Remove every entry together with its accelerator."""
        self._badge_keys.clear()
        self.clear()

    def _action_for(self, key: str) -> Optional[QAction]:
        """The usable entry with this accelerator, here or in an offered submenu."""
        action = self._badge_keys.get(key)
        if action is not None and action.isEnabled():
            return action
        for entry in self.actions():
            submenu = entry.menu()
            if isinstance(submenu, BadgeTrayMenu) and entry.isEnabled():
                found = submenu._action_for(key)
                if found is not None:
                    return found
        return None

    def _root(self) -> BadgeTrayMenu:
        """The menu that was opened first; submenus are its children."""
        parent = self.parent()
        return parent._root() if isinstance(parent, BadgeTrayMenu) else self

    def add_header(self, icon: QIcon, title: str, status: str, version: str = "") -> QLabel:
        """Logo, name with its version and a state line above the entries (not clickable).

        Returns the state label.
        """
        header = QWidget()
        header.setObjectName("trayHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(12, 8, 16, 6)
        layout.setSpacing(10)
        logo = QLabel()
        if not icon.isNull():
            logo.setPixmap(icon.pixmap(_HEADER_ICON_SIZE, _HEADER_ICON_SIZE))
        texts = QVBoxLayout()
        texts.setSpacing(0)
        name = QLabel(title)
        name.setObjectName("trayTitle")
        state = QLabel(status)
        state.setObjectName("trayStatus")
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        title_row.addWidget(name)
        if version:
            version_label = QLabel(version)
            version_label.setObjectName("trayVersion")
            title_row.addWidget(version_label, 0, Qt.AlignmentFlag.AlignBaseline)
        title_row.addStretch(1)
        texts.addLayout(title_row)
        texts.addWidget(state)
        layout.addWidget(logo)
        layout.addLayout(texts, 1)
        # Enabled, or Qt draws the logo greyed out; without a connected signal it triggers nothing.
        action = QWidgetAction(self)
        action.setDefaultWidget(header)
        self.addAction(action)
        return state

    def showEvent(self, event: Optional[QShowEvent]) -> None:  # noqa: N802 - Qt API
        """Windows 11 rounded corners and shadow; arms the click guard."""
        super().showEvent(event)
        self._visible_since = None  # set by the first paint: opening itself can take a moment
        self._opened_pos = QCursor.pos()
        self._pressed = False
        round_corners(self)

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:  # noqa: N802 - Qt API
        """Pass on a deliberate press; one outside the menu closes it."""
        inside = event is not None and self.rect().contains(event.position().toPoint())
        self._pressed = inside and self._deliberate(event)
        if self._pressed or not inside:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Optional[QMouseEvent]) -> None:  # noqa: N802 - Qt API
        """A release triggers an entry only after a deliberate press in this menu."""
        inside = event is not None and self.rect().contains(event.position().toPoint())
        pressed, self._pressed = self._pressed, False
        if pressed or not inside:
            super().mouseReleaseEvent(event)

    def _deliberate(self, event: Optional[QMouseEvent]) -> bool:
        """A left press, well after the menu became visible, preferably with a moved pointer."""
        if event is None or event.button() != Qt.MouseButton.LeftButton or self._visible_since is None:
            return False
        moved = (event.globalPosition().toPoint() - self._opened_pos).manhattanLength() >= _MOVED_PX
        visible_s = time.monotonic() - self._visible_since
        if visible_s >= (CLICK_GUARD_S if moved else STILL_CLICK_GUARD_S):
            return True
        logging.info("tray_click_ignored visible_ms=%d moved=%s", visible_s * 1000, moved)
        return False

    def keyPressEvent(self, event: Optional[QKeyEvent]) -> None:  # noqa: N802 - Qt API
        """Trigger the action whose accelerator was pressed, wherever it is; a submenu's own letter opens it."""
        key = event.text().lower() if event is not None else ""
        action = (self._action_for(key) or self._root()._action_for(key)) if key else None
        if action is not None and action.menu() is None:
            self.close()
            self._root().close()
            action.trigger()
            return
        if action is not None and action in self.actions():
            self.setActiveAction(action)
            return
        super().keyPressEvent(event)

    def paintEvent(self, event: Optional[QPaintEvent]) -> None:  # noqa: N802 - Qt API
        """Paint the accelerator hints over the regular menu render.

        The update state shows in the entry's text and accent icon (see the tray controller).
        """
        super().paintEvent(event)
        if self._visible_since is None:
            self._visible_since = time.monotonic()
        colors = self._palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for action in self.actions():
            letter = action.data()
            if action.isSeparator() or not action.isVisible() or not isinstance(letter, str) or not letter:
                continue
            self._paint_hint(painter, self.actionGeometry(action), letter, action.isEnabled(), colors)
        painter.end()

    def _paint_hint(self, painter: QPainter, rect: QRect, letter: str, enabled: bool,
                    colors: Dict[str, str]) -> None:
        """Draw the accelerator letter right-aligned in a muted colour, like a shortcut hint."""
        box = QRectF(rect.left(), rect.top(), rect.width() - _HINT_MARGIN, rect.height())
        color = QColor(colors["muted"])
        if not enabled:
            color.setAlpha(110)
        painter.setPen(color)
        painter.setFont(self.font())
        painter.drawText(box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, letter.upper())
