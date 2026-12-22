"""Save the settings form by itself: a moment after a choice, and after typing once the field is left."""
from __future__ import annotations

from typing import Callable, Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, QTimer
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QTextEdit,
    QWidget,
)

#: Collects the changes one click causes, and the steps of a dragged slider, into one save.
_DELAY_MS = 400
_TEXT_FIELDS = (QLineEdit, QTextEdit, QPlainTextEdit)


class Autosave(QObject):
    """Watch the controls below ``pages`` and call ``save`` once an edit is complete.

    Half-typed text (a key, a URL, a rule) is never saved while its field has the focus.
    """

    def __init__(self, pages: QWidget, save: Callable[[], None]) -> None:
        """Connect every control that exists now; ones added later report through ``edited``."""
        super().__init__(pages)
        self._pages = pages
        self._save = save
        self._pending = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_DELAY_MS)
        self._timer.timeout.connect(self.flush)
        for widget in pages.findChildren(QWidget):
            self._watch(widget)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._on_focus_changed)

    def edited(self, *_args: object) -> None:
        """Something changed: save soon, or when the text field being typed in is left."""
        self._pending = True
        if not self._typing():
            self._timer.start()

    def flush(self) -> None:
        """Save a pending edit now (the window closes or the app quits)."""
        self._timer.stop()
        if self._pending:
            self._pending = False
            self._save()

    def _watch(self, widget: QWidget) -> None:
        """Connect one control's change signal."""
        if isinstance(widget, QCheckBox):
            widget.toggled.connect(self._chosen)
        elif isinstance(widget, QComboBox):
            if widget.isEditable():
                widget.activated.connect(self._chosen)
                widget.currentTextChanged.connect(self.edited)
            else:
                widget.currentIndexChanged.connect(self._chosen)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.setKeyboardTracking(False)  # report a typed number when it is complete
            widget.valueChanged.connect(self._chosen)
        elif isinstance(widget, QSlider):
            widget.valueChanged.connect(self._chosen)
        elif isinstance(widget, _TEXT_FIELDS) and not isinstance(widget.parent(), (QAbstractSpinBox, QComboBox)):
            widget.textChanged.connect(self.edited)
            if isinstance(widget, QLineEdit):
                widget.returnPressed.connect(self._save_soon)

    def _chosen(self, *_args: object) -> None:
        """A choice is complete right away, unlike typed text."""
        self._pending = True
        self._timer.start()

    def _save_soon(self) -> None:
        if self._pending:
            self._timer.start()

    def _typing(self) -> bool:
        """Whether a text field of the pages has the focus."""
        focus = QApplication.focusWidget()
        text_field = isinstance(focus, _TEXT_FIELDS) or (isinstance(focus, QComboBox) and focus.isEditable())
        return text_field and focus is not None and self._pages.isAncestorOf(focus)

    def _on_focus_changed(self, old: Optional[QWidget], _new: Optional[QWidget]) -> None:
        """Leaving a field, also for another application, completes what was typed in it."""
        # Qt also moves the focus while it deletes the window.
        if old is not None and not sip.isdeleted(self._pages) and self._pages.isAncestorOf(old):
            self._save_soon()
