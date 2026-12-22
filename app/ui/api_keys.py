"""Central credential editor with partially masked previews and password inputs."""
from __future__ import annotations

import uuid
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.api_keys import PROVIDER_NAMES, masked_api_key
from app.core.i18n import TranslationManager
from app.ui import message_dialog


class ApiKeysTab(QWidget):
    """Edit the profiles in a table and notify the task selectors of edits."""

    profiles_changed = pyqtSignal()

    def __init__(self, profiles: list[dict[str, str]], translator: TranslationManager, parent: Optional[QWidget] = None) -> None:
        """Build the editor without storing secrets in table labels or tooltips."""
        super().__init__(parent)
        self.translator = translator
        layout = QVBoxLayout(self)
        self.description = QLabel(self)
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        # Above the list: below a long key table the option scrolled out of sight.
        self.groq_rotation = QCheckBox(self)
        layout.addWidget(self.groq_rotation)
        self.table = QTableWidget(0, 3, self)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        vertical_header, horizontal_header = self.table.verticalHeader(), self.table.horizontalHeader()
        assert vertical_header is not None and horizontal_header is not None
        vertical_header.hide()
        vertical_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        horizontal_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        horizontal_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)
        buttons = QHBoxLayout()
        self.add_button = QPushButton(self)
        self.remove_button = QPushButton(self)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        layout.addLayout(buttons)
        for profile in profiles:
            self._append_profile(profile)
        self.table.itemChanged.connect(self._on_name_edited)
        self.table.itemSelectionChanged.connect(lambda: self.remove_button.setEnabled(self.table.currentRow() >= 0))
        self.add_button.clicked.connect(self._add_profile)
        self.remove_button.clicked.connect(self._remove_profile)
        self.remove_button.setEnabled(False)
        self.retranslate_ui()

    def profiles(self) -> list[dict[str, str]]:
        """Return a fresh snapshot for saving or resolving the currently edited keys."""
        profiles = []
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0)
            provider_cell = self.table.cellWidget(row, 1)
            assert provider_cell is not None
            provider = provider_cell.findChild(QComboBox)
            key_cell = self.table.cellWidget(row, 2)
            assert key_cell is not None
            secret = key_cell.findChild(QLineEdit)
            assert name is not None and isinstance(provider, QComboBox) and isinstance(secret, QLineEdit)
            profiles.append({"id": name.data(Qt.ItemDataRole.UserRole), "name": name.text().strip(),
                             "provider": provider.currentData(), "key": secret.text().strip()})
        return profiles

    def _append_profile(self, profile: dict[str, str]) -> None:
        """Append a complete row before exposing its signals to the task selectors."""
        self.table.blockSignals(True)
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = QTableWidgetItem(profile["name"])
        name.setData(Qt.ItemDataRole.UserRole, profile["id"])
        self.table.setItem(row, 0, name)
        provider_cell = QWidget(self.table)
        provider_layout = QHBoxLayout(provider_cell)
        provider_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        provider_layout.setContentsMargins(8, 6, 8, 6)
        provider = QComboBox(provider_cell)
        provider_layout.addWidget(provider, alignment=Qt.AlignmentFlag.AlignVCenter)
        for provider_id, label in PROVIDER_NAMES.items():
            provider.addItem(label, provider_id)
        provider.setCurrentIndex(provider.findData(profile["provider"]))
        self.table.setCellWidget(row, 1, provider_cell)
        key_cell = QWidget(self.table)
        key_layout = QVBoxLayout(key_cell)
        key_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        key_layout.setContentsMargins(8, 6, 8, 6)
        key_layout.setSpacing(2)
        preview = QLabel(masked_api_key(profile["key"]), key_cell)
        preview.setObjectName("apiKeyPreview")
        preview.setTextFormat(Qt.TextFormat.PlainText)
        key_layout.addWidget(preview)
        secret = QLineEdit(profile["key"], key_cell)
        secret.setEchoMode(QLineEdit.EchoMode.Password)
        key_layout.addWidget(secret)
        self.table.setCellWidget(row, 2, key_cell)
        provider.currentIndexChanged.connect(lambda _index: self.profiles_changed.emit())
        secret.textChanged.connect(lambda text: preview.setText(masked_api_key(text)))
        secret.textChanged.connect(lambda _text: self.profiles_changed.emit())
        self.table.blockSignals(False)

    def _on_name_edited(self, item: QTableWidgetItem) -> None:
        """A cleared name becomes the provider's: every profile needs one to be told apart."""
        if not item.text().strip():
            item.setText(PROVIDER_NAMES[self.profiles()[item.row()]["provider"]])  # reports itself
            return
        self.profiles_changed.emit()

    def _add_profile(self) -> None:
        """Create a named empty profile for the user to fill in."""
        self._append_profile({"id": uuid.uuid4().hex, "name": f"OpenAI {self.table.rowCount() + 1}", "provider": "openai", "key": ""})
        self.table.selectRow(self.table.rowCount() - 1)
        self.retranslate_ui()
        self.profiles_changed.emit()

    def _remove_profile(self) -> None:
        """Remove the selected row (a stored key only after a question); task selections of it become unselected."""
        row = self.table.currentRow()
        if row < 0:
            return
        profile, tr = self.profiles()[row], self.translator.tr
        if profile["key"] and not message_dialog.ask(
            self.window(), tr("api_key_remove_title", name=profile["name"]), tr("remove_permanent_text"),
            tr("remove_confirm_button"), tr("dialog_cancel_button"), message_dialog.WARNING,
        ):
            return
        self.table.removeRow(row)
        self.profiles_changed.emit()

    def retranslate_ui(self) -> None:
        """Translate labels without changing profile names or revealing credentials."""
        tr = self.translator.tr
        self.description.setText(tr("api_key_profiles_description"))
        self.table.setHorizontalHeaderLabels([tr("api_key_name"), tr("api_key_provider"), tr("api_key_label")])
        self.add_button.setText(tr("api_key_add"))
        self.remove_button.setText(tr("api_key_remove"))
        self.groq_rotation.setText(tr("groq_key_rotation"))
        self.groq_rotation.setToolTip(tr("groq_key_rotation_tooltip"))
        for row in range(self.table.rowCount()):
            provider_cell = self.table.cellWidget(row, 1)
            assert provider_cell is not None
            provider = provider_cell.findChild(QComboBox)
            key_cell = self.table.cellWidget(row, 2)
            assert key_cell is not None
            secret = key_cell.findChild(QLineEdit)
            assert isinstance(provider, QComboBox) and isinstance(secret, QLineEdit)
            provider.setItemText(provider.findData("custom"), tr("api_key_custom_provider"))
            secret.setAccessibleName(tr("api_key_label"))
