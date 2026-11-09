"""
Build-mode library: search, category chips and thumbnail tiles.

Drag a tile into the 3D view to place it (the viewport shows where it will
land). Double-click a tile to add it at a sensible free spot — or, for a robot
while a pedestal is selected, straight onto that pedestal.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, QSize, Qt, Signal
from PySide6.QtGui import QDrag, QIcon, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)

from ..sim.library import ASSETS, CATEGORIES, ITEMS, ITEMS_BY_KEY
from .viewport import ITEM_MIME

THUMBS = ASSETS / "thumbnails"
KEY_ROLE = Qt.ItemDataRole.UserRole


class _TileList(QListWidget):
    def __init__(self):
        super().__init__(objectName="library")
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Static)
        self.setIconSize(QSize(96, 72))
        self.setGridSize(QSize(124, 128))
        self.setSpacing(2)
        self.setWordWrap(True)
        self.setDragEnabled(True)
        self.setUniformItemSizes(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def startDrag(self, actions) -> None:
        it = self.currentItem()
        if it is None:
            return
        mime = QMimeData()
        mime.setData(ITEM_MIME, QByteArray(it.data(KEY_ROLE).encode()))
        drag = QDrag(self)
        drag.setMimeData(mime)
        pm = it.icon().pixmap(QSize(96, 72))
        if not pm.isNull():
            drag.setPixmap(pm)
            drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction)


class LibraryPanel(QFrame):
    add_requested = Signal(str)      # library key (double-click)

    def __init__(self, parent=None):
        super().__init__(parent, objectName="panelLeft")
        self.setFixedWidth(292)
        col = QVBoxLayout(self)
        col.setContentsMargins(14, 14, 10, 10)
        col.setSpacing(10)
        title = QLabel("Library", objectName="h1")
        col.addWidget(title)
        self.search = QLineEdit(placeholderText="Search robots, pallets, parts…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        col.addWidget(self.search)

        chips = QHBoxLayout()
        chips.setSpacing(4)
        self._chips: dict[str, QPushButton] = {}
        for cat in ["All", *CATEGORIES]:
            b = QPushButton(cat, objectName="chip", checkable=True, autoExclusive=True)
            b.setMinimumWidth(b.fontMetrics().horizontalAdvance(cat) + 18)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(self._filter)
            chips.addWidget(b)
            self._chips[cat] = b
        self._chips["All"].setChecked(True)
        chips.addStretch(1)
        col.addLayout(chips)

        hint = QLabel("Drag into the scene", objectName="section")
        col.addWidget(hint)
        self.list = _TileList()
        for it in ITEMS:
            w = QListWidgetItem(f"{it.title}\n{it.subtitle}")
            w.setData(KEY_ROLE, it.key)
            w.setToolTip(f"{it.title} — {it.subtitle}\nDrag into the scene, or double-click to add")
            png = THUMBS / f"{it.key}.png"
            if png.exists():
                w.setIcon(QIcon(QPixmap(str(png))))
            w.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            self.list.addItem(w)
        self.list.itemDoubleClicked.connect(lambda w: self.add_requested.emit(w.data(KEY_ROLE)))
        col.addWidget(self.list, 1)

    def _filter(self) -> None:
        text = self.search.text().strip().lower()
        cat = next(c for c, b in self._chips.items() if b.isChecked())
        for i in range(self.list.count()):
            w = self.list.item(i)
            it = ITEMS_BY_KEY[w.data(KEY_ROLE)]
            ok = (cat == "All" or it.category == cat) and (
                not text or text in f"{it.title} {it.subtitle} {it.category} {it.kind}".lower())
            w.setHidden(not ok)
