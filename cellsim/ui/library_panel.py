"""
Build-mode library: search, category chips and thumbnail tiles.

Drag a tile into the 3D view to place it (the viewport shows where it will
land). Double-click a tile to add it at a sensible free spot — or, for a robot
while a pedestal is selected, straight onto that pedestal.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QMimeData, QSize, Qt, Signal
from PySide6.QtGui import QDrag, QIcon, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)

from ..sim.library import ASSETS, CATEGORIES, ITEMS, ITEMS_BY_KEY, load_parts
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
    import_requested = Signal()      # "Import CAD part…"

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
        imp = QPushButton("⤓  Import CAD part…", objectName="ghost")
        imp.setToolTip("STEP, STL or OBJ — or drag the file from Explorer straight into the scene")
        imp.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        imp.clicked.connect(self.import_requested.emit)
        col.addWidget(imp)

        self._chips: dict[str, QPushButton] = {}
        cats = ["All", *CATEGORIES]
        half = (len(cats) + 1) // 2                      # two rows: they don't fit the panel in one
        for row_cats in (cats[:half], cats[half:]):
            chips = QHBoxLayout()
            chips.setSpacing(4)
            for cat in row_cats:
                b = QPushButton(cat, objectName="chip", checkable=True)
                b.setMinimumWidth(b.fontMetrics().horizontalAdvance(cat) + 18)
                b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                b.clicked.connect(self._filter)
                chips.addWidget(b)
                self._chips[cat] = b
            chips.addStretch(1)
            col.addLayout(chips)
        group = QButtonGroup(self)                       # one exclusive set across both rows
        for b in self._chips.values():
            group.addButton(b)
        self._chip_group = group
        self._chips["All"].setChecked(True)

        hint = QLabel("Drag into the scene", objectName="section")
        col.addWidget(hint)
        self.list = _TileList()
        self.list.itemDoubleClicked.connect(lambda w: self.add_requested.emit(w.data(KEY_ROLE)))
        col.addWidget(self.list, 1)
        self.reload()

    def reload(self) -> None:
        """(Re)build the tiles — after a CAD import adds a part to the library."""
        load_parts()
        self.list.clear()
        for it in ITEMS:
            w = QListWidgetItem(f"{it.title}\n{it.subtitle}")
            w.setData(KEY_ROLE, it.key)
            w.setToolTip(f"{it.title} — {it.subtitle}\nDrag into the scene, or double-click to add")
            png = Path(it.thumb) if it.thumb else THUMBS / f"{it.key}.png"
            if png.exists():
                w.setIcon(QIcon(QPixmap(str(png))))
            w.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            self.list.addItem(w)
        self._filter()

    def _filter(self) -> None:
        text = self.search.text().strip().lower()
        cat = next(c for c, b in self._chips.items() if b.isChecked())
        for i in range(self.list.count()):
            w = self.list.item(i)
            it = ITEMS_BY_KEY[w.data(KEY_ROLE)]
            ok = (cat == "All" or it.category == cat) and (
                not text or text in f"{it.title} {it.subtitle} {it.category} {it.kind}".lower())
            w.setHidden(not ok)
