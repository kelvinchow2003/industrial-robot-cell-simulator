"""One clean, flat light theme (from the approved mockups)."""
from pathlib import Path

ACCENT = "#1f6feb"
TEXT = "#1f2933"
MUTED = "#6b7785"
BORDER = "#e3e6ea"
PANEL = "#ffffff"
BG = "#f4f5f7"
#: the tick drawn in a checked checkbox (Qt style sheets want forward slashes)
CHECK = (Path(__file__).resolve().parents[2] / "assets" / "ui" / "check.svg").as_posix()

STYLE = f"""
* {{ font-family: 'Segoe UI'; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#central {{ background: {BG}; }}
QDialog {{ background: {PANEL}; }}

/* top bar */
QFrame#topbar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QLabel#logo {{ font-weight: 700; font-size: 11pt; }}
QLabel#logoMark {{ background: {ACCENT}; color: white; border-radius: 6px; font-weight: 700; }}
QFrame#modes {{ background: #eef0f3; border-radius: 9px; }}
QPushButton#mode {{ border: none; border-radius: 7px; padding: 6px 16px; background: transparent;
                    color: {MUTED}; font-weight: 600; }}
QPushButton#mode:checked {{ background: {PANEL}; color: {TEXT}; }}
QPushButton#mode:hover:!checked {{ color: {TEXT}; }}
QLineEdit#cellName {{ border: 1px solid transparent; border-radius: 6px; padding: 4px 6px;
                      font-weight: 600; background: transparent; }}
QLineEdit#cellName:hover {{ border-color: {BORDER}; }}
QLineEdit#cellName:focus {{ border-color: {ACCENT}; background: {PANEL}; }}
QLabel#subtle {{ color: {MUTED}; font-size: 9pt; }}
QPushButton#icon {{ border: none; border-radius: 7px; padding: 6px 9px; background: transparent; font-size: 11pt; }}
QPushButton#icon:hover {{ background: #eef2f8; }}
QPushButton#icon:disabled {{ color: #b7bec7; }}
QPushButton#primary {{ border: none; border-radius: 8px; padding: 7px 16px; background: {ACCENT}; color: white;
                       font-weight: 600; }}
QPushButton#primary:hover {{ background: #1a5fd0; }}
QPushButton#pill {{ border: 1px solid {BORDER}; border-radius: 12px; padding: 4px 12px; background: {PANEL};
                    color: {MUTED}; font-size: 9pt; }}
QPushButton#pill[on="true"] {{ background: #e7f6ee; border-color: #bfe6cf; color: #137a43; }}

/* side panels */
QFrame#panel {{ background: {PANEL}; border: none; }}
QFrame#panelLeft {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
QFrame#panelRight {{ background: {PANEL}; border-left: 1px solid {BORDER}; }}
QLabel#h1 {{ font-weight: 700; font-size: 11pt; }}
QLabel#section {{ color: {MUTED}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }}
QSpinBox {{ border: 1px solid {BORDER}; border-radius: 7px; padding: 0px 8px 0px 6px; min-height: 30px;
            background: {PANEL}; }}
QSpinBox:focus {{ border-color: {ACCENT}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; border: none; }}
QListWidget#dataList {{ border: 1px solid {BORDER}; border-radius: 8px; background: {PANEL}; outline: none;
                        padding: 2px; }}
QListWidget#dataList::item {{ padding: 4px 6px; border-radius: 6px; }}
QListWidget#dataList::item:hover {{ background: #f5f8ff; }}
QListWidget#dataList::item:selected {{ background: #eef4ff; color: {TEXT}; }}
QProgressBar {{ border: none; border-radius: 3px; background: #e3e6ea; }}
QProgressBar::chunk {{ border-radius: 3px; background: {ACCENT}; }}
QDoubleSpinBox {{ border: 1px solid {BORDER}; border-radius: 7px; padding: 0px 8px 0px 4px; min-height: 30px;
                  background: {PANEL}; }}
QLineEdit, QComboBox {{ border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 8px;
                                        background: {PANEL}; min-height: 18px; }}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QDoubleSpinBox QLineEdit, QComboBox QLineEdit {{ border: none; padding: 0; min-height: 0; background: transparent; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0px; height: 0px; border: none; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QPushButton#chip {{ border: 1px solid {BORDER}; border-radius: 11px; padding: 3px 0px; background: {PANEL};
                    color: {MUTED}; font-size: 8.5pt; }}
QPushButton#chip:checked {{ background: {TEXT}; border-color: {TEXT}; color: white; }}
QPushButton#ghost {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px; background: {PANEL}; }}
QPushButton#ghost:hover {{ background: #f3f6fa; }}
QPushButton#danger {{ border: 1px solid #f1d3d3; border-radius: 8px; padding: 6px 10px; background: {PANEL};
                      color: #b42318; }}
QPushButton#danger:hover {{ background: #fdf2f2; }}
QPushButton#fold {{ border: none; text-align: left; padding: 4px 0; color: {MUTED}; font-weight: 600; background: transparent; }}
QListWidget#library {{ border: none; background: {PANEL}; outline: none; }}
QListWidget#library::item {{ border: 1px solid {BORDER}; border-radius: 10px; margin: 3px; padding: 4px;
                             color: {TEXT}; font-size: 9pt; }}
QListWidget#library::item:hover {{ border-color: {ACCENT}; background: #f5f8ff; }}
QListWidget#library::item:selected {{ border-color: {ACCENT}; background: #eef4ff; color: {TEXT}; }}
QFrame#card {{ background: #f7f8fa; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#tip {{ background: #f2f7ff; border: 1px solid #d6e4ff; border-radius: 10px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 8px; background: transparent; }}
QScrollBar::handle:vertical {{ background: #d5dae1; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}

/* program mode */
QPushButton#bigAction {{ border: none; border-radius: 10px; padding: 11px 12px; background: {ACCENT}; color: white;
                         font-weight: 700; text-align: left; }}
QPushButton#bigAction:hover {{ background: #1a5fd0; }}
QFrame#block {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#block:hover {{ border-color: {ACCENT}; background: #f5f8ff; }}
QFrame#bottom {{ background: {PANEL}; border-top: 1px solid {BORDER}; }}
QWidget#stripRow {{ background: {PANEL}; }}
QFrame#stepCard {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 11px; }}
QFrame#stepCard:hover {{ border-color: #cfd5dc; }}
QFrame#stepCard[level="warn"] {{ background: #fdf2df; border-color: #e8c27e; }}
QFrame#stepCard[level="bad"] {{ background: #fde8e8; border-color: #e8a3a3; }}
QFrame#stepCard[sel="true"] {{ border: 2px solid {ACCENT}; }}
QLabel#cardTitle {{ font-weight: 600; }}
QLabel#cardNum {{ color: {MUTED}; font-size: 8pt; font-weight: 700; }}
QLabel#cardSub {{ color: #4a5664; font-size: 8.5pt; }}
QLabel#cardWarn {{ color: #8a5a12; font-size: 8.5pt; }}
QLabel#cardBad {{ color: #a12d2d; font-size: 8.5pt; }}
QLabel#dropCard {{ border: 1px dashed #cfd5dc; border-radius: 11px; color: {MUTED}; background: transparent; }}
QFrame#dropMarker {{ background: {ACCENT}; border-radius: 1px; }}
QSlider::groove:horizontal {{ height: 4px; background: #e3e6ea; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: {PANEL};
                              border: 2px solid {ACCENT}; }}
QCheckBox {{ spacing: 6px; background: transparent; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid #b9c0c9; border-radius: 4px; background: {PANEL}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{CHECK}"); }}
QCheckBox::indicator:disabled {{ background: #eef0f3; border-color: {BORDER}; }}
QCheckBox::indicator:checked:disabled {{ background: #a9b1bb; border-color: #a9b1bb; }}

/* overlays on the 3D view */
QFrame#float {{ background: rgba(255,255,255,0.94); border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#empty {{ background: rgba(255,255,255,0.96); border: 1px dashed #b9c3cf; border-radius: 14px; }}
QLabel#emptyTitle {{ font-size: 13pt; font-weight: 700; }}
QLabel#hud {{ font-weight: 600; }}
QFrame#present {{ background: rgba(17,24,39,0.72); border-radius: 14px; }}
QLabel#presentBig {{ color: white; font-size: 26pt; font-weight: 700; }}
QLabel#presentSmall {{ color: #cbd5e1; font-size: 11pt; }}
QLabel#presentLogo {{ color: white; font-size: 14pt; font-weight: 700; }}
"""
