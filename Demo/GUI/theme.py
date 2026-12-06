"""
Light theme for the CognitiveEMS GUI.

The whole look is applied once at startup: the Fusion style, a palette and a
single application-level style sheet. Widgets never call setStyleSheet() at
runtime; state changes (e.g. the status pills) flip a dynamic property and
re-polish only when the value actually changes.
"""

import os

from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPalette

# ---- colours ---------------------------------------------------------------
WINDOW_BG = "#f3f5f8"
CARD_BG = "#ffffff"
BORDER = "#dfe3e9"
BORDER_STRONG = "#c9d0da"
TEXT = "#1d2733"
TEXT_MUTED = "#6b7685"
ACCENT = "#2f6fd6"
ACCENT_HOVER = "#285fb8"
ACCENT_PRESSED = "#214f9a"
DANGER = "#d14343"
DANGER_HOVER = "#b83939"
SUCCESS = "#1f8a4c"
VIDEO_BG = "#11161c"

UI_FONT_CANDIDATES = ("Inter", "Ubuntu", "Noto Sans", "Cantarell", "DejaVu Sans")
MONO_FONT_CANDIDATES = ("Ubuntu Mono", "Noto Mono", "DejaVu Sans Mono", "Liberation Mono")
UI_FONT_POINT_SIZE = 10
MONO_FONT_POINT_SIZE = 9


def _first_available(candidates):
    families = set(QFontDatabase().families())
    for family in candidates:
        if family in families:
            return family
    return None


def mono_font():
    family = _first_available(MONO_FONT_CANDIDATES)
    font = QFont(family) if family else QFont()
    if not family:
        font.setStyleHint(QFont.Monospace)
    font.setPointSize(MONO_FONT_POINT_SIZE)
    return font


_ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def _asset(name):
    # QSS wants forward slashes, even on Windows.
    return os.path.join(_ASSET_DIR, name).replace(os.sep, "/")


STYLE_SHEET = f"""
QWidget {{
    color: {TEXT};
}}
MainWindow, QScrollArea#Sidebar, QWidget#SidebarContents {{
    background: {WINDOW_BG};
}}
QScrollArea#Sidebar {{
    border: none;
}}

/* ---- header ---- */
QLabel#AppTitle {{
    font-size: 17pt;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#StatusPill {{
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 5px 12px;
    background: {CARD_BG};
    color: {TEXT_MUTED};
    font-weight: 600;
}}
QLabel#StatusPill[state="good"] {{
    color: {SUCCESS};
    border-color: #b9dfc8;
    background: #eef8f2;
}}
QLabel#StatusPill[state="bad"] {{
    color: {DANGER};
    border-color: #efc4c4;
    background: #fdf1f1;
}}
QLabel#StatusPill[state="warn"] {{
    color: #a5650b;
    border-color: #ecd3a5;
    background: #fdf6e8;
}}
QLabel#StatusPill[hasIcon="true"] {{
    padding-left: 29px;
}}
QLabel#StatusPill[state="active"] {{
    color: {ACCENT};
    border-color: #bcd0f2;
    background: #eef3fc;
}}

/* ---- cards ---- */
QFrame#Card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QLabel#CardTitle {{
    font-size: 11pt;
    font-weight: 600;
    color: {TEXT};
}}
QLabel#CardSubtitle, QLabel#FieldHint, QLabel#CprCalibration {{
    color: {TEXT_MUTED};
}}
QLabel#FieldValue {{
    color: {TEXT};
}}

/* ---- CPR manikin card ---- */
QFrame#CprTile {{
    background: #f7f9fb;
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#CprTile[state="good"] {{
    background: #eef8f2;
    border-color: #b9dfc8;
}}
QFrame#CprTile[state="warn"] {{
    background: #fdf6e8;
    border-color: #ecd3a5;
}}
QLabel#CprTileTitle {{
    color: {TEXT_MUTED};
    font-size: 8pt;
    font-weight: 600;
}}
QLabel#CprTileValue {{
    font-size: 19pt;
    font-weight: 700;
    color: {TEXT_MUTED};
}}
QLabel#CprTileValue[state="good"] {{
    color: {SUCCESS};
}}
QLabel#CprTileValue[state="warn"] {{
    color: #a5650b;
}}
QLabel#CprTileUnit {{
    color: {TEXT_MUTED};
    padding-bottom: 3px;
}}
QLabel#CprTileHint {{
    color: {TEXT_MUTED};
    font-weight: 600;
}}
QLabel#CprTileHint[state="good"] {{
    color: {SUCCESS};
}}
QLabel#CprTileHint[state="warn"] {{
    color: #a5650b;
}}
QLabel#CprCalibration[state="warn"] {{
    color: #a5650b;
}}

/* ---- text panes ---- */
QTextEdit {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px;
    selection-background-color: {ACCENT};
}}

/* ---- inputs ---- */
QComboBox, QLineEdit, QSpinBox {{
    background: {CARD_BG};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 20px;
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{
    border-color: {ACCENT};
}}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{
    background: #f0f2f5;
    color: {TEXT_MUTED};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    border: none;
    width: 24px;
}}
QComboBox::down-arrow, QSpinBox::down-arrow {{
    image: url({_asset("chevron-down.svg")});
    width: 12px;
    height: 12px;
}}
QSpinBox::up-arrow {{
    image: url({_asset("chevron-up.svg")});
    width: 10px;
    height: 10px;
}}
QSpinBox::down-arrow {{
    width: 10px;
    height: 10px;
}}
QComboBox::down-arrow:disabled, QSpinBox::down-arrow:disabled {{
    image: url({_asset("chevron-down-disabled.svg")});
}}
QSpinBox::up-arrow:disabled {{
    image: url({_asset("chevron-up-disabled.svg")});
}}
QSpinBox {{
    padding-right: 22px;
}}
QSpinBox::up-button, QSpinBox::down-button {{
    subcontrol-origin: border;
    width: 20px;
    border: none;
    background: transparent;
}}
QSpinBox::up-button {{
    subcontrol-position: top right;
}}
QSpinBox::down-button {{
    subcontrol-position: bottom right;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
    background: #eef1f5;
}}
QComboBox QAbstractItemView {{
    background: {CARD_BG};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: #e7eefb;
    selection-color: {TEXT};
    outline: 0;
}}

/* ---- buttons ---- */
QPushButton {{
    background: {CARD_BG};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: #f2f5f9;
}}
QPushButton:pressed {{
    background: #e6ebf2;
}}
QPushButton:disabled {{
    color: #a3acb8;
    background: #f5f6f8;
    border-color: {BORDER};
}}
QPushButton#SmallButton {{
    padding: 4px 10px;
    font-weight: normal;
}}
QPushButton#PrimaryButton {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: white;
}}
QPushButton#PrimaryButton:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#PrimaryButton:pressed {{
    background: {ACCENT_PRESSED};
}}
QPushButton#PrimaryButton:disabled, QPushButton#DangerButton:disabled {{
    color: #a3acb8;
    background: #eceff3;
    border-color: {BORDER};
}}
QPushButton#DangerButton {{
    background: {DANGER};
    border-color: {DANGER};
    color: white;
}}
QPushButton#DangerButton:hover {{
    background: {DANGER_HOVER};
}}
/* segmented control (video HUD mode) */
QPushButton#SegmentButton {{
    padding: 2px 10px;
    min-height: 18px;
    border-radius: 0px;
    background: #f6f8fa;
    color: {TEXT_MUTED};
}}
QPushButton#SegmentButton:hover {{
    background: #eef2f7;
    color: {TEXT};
}}
QPushButton#SegmentButton:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: white;
}}
QPushButton#SegmentButton[segment="first"] {{
    border-top-left-radius: 6px;
    border-bottom-left-radius: 6px;
}}
QPushButton#SegmentButton[segment="middle"] {{
    border-left: none;
}}
QPushButton#SegmentButton[segment="last"] {{
    border-left: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}

/* ---- group boxes inside cards ---- */
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: {TEXT_MUTED};
}}
QGroupBox#FlatGroup {{
    border: none;
    margin-top: 0;
    padding: 0;
}}

/* ---- VU meter ---- */
QProgressBar {{
    background: #e9edf2;
    border: none;
    border-radius: 4px;
    max-height: 8px;
}}
QProgressBar::chunk {{
    background: {SUCCESS};
    border-radius: 4px;
}}

/* ---- splitters & scroll bars ---- */
QSplitter::handle {{
    background: transparent;
}}
QSplitter::handle:hover {{
    background: #dde3ec;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #c7ced8;
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #c7ced8;
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0; height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
QLabel#VideoText {{
    color: #c9d1db;
    background: transparent;
}}
QLabel#VideoPlaceholder {{
    color: #5d6977;
    background: transparent;
}}
QToolTip {{
    background: {TEXT};
    color: white;
    border: none;
    padding: 4px 6px;
}}
"""


def apply_theme(app):
    """Apply style, palette, font and style sheet to the whole application."""
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(WINDOW_BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(CARD_BG))
    palette.setColor(QPalette.AlternateBase, QColor("#f7f8fa"))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(CARD_BG))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipBase, QColor(TEXT))
    palette.setColor(QPalette.ToolTipText, QColor("#ffffff"))
    palette.setColor(QPalette.PlaceholderText, QColor("#9aa3af"))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor("#a3acb8"))
    app.setPalette(palette)

    family = _first_available(UI_FONT_CANDIDATES)
    font = QFont(family) if family else app.font()
    font.setPointSize(UI_FONT_POINT_SIZE)
    app.setFont(font)

    app.setStyleSheet(STYLE_SHEET)
