"""Qt/magicgui helpers and styles used by the reconstruction widget.

The look follows the myopari plugin of the same lab.
"""

from magicgui import magic_factory
from napari.layers import Image
from qtpy.QtCore import Qt, QThread, Signal
from qtpy.QtWidgets import QFormLayout, QFrame, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

ACCENT = "#1f9aad"  # the teal of the QBI logo
ACCENT_HOVER = "#27aec3"


# Colours are translucent greys, so that the same style works on napari's
# dark and light themes.
def tab_bar_style(text_color="#d8d8d8"):
    """Style of the tab bar, with the text colour of the napari theme.

    napari themes its widgets with a style sheet, not with the Qt palette,
    so the colour must be given: the palette text is dark on the dark theme.
    """
    return f"""
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background: transparent;
        color: {text_color};
        border: none;
        border-bottom: 2px solid transparent;
        padding: 7px 14px;
        margin-right: 2px;
        min-width: 70px;
        min-height: 18px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        border-bottom: 2px solid {ACCENT};
    }}
    QTabBar::tab:hover:!selected {{
        border-bottom: 2px solid rgba(127, 127, 127, 0.5);
    }}
"""


def theme_text_color(viewer):
    """Text colour of the viewer's napari theme (light grey if unknown)."""
    try:
        from napari.utils.theme import get_theme

        return str(get_theme(viewer.theme).text)
    except Exception:
        return "#d8d8d8"


WIDGET_STYLE = f"""
    QTabWidget::pane {{
        border: none;
        background: transparent;
        top: -1px;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QWidget#content {{
        background: transparent;
    }}

    /* napari paints every QWidget solid; the layer picker (magicgui) must
       show the card behind it */
    QWidget#magicrow {{
        background: transparent;
    }}

    QFrame#card {{
        background: rgba(127, 127, 127, 0.10);
        border: 1px solid rgba(127, 127, 127, 0.28);
        border-radius: 8px;
    }}
    QFrame#card QLabel, QFrame#card QCheckBox, QFrame#card QRadioButton {{
        background: transparent;
    }}
    QLabel#cardTitle {{
        color: {ACCENT};
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    QLabel#appTitle {{
        font-size: 18px;
        font-weight: 700;
    }}
    QLabel#hint, QLabel#status {{
        color: #8a8f9a;
    }}
    QLabel:disabled, QCheckBox:disabled {{
        color: rgba(127, 127, 127, 0.7);
    }}
    QFrame#headerLine {{
        background: {ACCENT};
        max-height: 2px;
        border: none;
    }}

    QPushButton {{
        background: rgba(127, 127, 127, 0.16);
        border: 1px solid rgba(127, 127, 127, 0.38);
        border-radius: 6px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{
        background: rgba(127, 127, 127, 0.28);
        border-color: {ACCENT};
    }}
    QPushButton#primary {{
        background: {ACCENT};
        border: 1px solid {ACCENT};
        color: white;
        font-weight: 600;
        padding: 8px 12px;
    }}
    QPushButton#primary:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#primary:disabled {{
        background: rgba(31, 154, 173, 0.35);
        border-color: rgba(31, 154, 173, 0.35);
        color: rgba(255, 255, 255, 0.7);
    }}

    QComboBox {{
        min-width: 112px;  /* room for "TOMODL GPU"; a narrow panel wraps the row */
        border: 1px solid rgba(127, 127, 127, 0.45);
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 20px;
    }}
    QComboBox:hover {{
        border-color: {ACCENT};
    }}

    QProgressBar {{
        border: none;
        background: rgba(127, 127, 127, 0.25);
        border-radius: 3px;
        max-height: 6px;
    }}
    QProgressBar::chunk {{
        background: {ACCENT};
        border-radius: 3px;
    }}
"""


def make_card(title, parent_layout):
    """A rounded group with a small title; returns its inner layout."""
    card = QFrame()
    card.setObjectName("card")
    outer = QVBoxLayout(card)
    outer.setContentsMargins(12, 10, 12, 12)
    outer.setSpacing(8)
    label = QLabel(title.upper())
    label.setObjectName("cardTitle")
    outer.addWidget(label)
    parent_layout.addWidget(card)
    return outer


def make_form(parent_layout):
    """A "label: control" form inside `parent_layout`."""
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.WrapLongRows)  # label above the box in a narrow dock
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    parent_layout.addLayout(form)
    return form


def make_scroll_page():
    """A scrollable tab page; returns (scroll area, content layout)."""
    content = QWidget()
    content.setObjectName("content")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(content)
    return scroll, layout


def make_header(title, subtitle, parent_layout):
    """Plugin name, one line of description and an accent line."""
    title_label = QLabel(title)
    title_label.setObjectName("appTitle")
    subtitle_label = QLabel(subtitle)
    subtitle_label.setObjectName("hint")
    subtitle_label.setWordWrap(True)
    line = QFrame()
    line.setObjectName("headerLine")
    line.setFixedHeight(2)
    for widget in (title_label, subtitle_label, line):
        parent_layout.addWidget(widget)


def make_button(layout, text, callback, primary=False):
    button = QPushButton(text)
    button.setCursor(Qt.PointingHandCursor)
    if primary:
        button.setObjectName("primary")
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button


def status_label(parent_layout, text=""):
    """Small muted, wrapping text for messages to the user."""
    label = QLabel(text)
    label.setObjectName("status")
    label.setWordWrap(True)
    parent_layout.addWidget(label)
    return label


class BarThread(QThread):
    """Thread used to update a progress bar during reconstruction.

    Computes a percent completion based on:
        value, min, max → emits progressChanged(int)

    Signals:
        progressChanged (int): Percentage (0–100).

    Attributes:
        min (int): Lower bound of the progress range.
        max (int): Upper bound of the progress range.
        value (int): Current progress position.
    """

    progressChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.max = 1
        self.min = 0
        self.value = 1

    def run(self):
        percent = (self.value - self.min) / (self.max - self.min) * 100
        self.progressChanged.emit(int(percent))


@magic_factory
def choose_layer(image: Image):
    """Layer-selection helper used by magicgui."""
    pass  # TODO: substitute with a qtwidget without magic functions
