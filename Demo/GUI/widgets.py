"""
Small reusable widgets for the CognitiveEMS GUI.

Performance notes:
- VideoView paints the frame itself. Its size never depends on what it
  shows, so a new frame never triggers a relayout of the window.
- StatusPill re-polishes only when its state actually changes.
"""

from PyQt5.QtCore import QPointF, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from GUI import theme


class Card(QFrame):
    """White rounded panel with a title row (title, optional subtitle)."""

    def __init__(self, title, subtitle=None, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("CardTitle")
        header.addWidget(self.title_label)
        self.subtitle_label = None
        if subtitle:
            self.subtitle_label = QLabel(subtitle)
            self.subtitle_label.setObjectName("CardSubtitle")
            header.addWidget(self.subtitle_label)
        header.addStretch(1)
        self.header_layout = header
        outer.addLayout(header)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        outer.addLayout(self.body, 1)

    def add_header_widget(self, widget):
        self.header_layout.addWidget(widget)

    def addWidget(self, widget, stretch=0):
        self.body.addWidget(widget, stretch)

    def addLayout(self, layout, stretch=0):
        self.body.addLayout(layout, stretch)


def draw_icon(painter, kind, rect, color):
    """
    Small line icons drawn in `color` (so they follow the pill's state colour):
    globe, bluetooth, usb, wave, server. `rect` is a square QRectF.
    """
    s = rect.width() / 12.0

    def pt(x, y):
        return QPointF(rect.left() + x * s, rect.top() + y * s)

    pen = QPen(color, max(1.0, 1.3 * s))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    path = QPainterPath()
    if kind == "globe":
        path.addEllipse(QRectF(pt(0.8, 0.8), pt(11.2, 11.2)))
        path.addEllipse(QRectF(pt(3.6, 0.8), pt(8.4, 11.2)))
        path.moveTo(pt(0.8, 6.0))
        path.lineTo(pt(11.2, 6.0))
    elif kind == "bluetooth":
        path.moveTo(pt(2.8, 3.6))
        for x, y in ((8.8, 8.6), (6.0, 11.2), (6.0, 0.8), (8.8, 3.4), (2.8, 8.4)):
            path.lineTo(pt(x, y))
    elif kind == "usb":
        path.moveTo(pt(6.0, 11.0))
        path.lineTo(pt(6.0, 1.2))
        path.moveTo(pt(4.4, 2.8))
        path.lineTo(pt(6.0, 1.0))
        path.lineTo(pt(7.6, 2.8))
        path.moveTo(pt(6.0, 8.0))
        path.lineTo(pt(2.8, 6.0))
        path.lineTo(pt(2.8, 4.4))
        path.moveTo(pt(6.0, 6.6))
        path.lineTo(pt(9.2, 4.8))
        path.lineTo(pt(9.2, 3.6))
        path.addEllipse(QRectF(pt(4.9, 9.4), pt(7.1, 11.6)))
    elif kind == "server":
        path.addRoundedRect(QRectF(pt(1.0, 1.2), pt(11.0, 5.4)), 1.2 * s, 1.2 * s)
        path.addRoundedRect(QRectF(pt(1.0, 6.6), pt(11.0, 10.8)), 1.2 * s, 1.2 * s)
        path.moveTo(pt(3.2, 3.3))
        path.lineTo(pt(3.3, 3.3))
        path.moveTo(pt(3.2, 8.7))
        path.lineTo(pt(3.3, 8.7))
        path.moveTo(pt(5.8, 3.3))
        path.lineTo(pt(8.8, 3.3))
        path.moveTo(pt(5.8, 8.7))
        path.lineTo(pt(8.8, 8.7))
    elif kind == "wave":
        path.moveTo(pt(0.6, 6.5))
        for x, y in ((3.0, 6.5), (4.6, 2.0), (7.2, 10.6), (8.8, 6.5), (11.4, 6.5)):
            path.lineTo(pt(x, y))
    painter.drawPath(path)
    painter.restore()


class StatusPill(QLabel):
    """
    Rounded status label. States: neutral, good, warn, bad, active.
    Optional leading icon (see draw_icon), tinted with the text colour.
    set_clickable(True) shows a hand cursor and emits clicked() on click.
    """

    clicked = pyqtSignal()

    ICON_SIZE = 12
    ICON_LEFT = 10  # = QSS border + left padding of a pill without an icon

    def __init__(self, text="", state="neutral", parent=None, icon=None):
        super().__init__(text, parent)
        self.setObjectName("StatusPill")
        self.setAlignment(Qt.AlignCenter)
        self._state = None
        self._icon = None
        self.set_icon(icon)
        self.set_state(text, state)

    def set_state(self, text, state):
        if text != self.text():
            self.setText(text)
        if state != self._state:
            self._state = state
            self.setProperty("state", state)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def state(self):
        return self._state

    def set_icon(self, icon):
        if icon == self._icon:
            return
        had_icon = self._icon is not None
        self._icon = icon
        if had_icon != (icon is not None):
            self.setProperty("hasIcon", icon is not None)
            self.style().unpolish(self)
            self.style().polish(self)
        self.update()

    def set_clickable(self, clickable):
        self._clickable = bool(clickable)
        self.setCursor(Qt.PointingHandCursor if clickable else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if getattr(self, "_clickable", False) and event.button() == Qt.LeftButton \
                and self.rect().contains(event.pos()):
            self.clicked.emit()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._icon is None:
            return
        painter = QPainter(self)
        size = self.ICON_SIZE
        rect = QRectF(self.ICON_LEFT, (self.height() - size) / 2.0, size, size)
        draw_icon(painter, self._icon, rect, self.palette().color(self.foregroundRole()))
        painter.end()


class CurrentPageStack(QStackedWidget):
    """QStackedWidget that sizes itself to the visible page only
    (QStackedLayout otherwise reserves room for the largest page)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(self._on_current_changed)

    def _on_current_changed(self, _index):
        current = self.currentWidget()
        for i in range(self.count()):
            page = self.widget(i)
            policy = QSizePolicy.Preferred if page is current else QSizePolicy.Ignored
            page.setSizePolicy(policy, policy)
        self.updateGeometry()

    def addWidget(self, widget):
        index = super().addWidget(widget)
        self._on_current_changed(self.currentIndex())
        return index

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()

    def hasHeightForWidth(self):
        page = self.currentWidget()
        return page.hasHeightForWidth() if page is not None else False

    def heightForWidth(self, width):
        page = self.currentWidget()
        return page.heightForWidth(width) if page is not None else -1


class VideoView(QWidget):
    """
    Drop-in replacement for the QLabel used as the video surface.

    Keeps the subset of the QLabel API the main window uses (setPixmap,
    setText, clear, pixmap, setAlignment) and adds setImage() for the live
    preview path, which paints the QImage directly without converting to a
    QPixmap. The display thread already scales frames to this widget's size
    (see `resized`), so the common case is a 1:1 blit.
    """

    resized = pyqtSignal(int, int)

    PLACEHOLDER_TEXT = "No video"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 180)
        self._bg = QColor(theme.VIDEO_BG)
        self._image = None
        self._pixmap = None

        self._text_label = QLabel(self)
        self._text_label.setAlignment(Qt.AlignCenter)
        self._text_label.setWordWrap(True)
        self._text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._text_label.setAttribute(Qt.WA_TranslucentBackground, True)
        self._text_label.setObjectName("VideoText")
        self._text_label.hide()

        self._placeholder = QLabel(self.PLACEHOLDER_TEXT, self)
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._placeholder.setObjectName("VideoPlaceholder")

    # ---- size -------------------------------------------------------------
    def sizeHint(self):
        return QSize(640, 360)

    def resizeEvent(self, event):
        rect = self.rect()
        self._text_label.setGeometry(rect.adjusted(16, 16, -16, -16))
        self._placeholder.setGeometry(rect)
        super().resizeEvent(event)
        self.resized.emit(rect.width(), rect.height())

    # ---- QLabel-compatible API ---------------------------------------------
    def setImage(self, image):
        self._image = image
        self._pixmap = None
        if self._text_label.isVisible():
            self._text_label.hide()
        if self._placeholder.isVisible():
            self._placeholder.hide()
        self.update()

    def setPixmap(self, pixmap):
        self._pixmap = pixmap if pixmap is not None and not pixmap.isNull() else None
        self._image = None
        self._text_label.hide()
        self._placeholder.setVisible(self._pixmap is None)
        self.update()

    def setText(self, text):
        self._image = None
        self._pixmap = None
        self._text_label.setText(text)
        self._text_label.setVisible(bool(text))
        self._placeholder.setVisible(not text)
        self.update()

    def clear(self):
        self._image = None
        self._pixmap = None
        self._text_label.clear()
        self._text_label.hide()
        self._placeholder.show()
        self.update()

    def pixmap(self):
        """Like QLabel.pixmap(): None when nothing is shown."""
        if self._pixmap is not None:
            return self._pixmap
        if self._image is not None:
            return QPixmap.fromImage(self._image)
        return None

    def hasFrame(self):
        return self._image is not None or self._pixmap is not None

    def setAlignment(self, _alignment):
        """Content is always centred; kept for QLabel API compatibility."""

    # ---- painting ----------------------------------------------------------
    @staticmethod
    def _fit(src_size, bounds):
        scaled = src_size.scaled(bounds.size(), Qt.KeepAspectRatio)
        x = bounds.x() + (bounds.width() - scaled.width()) // 2
        y = bounds.y() + (bounds.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def paintEvent(self, _event):
        painter = QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, self._bg)

        if self._image is not None and not self._image.isNull():
            size = self._image.size()
            if size.width() <= rect.width() and size.height() <= rect.height():
                # Normal path: the display thread already scaled to fit.
                x = (rect.width() - size.width()) // 2
                y = (rect.height() - size.height()) // 2
                painter.drawImage(x, y, self._image)
            else:
                # Transient (window shrinking before the next scaled frame).
                painter.drawImage(self._fit(size, rect), self._image)
        elif self._pixmap is not None:
            # Static content (QR code): keep the edges crisp, leave a margin.
            bounds = rect.adjusted(12, 12, -12, -12)
            target = self._fit(self._pixmap.size(), bounds)
            if target.width() > self._pixmap.width():
                # Upscale by a whole factor so QR modules stay square.
                factor = max(1, min(bounds.width() // self._pixmap.width(),
                                    bounds.height() // self._pixmap.height()))
                target = self._fit(self._pixmap.size() * factor, bounds)
            elif target.width() < self._pixmap.width():
                painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawPixmap(target, self._pixmap)
        painter.end()
