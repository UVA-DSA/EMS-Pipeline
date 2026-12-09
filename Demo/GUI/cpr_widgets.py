"""
Widgets for the CPR manikin card: a scrolling depth waveform and metric tiles.

The waveform paints itself (no plotting library) and only repaints on a
timer while live, so it costs next to nothing when the manikin is off.
"""

import time
from collections import deque

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from GUI import theme

DEPTH_TARGET_MM = (50.0, 60.0)  # same as EMS_CPR.cpr_session.DEPTH_TARGET_MM
RATE_TARGET_CPM = (100.0, 120.0)

GOOD = QColor(theme.SUCCESS)
WARN = QColor("#c27a0e")


class CprWaveformView(QWidget):
    """Compression depth over the last WINDOW_S seconds; deeper is lower."""

    WINDOW_S = 8.0
    MAX_DEPTH_MM = 80.0
    # Samples are stamped on the device clock mapped to host time, a little
    # behind wall time; keep the right edge just behind "now" so the line
    # ends at the edge instead of short of it.
    DISPLAY_LAG_S = 0.12
    FPS = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._samples = deque()   # (t, depth_mm or None)
        self._peaks = deque()     # (t, depth_mm)
        self._message = ""
        self._disconnected = False  # idle: show a "Disconnected" sign instead of a message
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / self.FPS))
        self._timer.timeout.connect(self.update)
        self._frozen_right = None

    # ---- data ---------------------------------------------------------
    def set_live(self, live):
        if live and not self._timer.isActive():
            self._frozen_right = None
            self._timer.start()
        elif not live and self._timer.isActive():
            self._timer.stop()
            self._frozen_right = time.time() - self.DISPLAY_LAG_S
            self.update()

    def add_samples(self, samples):
        self._samples.extend(samples)
        self._trim()

    def add_peaks(self, peaks):
        self._peaks.extend(peaks)
        self._trim()

    def set_message(self, text):
        if text != self._message or self._disconnected:
            self._message = text
            self._disconnected = False
            self.update()

    def set_disconnected(self):
        """Not connected: plain icon and "Disconnected" (nothing that looks clickable)."""
        if not self._disconnected:
            self._disconnected = True
            self._message = ""
            self.update()

    def clear(self):
        self._samples.clear()
        self._peaks.clear()
        self._message = ""
        self.update()

    def _trim(self):
        cutoff = time.time() - self.WINDOW_S - 2.0
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        while self._peaks and self._peaks[0][0] < cutoff:
            self._peaks.popleft()

    # ---- painting -----------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(QColor("#fbfcfd"))
        painter.drawRoundedRect(rect, 8, 8)

        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1.5))
        painter.setFont(small)
        axis_w = painter.fontMetrics().horizontalAdvance("8 cm") + 10
        plot = rect.adjusted(axis_w, 8, -10, -8)
        if plot.width() < 20 or plot.height() < 20:
            painter.end()
            return

        def y_of(depth):
            return plot.top() + min(max(depth, 0.0), self.MAX_DEPTH_MM) / self.MAX_DEPTH_MM * plot.height()

        # Target band and grid.
        band = QRectF(plot.left(), y_of(DEPTH_TARGET_MM[0]), plot.width(),
                      y_of(DEPTH_TARGET_MM[1]) - y_of(DEPTH_TARGET_MM[0]))
        painter.fillRect(band, QColor(31, 138, 76, 34))
        muted = QColor(theme.TEXT_MUTED)
        for depth in range(0, int(self.MAX_DEPTH_MM) + 1, 20):
            y = y_of(depth)
            painter.setPen(QPen(QColor(theme.BORDER), 1, Qt.SolidLine if depth == 0 else Qt.DotLine))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(muted)
            painter.drawText(QRectF(rect.left(), y - 8, axis_w - 6, 16),
                             Qt.AlignRight | Qt.AlignVCenter, f"{depth // 10} cm")

        right_t = self._frozen_right if self._frozen_right is not None else time.time() - self.DISPLAY_LAG_S
        left_t = right_t - self.WINDOW_S

        def x_of(t):
            return plot.left() + (t - left_t) / self.WINDOW_S * plot.width()

        # Depth trace; None samples (sensor errors) and gaps break the line.
        path = QPainterPath()
        pen_down = False
        last_t = None
        for t, depth in self._samples:
            if t < left_t - 0.1 or t > right_t + 0.1:
                pen_down = False
                continue
            if depth is None or (last_t is not None and t - last_t > 0.25):
                pen_down = False
            if depth is None:
                last_t = t
                continue
            point = QPointF(x_of(t), y_of(depth))
            if pen_down:
                path.lineTo(point)
            else:
                path.moveTo(point)
                pen_down = True
            last_t = t
        painter.save()
        painter.setClipRect(plot.adjusted(-2, -2, 2, 2))
        painter.setPen(QPen(QColor(theme.ACCENT), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

        # Compression markers at the deepest point of each one.
        painter.setPen(Qt.NoPen)
        for t, depth in self._peaks:
            if left_t <= t <= right_t:
                in_target = DEPTH_TARGET_MM[0] <= depth <= DEPTH_TARGET_MM[1]
                painter.setBrush(GOOD if in_target else WARN)
                painter.drawEllipse(QPointF(x_of(t), y_of(depth)), 3.5, 3.5)
        painter.restore()

        if self._disconnected:
            self._paint_disconnected(painter, rect, plot)
        elif self._message:
            font = QFont(self.font())
            font.setWeight(QFont.DemiBold)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            text_w = min(plot.width() - 20, metrics.horizontalAdvance(self._message) + 28)
            box = QRectF(plot.center().x() - text_w / 2, plot.center().y() - 16, text_w, 32)
            painter.setPen(QPen(QColor(theme.BORDER), 1))
            painter.setBrush(QColor(255, 255, 255, 235))
            painter.drawRoundedRect(box, 8, 8)
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(box.adjusted(10, 0, -10, 0), Qt.AlignCenter,
                             metrics.elidedText(self._message, Qt.ElideRight, int(box.width() - 20)))
        painter.end()

    def _paint_disconnected(self, painter, rect, plot):
        """Fade the empty plot; centre a broken-link icon above "Disconnected"."""
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(251, 252, 253, 190))
        painter.drawRoundedRect(rect, 8, 8)

        muted = QColor(theme.TEXT_MUTED)
        font = QFont(self.font())
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        text_h = painter.fontMetrics().height()
        icon = max(16.0, min(28.0, plot.height() - text_h - 14))
        gap = 6
        top = plot.center().y() - (icon + gap + text_h) / 2
        cx, cy = plot.center().x(), top + icon / 2

        # Broken link: two chain halves pulled apart on a diagonal, struck through.
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(-45)
        pen = QPen(muted, max(1.6, icon * 0.09), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        link_w, link_h = icon * 0.46, icon * 0.34
        for x in (-icon * 0.56, icon * 0.10):
            painter.drawRoundedRect(QRectF(x, -link_h / 2, link_w, link_h), link_h / 2, link_h / 2)
        painter.restore()
        half = icon * 0.48
        painter.setPen(QPen(QColor("#fbfcfd"), pen.widthF() * 2.6, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(cx - half, cy - half), QPointF(cx + half, cy + half))
        painter.setPen(pen)
        painter.drawLine(QPointF(cx - half, cy - half), QPointF(cx + half, cy + half))

        painter.setPen(muted)
        painter.drawText(QRectF(plot.left(), top + icon + gap, plot.width(), text_h),
                         Qt.AlignCenter, "Disconnected")


class CprMetricTile(QFrame):
    """Label, big value with unit, and a one-line hint. States: idle, good, warn."""

    def __init__(self, title, unit="", parent=None):
        super().__init__(parent)
        self.setObjectName("CprTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 7)
        layout.setSpacing(0)
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("CprTileTitle")
        layout.addWidget(self.title_label)
        value_row = QHBoxLayout()
        value_row.setSpacing(4)
        self.value_label = QLabel("–")
        self.value_label.setObjectName("CprTileValue")
        value_row.addWidget(self.value_label, 0, Qt.AlignBottom)
        self.unit_label = QLabel(unit)
        self.unit_label.setObjectName("CprTileUnit")
        value_row.addWidget(self.unit_label, 0, Qt.AlignBottom)
        value_row.addStretch(1)
        layout.addLayout(value_row)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("CprTileHint")
        layout.addWidget(self.hint_label)
        self._state = None
        self.set_value("–", "", "idle")

    def set_value(self, value, hint, state):
        if self.value_label.text() != value:
            self.value_label.setText(value)
        if self.hint_label.text() != hint:
            self.hint_label.setText(hint)
        if state != self._state:
            self._state = state
            for widget in (self, self.value_label, self.hint_label):
                widget.setProperty("state", state)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
