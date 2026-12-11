"""
Heads-up display drawn on the desktop live preview, styled after the smart
glasses HUD (Android HudView.kt): bracket boxes with label chips, protocol /
action lower third with confidence bars, recent actions, CPR quality and a
LIVE chip. It also paints the screen shown while the video is disconnected
or stalled (paint_status).

VideoHud holds the state and paints it. Updates arrive from several threads
(ML client, GUI thread: protocol, CPR manikin, HUD mode); paint() runs in the
video display thread on each scaled frame, so the animations (box glide,
fades, change highlight) run at the video frame rate. All public methods are
thread-safe; painting works on a snapshot taken under the lock.

Sizing: laid out on a reference canvas ~480 units tall like the glasses, but
clamped to 0.8x-1.25x so text stays readable in a small video card and a big
one shows more video rather than bigger text.
"""

import threading
import time
from collections import deque

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath,
                         QPen, QRadialGradient)

from EMS_Vision import hud_text
from EMS_Vision.box_tracker import BoxTracker

MODES = ("full", "boxes", "off")

ACTION_STALE_S = 30.0   # the action dims if no confident action arrives for this long
CPR_TTL_S = 3.0         # the CPR panel hides when valid manikin data stops
CHANGE_ANIM_S = 0.45
HISTORY_SIZE = 4
HISTORY_MIN_WIDTH_PX = 800  # narrower video: recent actions would cover too much
RATE_TARGET = (100.0, 120.0)
DEPTH_TARGET_CM = (5.0, 6.0)

EDGE, TEXT_LEFT = 24.0, 40.0
FAMILIES = ("Ubuntu", "Noto Sans", "DejaVu Sans")
MONO_FAMILIES = ("Ubuntu Mono", "Noto Mono", "DejaVu Sans Mono")

ORANGE, CYAN, GREEN = QColor("#FF8A1E"), QColor("#7FE3FF"), QColor("#5CFF8A")
AMBER, WHITE, SOFT_WHITE = QColor("#FFC24A"), QColor("#FFFFFF"), QColor("#E6ECF2")
GREY, BLACK, PANEL = QColor("#A8B2BE"), QColor("#000000"), QColor("#0B0F14")
CLASS_COLORS = {
    "hands": QColor("#FFB347"), "dummy": CYAN, "bp monitor": QColor("#C9A7FF"),
    "defib pads": GREEN, "bvm": QColor("#FF8FB1"), "iv needle": QColor("#FFE066"),
}
FALLBACK_COLORS = [QColor("#8FD3FF"), QColor("#B8F27C"), QColor("#FFA8D9"), QColor("#FFD27F")]

# Status screen text per (kind, data source); None = any source.
STATUS_TEXT = {
    ("disconnected", "smartglass"): (
        "Smart glasses disconnected",
        "Reopen the streaming app on the glasses to reconnect.\nLive video comes back on its own."),
    ("disconnected", "simulator"): (
        "Simulator video stopped",
        "Waiting for the simulator stream.\nLive video comes back on its own."),
    ("disconnected", None): (
        "Video disconnected",
        "Waiting for the video stream.\nLive video comes back on its own."),
    ("stalled", "smartglass"): (
        "No video from the glasses",
        "Still connected, but no frames for a few seconds.\nCheck that the glasses app is streaming."),
    ("stalled", None): (
        "Video paused",
        "No new frames for a few seconds.\nWaiting for the stream to resume."),
}
STATUS_CHIP = {"disconnected": "Disconnected at", "stalled": "Last frame at"}


def _alpha(color, a):
    c = QColor(color)
    c.setAlphaF(max(0.0, min(1.0, c.alphaF() * a)))
    return c


def _ease(t):
    c = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - c) ** 3


def _class_color(label):
    key = label.strip().lower().replace("_", " ")
    color = CLASS_COLORS.get(key)
    if color is None:
        color = FALLBACK_COLORS[sum(map(ord, key)) % len(FALLBACK_COLORS)]
    return color


class _Field:
    __slots__ = ("text", "confidence", "updated_at", "changed_at", "source")

    def __init__(self, text, confidence, now, source=None):
        self.text, self.confidence = text, confidence
        self.updated_at = self.changed_at = now
        self.source = source  # who produced it, e.g. "cloud" (Claude) or "local"

    def merge(self, text, confidence, now, source=None):
        if text != self.text:
            self.text = text
            self.changed_at = now
        self.confidence = confidence
        self.updated_at = now
        self.source = source

    def copy(self):
        f = _Field(self.text, self.confidence, 0.0, self.source)
        f.updated_at, f.changed_at = self.updated_at, self.changed_at
        return f


class VideoHud:
    def __init__(self, mode="full"):
        self._lock = threading.Lock()
        self._mode = mode if mode in MODES else "full"
        self._tracker = BoxTracker()
        self._boxes_at = None
        self._protocol = None
        self._action = None
        self._history = deque(maxlen=HISTORY_SIZE)
        self._cpr = None
        self._cpr_at = 0.0
        self._source = None
        # Fonts are only touched by the painting thread.
        self._fonts = {}
        self._family = None
        self._mono_family = None

    # ---- state (any thread) -------------------------------------------
    @property
    def mode(self):
        return self._mode

    def set_mode(self, mode):
        if mode in MODES:
            self._mode = mode

    def set_source(self, source):
        """Data source key ('smartglass', 'simulator', 'local files'): picks the status text."""
        self._source = source

    def clear(self):
        """New session: forget everything shown."""
        with self._lock:
            self._tracker.clear()
            self._boxes_at = None
            self._protocol = None
            self._action = None
            self._history.clear()
            self._cpr = None

    def update_ml(self, result):
        """
        One video ML result: {"boxes": [(label, score, (x1, y1, x2, y2))]
        normalized, "boxes_at": time of the detection result, "action":
        this frame's raw action feedback ("label (0.62)", "Not confident", ""),
        "action_source": "cloud" when Claude produced it (shown on the HUD)}.
        Boxes are fed to the tracker only when a new detection result arrived.
        """
        now = time.monotonic()
        boxes_at = result.get("boxes_at")
        with self._lock:
            if boxes_at is not None and boxes_at != self._boxes_at:
                self._boxes_at = boxes_at
                self._tracker.update(result.get("boxes") or [], now)
        action = result.get("action")
        if action:
            self.update_action(action, result.get("action_source"))

    def update_action(self, raw, source=None):
        """
        Low-confidence actions ('Not confident') never replace the last one.
        'no_action' is shown as 'No action' but not added to the history.
        """
        text, confidence = hud_text.parse(raw)
        if hud_text.is_non_action(text):
            return
        name = hud_text.pretty_action(text)
        now = time.monotonic()
        with self._lock:
            if self._action is None:
                self._action = _Field(name, confidence, now, source)
            else:
                self._action.merge(name, confidence, now, source)
            if hud_text.is_no_action(text):
                return
            if not self._history or self._history[-1][1] != name:
                self._history.append((time.strftime("%H:%M"), name))

    def update_protocol(self, name, confidence=None):
        name = (name or "").strip()
        if not name:
            return
        if confidence is None:
            name, confidence = hud_text.parse(name)
        pretty = hud_text.pretty_protocol(name)
        now = time.monotonic()
        with self._lock:
            if self._protocol is None:
                self._protocol = _Field(pretty, confidence, now)
            else:
                self._protocol.merge(pretty, confidence, now)

    def update_cpr(self, rate_cpm=None, depth_cm=None, count=None):
        """Valid CPR only (the manikin's gate); the panel hides CPR_TTL_S after the last one."""
        with self._lock:
            self._cpr = (rate_cpm, depth_cm, count)
            self._cpr_at = time.monotonic()

    def clear_cpr(self):
        with self._lock:
            self._cpr = None

    # ---- painting (display thread) ------------------------------------
    def paint(self, painter, width, height):
        mode = self._mode
        if mode == "off" or width < 40 or height < 40:
            return
        now = time.monotonic()
        with self._lock:
            self._tracker.step(now)
            boxes = [(t.label, t.score, list(t.shown), t.alpha) for t in self._tracker.visible()]
            protocol = self._protocol.copy() if self._protocol else None
            action = self._action.copy() if self._action else None
            history = list(self._history)
            cpr = self._cpr if self._cpr is not None and now - self._cpr_at <= CPR_TTL_S else None

        u = min(1.25, max(0.8, height / 480.0))
        ref_w, ref_h = width / u, height / u
        painter.save()
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.TextAntialiasing, True)
            painter.scale(u, u)
            self._draw_boxes(painter, boxes, ref_w, ref_h)
            if mode == "full":
                if width >= HISTORY_MIN_WIDTH_PX:
                    self._draw_history(painter, history, ref_w)
                self._draw_feedback(painter, protocol, action, cpr is not None, ref_w, ref_h, now)
                self._draw_cpr(painter, cpr, ref_w, ref_h)
            else:
                self._draw_action_chip(painter, action, ref_h, now)
            self._draw_chip(painter, EDGE, 18, "LIVE", GREEN, time.strftime("%H:%M:%S"))
        finally:
            painter.restore()

    def paint_status(self, painter, width, height, kind, since):
        """
        Full-frame screen for a disconnected ('disconnected') or stalled
        ('stalled') video stream: icon, title, what to do, and since when.
        """
        text = STATUS_TEXT.get((kind, self._source)) or STATUS_TEXT.get((kind, None)) \
            or STATUS_TEXT[("disconnected", None)]
        title, detail = text
        u = min(1.25, max(0.8, height / 480.0))
        p = painter
        p.save()
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setRenderHint(QPainter.TextAntialiasing, True)
            bg = QRadialGradient(QPointF(width / 2, height * 0.42), max(width, height) * 0.7)
            bg.setColorAt(0.0, QColor("#1b232c"))
            bg.setColorAt(1.0, QColor("#0d1116"))
            p.fillRect(QRectF(0, 0, width, height), QBrush(bg))
            p.scale(u, u)
            ref_w, ref_h = width / u, height / u

            title_key, detail_key = (24, QFont.Bold), (15, QFont.Normal)
            chip_key = (13, QFont.Normal, 0.0, True)
            text_w = min(ref_w - 48, 520.0)
            detail_font, detail_fm = self._font(*detail_key)
            detail_rect = detail_fm.boundingRect(QRectF(0, 0, text_w, 1000),
                                                 int(Qt.AlignHCenter | Qt.TextWordWrap), detail)
            icon_r = 40.0
            block_h = icon_r * 2 + 26 + 30 + 10 + detail_rect.height() + 22 + 28
            top = max(12.0, (ref_h - block_h) / 2)
            cx = ref_w / 2

            # Icon: amber badge with a "Wi-Fi off" (disconnected) or pause (stalled) glyph.
            cy = top + icon_r
            p.setPen(QPen(_alpha(AMBER, 0.55), 2))
            p.setBrush(_alpha(AMBER, 0.10))
            p.drawEllipse(QPointF(cx, cy), icon_r, icon_r)
            if kind == "stalled":
                p.setPen(Qt.NoPen)
                p.setBrush(AMBER)
                for dx in (-9.0, 4.0):
                    p.drawRoundedRect(QRectF(cx + dx, cy - 13, 6, 26), 2.5, 2.5)
            else:
                self._wifi_off(p, cx, cy)

            # Title, what to do, since when.
            y = cy + icon_r + 26
            title_font, title_fm = self._font(*title_key)
            p.setFont(title_font)
            p.setPen(WHITE)
            p.drawText(QRectF(cx - text_w / 2, y, text_w, 30), Qt.AlignHCenter | Qt.AlignVCenter,
                       title_fm.elidedText(title, Qt.ElideRight, text_w))
            y += 30 + 10
            p.setFont(detail_font)
            p.setPen(GREY)
            p.drawText(QRectF(cx - text_w / 2, y, text_w, detail_rect.height() + 2),
                       Qt.AlignHCenter | Qt.TextWordWrap, detail)
            y += detail_rect.height() + 22

            chip = f"{STATUS_CHIP.get(kind, 'Since')} {time.strftime('%H:%M:%S', time.localtime(since))}"
            chip_w = self._font(*chip_key)[1].horizontalAdvance(chip) + 40
            rect = QRectF(cx - chip_w / 2, y, chip_w, 28)
            p.setPen(QPen(_alpha(AMBER, 0.45), 1.2))
            p.setBrush(_alpha(AMBER, 0.08))
            p.drawRoundedRect(rect, 14, 14)
            p.setPen(Qt.NoPen)
            p.setBrush(AMBER)
            p.drawEllipse(QPointF(rect.left() + 15, rect.center().y()), 4, 4)
            self._text(p, rect.left() + 26, rect.center().y(), chip, chip_key, SOFT_WHITE)
        finally:
            p.restore()

    @staticmethod
    def _wifi_off(p, cx, cy):
        """Wi-Fi symbol (three arcs and a dot) struck through, centred on (cx, cy)."""
        ox, oy = cx, cy + 11  # the arcs' common centre (the dot), so the glyph is centred
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(AMBER, 3.4, Qt.SolidLine, Qt.RoundCap))
        for r in (8.0, 15.0, 22.0):
            path = QPainterPath()
            rect = QRectF(ox - r, oy - r, 2 * r, 2 * r)
            path.arcMoveTo(rect, 45)
            path.arcTo(rect, 45, 90)
            p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(AMBER)
        p.drawEllipse(QPointF(ox, oy), 3.0, 3.0)
        # The strike: a gap in the badge colour under an amber line, so it reads over the arcs.
        a, b = QPointF(cx - 17, cy - 15), QPointF(cx + 17, cy + 15)
        p.setPen(QPen(QColor("#2e302d"), 8.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(a, b)
        p.setPen(QPen(AMBER, 3.4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(a, b)

    # ---- helpers --------------------------------------------------------
    def _font(self, px, weight=QFont.Normal, spacing_em=0.0, mono=False):
        key = (px, weight, spacing_em, mono)
        cached = self._fonts.get(key)
        if cached is None:
            if self._family is None:
                from PyQt5.QtGui import QFontDatabase
                available = set(QFontDatabase().families())
                self._family = next((f for f in FAMILIES if f in available), "Sans Serif")
                self._mono_family = next((f for f in MONO_FAMILIES if f in available), "Monospace")
            font = QFont(self._mono_family if mono else self._family)
            font.setPixelSize(max(1, int(round(px))))
            font.setWeight(weight)
            if spacing_em:
                font.setLetterSpacing(QFont.AbsoluteSpacing, spacing_em * px)
            cached = (font, QFontMetricsF(font))
            self._fonts[key] = cached
        return cached

    def _text(self, p, x, center_y, text, font_key, color, align_right=False):
        font, fm = self._font(*font_key)
        p.setFont(font)
        p.setPen(color)
        width = fm.horizontalAdvance(text)
        if align_right:
            x -= width
        p.drawText(QPointF(x, center_y + (fm.ascent() - fm.descent()) / 2.0), text)
        return width

    @staticmethod
    def _scrim(p, rect, from_left, strength):
        """Dark gradient behind text, fading out toward the video (as on the glasses)."""
        g = QLinearGradient(rect.topLeft(), rect.topRight()) if from_left \
            else QLinearGradient(rect.topRight(), rect.topLeft())
        g.setColorAt(0.0, _alpha(BLACK, strength))
        g.setColorAt(1.0, _alpha(BLACK, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(g))
        p.drawRect(rect)

    @staticmethod
    def _card(p, rect):
        """Solid translucent panel: readable over any background."""
        p.setPen(QPen(_alpha(WHITE, 0.10), 1.0))
        p.setBrush(_alpha(PANEL, 0.62))
        p.drawRoundedRect(rect, 10, 10)

    def _draw_chip(self, p, x, y, label, color, suffix=""):
        bold = (17, QFont.Bold)
        mono = (15, QFont.Normal, 0.0, True)
        w = self._font(*bold)[1].horizontalAdvance(label) + 36
        if suffix:
            w += self._font(*mono)[1].horizontalAdvance(suffix) + 10
        p.setBrush(_alpha(BLACK, 0.5))
        p.setPen(QPen(color, 2))
        p.drawRoundedRect(QRectF(x, y, w, 32), 16, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawEllipse(QPointF(x + 17, y + 16), 5, 5)
        tw = self._text(p, x + 28, y + 16, label, bold, color)
        if suffix:
            self._text(p, x + 38 + tw, y + 16, suffix, mono, SOFT_WHITE)

    def _confidence(self, p, x, y, value, color, a):
        lit = int(round(value * 5))
        p.setPen(Qt.NoPen)
        for i in range(5):
            p.setBrush(_alpha(color, a * (1.0 if i < lit else 0.25)))
            p.drawRoundedRect(QRectF(x + i * 14, y, 10, 6), 2, 2)

    # ---- elements ---------------------------------------------------------
    def _draw_boxes(self, p, boxes, ref_w, ref_h):
        label_font = (14, QFont.Bold)
        for label, score, shown, a in boxes:
            x1 = max(0.0, min(1.0, shown[0])) * ref_w
            y1 = max(0.0, min(1.0, shown[1])) * ref_h
            x2 = max(0.0, min(1.0, shown[2])) * ref_w
            y2 = max(0.0, min(1.0, shown[3])) * ref_h
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            color = _class_color(label)
            # Corner brackets instead of a full rectangle: marks the object
            # without caging it, so large boxes (the manikin) don't clutter.
            ln = max(10.0, min(28.0, 0.22 * min(x2 - x1, y2 - y1)))
            segs = ((x1, y1, x1 + ln, y1), (x1, y1, x1, y1 + ln), (x2, y1, x2 - ln, y1), (x2, y1, x2, y1 + ln),
                    (x1, y2, x1 + ln, y2), (x1, y2, x1, y2 - ln), (x2, y2, x2 - ln, y2), (x2, y2, x2, y2 - ln))
            for pen in (QPen(_alpha(BLACK, 0.35 * a), 6, Qt.SolidLine, Qt.RoundCap),
                        QPen(_alpha(color, a), 3, Qt.SolidLine, Qt.RoundCap)):
                p.setPen(pen)
                for sx, sy, ex, ey in segs:
                    p.drawLine(QPointF(sx, sy), QPointF(ex, ey))

            name = hud_text.pretty_object(label)
            percent = max(0, min(100, int(round(score * 100))))
            text = f"{name}  {percent}%" if name else f"{percent}%"
            lw, lh = self._font(*label_font)[1].horizontalAdvance(text) + 18, 22.0
            left = max(4.0, min(x1, ref_w - lw - 4))
            # Above the box; inside it when the box touches the top edge.
            top = y1 - lh - 4 if y1 - lh - 4 >= 2 else y1 + 4
            p.setBrush(_alpha(BLACK, 0.55 * a))
            p.setPen(QPen(_alpha(color, a), 1.5))
            p.drawRoundedRect(QRectF(left, top, lw, lh), lh / 2, lh / 2)
            self._text(p, left + 9, top + lh / 2, text, label_font, _alpha(color, a))

    def _draw_history(self, p, history, ref_w):
        if not history:
            return
        w, row_h, n = 250.0, 26.0, len(history)
        x, y = ref_w - 16 - w, 22.0
        self._card(p, QRectF(x - 26, y - 12, w + 30, 42 + row_h * n))
        self._text(p, x, y + 9, "RECENT ACTIONS", (13, QFont.Bold, 0.15), GREY)
        for i, (clock, name) in enumerate(history):
            newest = i == n - 1
            # Older lines fade; the newest is bright and marked.
            a = 1.0 if newest else 0.35 + 0.5 * i / max(1, n - 2)
            cy = y + 26 + i * row_h + 12
            self._text(p, x, cy, clock, (15, QFont.Normal, 0.0, True), _alpha(GREY, a))
            key = (17, QFont.Bold if newest else QFont.Normal)
            shown = self._font(*key)[1].elidedText(name, Qt.ElideRight, w - 60)
            self._text(p, x + 60, cy, shown, key, _alpha(WHITE, a))
            if newest:
                p.setPen(Qt.NoPen)
                p.setBrush(ORANGE)
                p.drawEllipse(QPointF(x - 12, cy), 4, 4)

    def _draw_feedback(self, p, protocol, action, cpr_shown, ref_w, ref_h, now):
        # Bottom-up: the protocol is the main line, the current action sits above it.
        sections = []
        if protocol is not None:
            sections.append(dict(label="PROTOCOL", color=CYAN, field=protocol, max=38, min=26,
                                 text_color=WHITE, weight=QFont.Bold, a=1.0))
        if action is not None:
            stale = now - action.updated_at > ACTION_STALE_S
            sections.append(dict(label="ACTION · CLAUDE" if action.source == "cloud" else "ACTION",
                                 color=ORANGE, field=action, max=28, min=20,
                                 text_color=SOFT_WHITE, weight=QFont.DemiBold, a=0.45 if stale else 1.0))
        if not sections:
            return
        max_w = min(ref_w - (310 if cpr_shown else 40) - TEXT_LEFT, 600)
        if max_w < 60:
            return
        label_key = (14, QFont.Bold, 0.14)
        baseline = ref_h - 24
        for i, s in enumerate(sections):
            text = s["field"].text
            full = self._font(s["max"], s["weight"])[1].horizontalAdvance(text)
            size = s["max"] if full <= max_w else max(s["min"], s["max"] * max_w / full)
            s["key"] = (int(round(size)), s["weight"])
            s["size"] = size
            s["shown"] = self._font(*s["key"])[1].elidedText(text, Qt.ElideRight, max_w)
            s["tb"] = baseline
            s["lb"] = baseline - size * 0.95 - 6
            nxt = sections[i + 1]["max"] if i + 1 < len(sections) else 0
            baseline = s["lb"] - 13 - 14 - 0.22 * nxt
        top = sections[-1]["lb"] - 30
        self._scrim(p, QRectF(0, top, TEXT_LEFT + max_w + 80, ref_h - top), True, 0.6)

        for s in sections:
            field = s["field"]
            t = _ease((now - field.changed_at) / CHANGE_ANIM_S)
            a = s["a"]
            text_a = a * (0.25 + 0.75 * t)
            slide = (1.0 - t) * 10.0
            bar_top, bar_bottom = s["lb"] - 12, s["tb"] + 4
            p.setPen(Qt.NoPen)
            if t < 1.0:  # the accent bar glows briefly when the value changes
                p.setBrush(_alpha(s["color"], 0.45 * (1.0 - t)))
                p.drawRoundedRect(QRectF(EDGE - 3, bar_top - 2, 11, bar_bottom - bar_top + 4), 4, 4)
            p.setBrush(_alpha(s["color"], a))
            p.drawRoundedRect(QRectF(EDGE, bar_top, 5, bar_bottom - bar_top), 2.5, 2.5)

            font, fm = self._font(*label_key)
            p.setFont(font)
            p.setPen(_alpha(s["color"], a))
            p.drawText(QPointF(TEXT_LEFT, s["lb"]), s["label"])
            if field.confidence is not None:
                self._confidence(p, TEXT_LEFT + fm.horizontalAdvance(s["label"]) + 12, s["lb"] - 8,
                                 field.confidence, s["color"], a)
            p.setFont(self._font(*s["key"])[0])
            p.setPen(_alpha(s["text_color"], text_a))
            p.drawText(QPointF(TEXT_LEFT + slide, s["tb"]), s["shown"])

    def _draw_cpr(self, p, cpr, ref_w, ref_h):
        if cpr is None:
            return
        rate, depth, count = cpr
        rows = []
        if rate is not None:
            if rate < RATE_TARGET[0]:
                hint, color = "▲ FASTER", AMBER
            elif rate > RATE_TARGET[1]:
                hint, color = "▼ SLOWER", AMBER
            else:
                hint, color = "✓ GOOD", GREEN
            rows.append(("RATE", f"{rate:.0f}", "/min", hint, color))
        if depth is not None:
            if depth < DEPTH_TARGET_CM[0]:
                hint, color = "▲ HARDER", AMBER
            elif depth > DEPTH_TARGET_CM[1]:
                hint, color = "▼ SOFTER", AMBER
            else:
                hint, color = "✓ GOOD", GREEN
            rows.append(("DEPTH", f"{depth:.1f}", "cm", hint, color))
        if not rows:
            return
        w, row_h = 260.0, 40.0
        right = ref_w - 16
        left = right - w
        bottom = ref_h - 16
        top = bottom - row_h * len(rows) - 22
        self._scrim(p, QRectF(left - 40, top - 12, ref_w - left + 40, bottom - top + 18), False, 0.55)
        self._text(p, left, top + 7, "CPR QUALITY", (13, QFont.Bold, 0.15), ORANGE)
        if count:
            self._text(p, right, top + 7, f"{count} compressions", (13, QFont.Normal), GREY, True)
        value_font, value_fm = self._font(32, QFont.Bold)
        unit_font = self._font(15)[0]
        for i, (label, value, unit, hint, color) in enumerate(rows):
            base = top + 22 + row_h * (i + 1) - 8
            self._text(p, left, base - 11, label, (13, QFont.Bold, 0.12), GREY)
            p.setFont(value_font)
            p.setPen(color)
            p.drawText(QPointF(left + 64, base), value)
            p.setFont(unit_font)
            p.setPen(GREY)
            p.drawText(QPointF(left + 64 + value_fm.horizontalAdvance(value) + 5, base), unit)
            self._text(p, right, base - 11, hint, (14, QFont.Bold, 0.08), color, True)

    def _draw_action_chip(self, p, action, ref_h, now):
        """'Boxes' mode: only the current action, bottom left."""
        if action is None:
            return
        a = 0.45 if now - action.updated_at > ACTION_STALE_S else 1.0
        label_key, text_key = (12, QFont.Bold, 0.14), (17, QFont.DemiBold)
        w = (self._font(*label_key)[1].horizontalAdvance("ACTION")
             + self._font(*text_key)[1].horizontalAdvance(action.text) + 44)
        rect = QRectF(EDGE - 8, ref_h - 18 - 34, w, 34)
        p.setPen(QPen(_alpha(WHITE, 0.10), 1))
        p.setBrush(_alpha(PANEL, 0.62))
        p.drawRoundedRect(rect, 17, 17)
        x = rect.left() + 14
        x += self._text(p, x, rect.center().y(), "ACTION", label_key, _alpha(ORANGE, a)) + 12
        self._text(p, x, rect.center().y(), action.text, text_key, _alpha(SOFT_WHITE, a))
