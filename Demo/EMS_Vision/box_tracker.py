"""
Steadies detection boxes between DETR results (~10 Hz) for the live preview.

Port of the smart glasses app's BoxTracker.kt (same rules, same tuning), so
the desktop preview and the glasses show the same boxes.

Raw detections flicker (a box shows for one result, vanishes, comes back)
and jump a few pixels every update. Each box is matched to the box of the
same label it overlaps most in the previous result, and:
 - a box is shown only after `confirm_hits` results in a row (one-off and
   sporadic false detections never appear),
 - a shown box survives up to `max_misses` results without a match, fading
   out (short dropouts don't make it blink),
 - its position is smoothed (`smoothing` = weight of each new result) and the
   drawn box glides to it at display frame rate instead of jumping.

Tuned on real DETR output of a CPR scenario: box appear/vanish events dropped
from 187 to 45 over 26 s and frame-to-frame jitter from ~26 px to ~6 px (at
854 px wide), for ~0.1 s extra delay before a new box appears.

Plain Python, no Qt; coordinates normalized to the frame; times in seconds.
Not thread-safe: the caller serializes update() / step() / visible().
"""

import math


class Track:
    __slots__ = ("id", "label", "target", "shown", "score", "hits", "misses",
                 "confirmed", "confirmed_at", "last_seen_at", "alpha")

    def __init__(self, track_id, label):
        self.id = track_id
        self.label = label
        self.target = [0.0, 0.0, 0.0, 0.0]  # smoothed measurement x1, y1, x2, y2
        self.shown = [0.0, 0.0, 0.0, 0.0]   # drawn position, gliding toward target
        self.score = 0.0
        self.hits = 0
        self.misses = 0
        self.confirmed = False
        self.confirmed_at = 0.0
        self.last_seen_at = 0.0
        self.alpha = 0.0  # 0..1: fades in when first shown and out while unmatched


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


class BoxTracker:
    def __init__(self, confirm_hits=2, max_misses=3, smoothing=0.5, match_iou=0.3,
                 merge_iou=0.6, glide_s=0.070, fade_in_s=0.150, ttl_s=1.5):
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.smoothing = smoothing
        self.match_iou = match_iou
        # Two shown boxes of one label overlapping more than this are one object.
        self.merge_iou = merge_iou
        self.glide_s = glide_s
        self.fade_in_s = fade_in_s
        # Drop everything if no update arrives for this long (stream stopped).
        self.ttl_s = ttl_s
        self.tracks = []
        self._next_id = 0
        self._last_step_at = None
        self._last_update_at = 0.0

    def clear(self):
        self.tracks = []

    def update(self, measurements, now):
        """Feed one detection result: [(label, score, (x1, y1, x2, y2)), ...]."""
        self._last_update_at = now
        valid = [m for m in measurements if m[2][2] > m[2][0] and m[2][3] > m[2][1]]

        # Greedy matching per label, best overlap first.
        pairs = []
        for ti, t in enumerate(self.tracks):
            for mi, (label, _score, box) in enumerate(valid):
                if t.label != label:
                    continue
                v = iou(t.target, box)
                if v >= self.match_iou:
                    pairs.append((v, ti, mi))
        pairs.sort(key=lambda p: p[0], reverse=True)
        matched_tracks, matched_meas = set(), set()
        a = self.smoothing
        for _v, ti, mi in pairs:
            if ti in matched_tracks or mi in matched_meas:
                continue
            matched_tracks.add(ti)
            matched_meas.add(mi)
            t = self.tracks[ti]
            _label, score, box = valid[mi]
            t.target = [a * n + (1 - a) * o for n, o in zip(box, t.target)]
            t.score = 0.3 * score + 0.7 * t.score
            t.hits += 1
            t.misses = 0
            t.last_seen_at = now
            if not t.confirmed and t.hits >= self.confirm_hits:
                t.confirmed = True
                t.confirmed_at = now
        for ti, t in enumerate(self.tracks):
            if ti not in matched_tracks:
                t.misses += 1
        for mi, (label, score, box) in enumerate(valid):
            if mi in matched_meas:
                continue
            t = Track(self._next_id, label)
            self._next_id += 1
            t.target = list(box)
            t.shown = list(box)
            t.score = score
            t.hits = 1
            t.last_seen_at = now
            if self.confirm_hits <= 1:
                t.confirmed = True
                t.confirmed_at = now
            self.tracks.append(t)
        # Unconfirmed boxes must be matched in consecutive results; confirmed
        # ones may coast through up to max_misses gaps.
        self.tracks = [t for t in self.tracks
                       if not (t.misses > self.max_misses or (not t.confirmed and t.misses > 0))]
        self._merge_overlapping()

    def step(self, now):
        """Advance gliding and fading to `now`; True while anything still moves."""
        if now - self._last_update_at > self.ttl_s:
            self.tracks = []
        if self._last_step_at is None:
            dt = 0.016
        else:
            dt = min(0.1, max(0.0, now - self._last_step_at))
        self._last_step_at = now
        k = 1.0 - math.exp(-dt / self.glide_s)
        moving = False
        for t in self.tracks:
            if not t.confirmed:
                continue
            for i in range(4):
                d = t.target[i] - t.shown[i]
                if abs(d) > 0.0005:
                    t.shown[i] += d * k
                    moving = True
                else:
                    t.shown[i] = t.target[i]
            fade_in = min(1.0, (now - t.confirmed_at) / self.fade_in_s)
            if fade_in < 1.0:
                moving = True
            miss_fade = 1.0 - t.misses / (self.max_misses + 1)
            t.alpha = fade_in * miss_fade
        return moving

    def visible(self):
        """Tracks to draw (confirmed ones), after step()."""
        return [t for t in self.tracks if t.confirmed and t.alpha > 0.0]

    def _merge_overlapping(self):
        shown = [t for t in self.tracks if t.confirmed]
        drop = set()
        for i in range(len(shown)):
            for j in range(i + 1, len(shown)):
                a, b = shown[i], shown[j]
                if a.label != b.label or a.id in drop or b.id in drop:
                    continue
                # Keep the longer-lived one: it is the steadier of the two.
                if iou(a.target, b.target) > self.merge_iou:
                    drop.add(b.id if a.hits >= b.hits else a.id)
        if drop:
            self.tracks = [t for t in self.tracks if t.id not in drop]
