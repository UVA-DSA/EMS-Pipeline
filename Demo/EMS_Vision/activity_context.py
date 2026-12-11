"""
Context correction for activity recognition, using DETR object detections.

The activity model has many false positives (little data, long tail). DETR is
more reliable, so recent detections veto activity predictions that the video
does not support. Tuned on a recorded demo run (ems_recordings/20261209_125136):

  - Chest compressions need a LARGE hand box (>= BIG_HAND_AREA of the frame):
    interlocked hands on the chest fill the ego view. Pulse checks, placing
    pads and pressing AED buttons show small hands, and were the bulk of the
    false "chest_compressions" (31 of 52 wrong predictions in that run).
  - DETR labels the BVM "bp monitor" (0.94-1.00 while ventilating) and rarely
    "bvm"; it also calls the computer mouse "bp monitor", but with a small box.
    So BVM = "bvm" or a "bp monitor" box >= BVM_MIN_AREA of the frame.

A cue's evidence is the fraction of DETR results in the last EVIDENCE_WINDOW_S
seconds that contain it (the activity label describes the last second). An
action whose cue is below its threshold is vetoed: it keeps `absent` of its
probability and the rest moves to no_action, i.e. "the model thinks X but the
video doesn't show it" is displayed as "No action". (Renormalising instead
can't overturn a confident model: 0.9 x 0.3 still beats classes at 0.01.)
If an action's cue IS seen (BVM in view, pads newly in view) and the model gives
it some probability, the vetoed probability goes to that action instead; e.g.
"compressions" while sticking pads on, with no compression hands, becomes
attach_defib_pads. Retuned on a second run (ems_recordings/20261210_090510).

If DETR produced too few results in the window (not running, server down),
nothing is corrected. Needs the server's full class distribution
(activity["probs"]); without it predictions pass through unchanged.
Pure Python, no dependencies.

OFF by default (enable with EMS_ACTIVITY_CONTEXT=1). It was tuned for the
GoPro-trained cardiac_v2 heads, where it lifted the 11 labelled demo runs from
49% to 55% of seconds correct. The fine-tuned heads (:cardiac_v2_ft, default)
score 86% raw and every rule lowers that (pads alone -> 81%; compressions -1 s,
ventilate -5 s, place_bvm -5 s of 969). Re-check on new recordings with
replay_recording.py, which always applies the rules offline.
"""
import os
import time
from collections import deque

ENABLED = os.environ.get("EMS_ACTIVITY_CONTEXT", "0") == "1"

EVIDENCE_WINDOW_S = 1.5
MIN_DETR_RESULTS = 5         # DETR results needed in the window to judge (10 Hz -> ~15)
BIG_HAND_AREA = 0.10         # hand box area / frame area counted as "compression hands"
BVM_MIN_AREA = 0.08          # "bp monitor" box this large is the BVM (the mouse is smaller)
# Pads "newly appeared": first seen within this long, after being unseen for ABSENCE_RESET_S.
ONSET_WINDOW_S = 15.0
ABSENCE_RESET_S = 30.0
HISTORY_S = 5.0              # detection history kept (>= EVIDENCE_WINDOW_S)
LOG_MIN_PROB = 0.05          # only report rules that touched classes at least this likely
NO_ACTION = "no_action"

BIG_HANDS, BVM, PADS = "big_hands", "bvm", "pads"
# cue -> minimum fraction of recent DETR results containing it to count as "seen"
CUE_MIN_FRACTION = {BIG_HANDS: 0.25, BVM: 0.3, PADS: 0.15}

# action -> {"cue",
#   "absent": share of probability kept when the cue is not seen (the rest is "vetoed"),
#   "receive": when the cue IS seen and the model gives the action at least this
#              probability, the action receives vetoed probability instead of no_action,
#   "onset": the action only receives (and gets this boost) while its cue newly appeared}
# Actions not listed are left alone.
RULES = {
    "chest_compressions": {"cue": BIG_HANDS, "absent": 0.3},
    # receive >= 0.05: a big "bp monitor" box is sometimes another object (seen while
    # walking past the desk); the model's own ventilate/place_bvm probability is the check.
    "ventilate_patient": {"cue": BVM, "absent": 0.3, "receive": 0.05},
    "place_bvm": {"cue": BVM, "absent": 0.3, "receive": 0.05},
    # The model gives attach_defib_pads only 1-8% while pads go on (it says compressions),
    # so pads newly in view is enough to receive.
    "attach_defib_pads": {"cue": PADS, "absent": 0.2, "receive": 0.0, "onset": 2.0},
}
RECEIVE_FLOOR = 0.01         # receivers share vetoed probability in proportion to max(p, this)


def _label_key(label):
    return " ".join(str(label or "").strip().lower().replace("_", " ").split())


def _area_fraction(det, frame_area):
    box = det.get("box_xyxy")
    if not frame_area or not isinstance(box, (list, tuple)) or len(box) != 4:
        return 0.0
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / frame_area


def frame_cues(detections, frame_shape):
    """Cues present in one DETR result. frame_shape = (height, width, ...) of the sent frame."""
    frame_area = frame_shape[0] * frame_shape[1] if frame_shape is not None and len(frame_shape) >= 2 else 0
    cues = set()
    for det in detections or []:
        label = _label_key(det.get("label"))
        if label == "hands" and _area_fraction(det, frame_area) >= BIG_HAND_AREA:
            cues.add(BIG_HANDS)
        elif label == "bvm" or (label == "bp monitor" and _area_fraction(det, frame_area) >= BVM_MIN_AREA):
            cues.add(BVM)
        elif label == "defib pads":
            cues.add(PADS)
    return frozenset(cues)


class ActivityContext:
    def __init__(self, enabled=ENABLED):
        self.enabled = enabled
        self._history = deque()          # (t, frozenset of cues in that DETR result)
        self._pads_first_seen = None     # start of the current "pads in view" episode
        self._pads_last_seen = None
        self._cache_key = None
        self._cache_value = None

    def reset(self):
        self.__init__(enabled=self.enabled)

    # ---- evidence -------------------------------------------------------
    def add_detections(self, detections, frame_shape, t=None):
        """One DETR result (already thresholded/deduped) for a frame of frame_shape."""
        t = time.monotonic() if t is None else t
        cues = frame_cues(detections, frame_shape)
        self._history.append((t, cues))
        while self._history and t - self._history[0][0] > HISTORY_S:
            self._history.popleft()
        if PADS in cues:
            if self._pads_last_seen is None or t - self._pads_last_seen > ABSENCE_RESET_S:
                self._pads_first_seen = t
            self._pads_last_seen = t

    def add_detr_failure(self, t=None):
        """DETR request failed: drop the history so stale evidence is not used."""
        self._history.clear()

    def evidence(self, t=None):
        """{cue: fraction of recent DETR results with it, "pads_onset": bool}, or None if too few results."""
        t = time.monotonic() if t is None else t
        recent = [cues for ts, cues in self._history if t - ts <= EVIDENCE_WINDOW_S]
        if len(recent) < MIN_DETR_RESULTS:
            return None
        ev = {cue: round(sum(cue in c for c in recent) / len(recent), 2) for cue in CUE_MIN_FRACTION}
        ev["pads_onset"] = bool(
            self.seen(ev, PADS) and self._pads_first_seen is not None
            and t - self._pads_first_seen <= ONSET_WINDOW_S
        )
        return ev

    @staticmethod
    def seen(ev, cue):
        return ev.get(cue, 1.0) >= CUE_MIN_FRACTION.get(cue, 0.0)

    # ---- correction -----------------------------------------------------
    def correct(self, activity, t=None):
        """
        Activity dict from the server -> corrected copy (label/score/class_id
        replaced) with "raw_label", "raw_score", "context" (rules applied) and
        "evidence". Returned unchanged if disabled, no "probs", or no evidence.
        The server repeats a prediction on the frames between predictions; the
        correction is computed once per prediction so the label doesn't flicker
        as detections change within the second.
        """
        if not self.enabled or not isinstance(activity, dict):
            return activity
        probs = activity.get("probs")
        if not isinstance(probs, dict) or not probs:
            return activity

        key = tuple(sorted(probs.items()))
        if key == self._cache_key:
            return self._cache_value

        ev = self.evidence(t)
        if ev is None:
            # No DETR context: pass through, and retry on the next frame of this prediction.
            return activity

        corrected = {k: float(v) for k, v in probs.items()}
        applied = []
        vetoed = 0.0
        receivers = []
        for label, rule in RULES.items():
            if label not in corrected:
                continue
            p = corrected[label]
            if not self.seen(ev, rule["cue"]):
                kept = p * rule["absent"]
                corrected[label] = kept
                vetoed += p - kept
                if p >= LOG_MIN_PROB:
                    applied.append(f"{label}x{rule['absent']:g}(no {rule['cue']})")
                continue
            if rule.get("onset") and not ev.get(f"{rule['cue']}_onset"):
                continue
            if rule.get("onset"):
                corrected[label] = p * rule["onset"]
                if p >= LOG_MIN_PROB:
                    applied.append(f"{label}x{rule['onset']:g}(new {rule['cue']})")
            if "receive" in rule and p >= rule["receive"]:
                receivers.append(label)

        # Vetoed probability goes to actions the video does support, else to no_action.
        if vetoed > 0:
            if receivers:
                weights = {r: max(corrected[r], RECEIVE_FLOOR) for r in receivers}
                wsum = sum(weights.values())
                for r, w in weights.items():
                    corrected[r] += vetoed * w / wsum
                if vetoed >= LOG_MIN_PROB:
                    applied.append(f"vetoed->{'+'.join(receivers)}")
            elif NO_ACTION in corrected:
                corrected[NO_ACTION] += vetoed
        total = sum(corrected.values())
        if total <= 0:
            return activity
        corrected = {k: v / total for k, v in corrected.items()}
        label = max(corrected, key=corrected.get)

        out = dict(activity)
        out["raw_label"] = activity.get("label")
        out["raw_score"] = activity.get("score")
        out["label"] = label
        out["score"] = corrected[label]
        if label != activity.get("label"):
            out["class_id"] = list(probs).index(label)
        out["probs"] = corrected
        out["context"] = applied
        out["evidence"] = ev

        self._cache_key, self._cache_value = key, out
        return out
