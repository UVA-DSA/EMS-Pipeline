"""Saved manikin calibrations, shared by the standalone visualizer and CognitiveEMS.

The standalone visualizer (Wireless-CPR-Manikin) measures the resting
baseline at the start of a session and appends the result here. CognitiveEMS
doesn't calibrate: it loads the newest saved calibration, so it can detect
compressions from the first sample.

Store: one JSON object per line in
    $CPR_CALIBRATION_DIR/calibrations.jsonl   (default ~/.config/cpr-manikin/)
Append-only, so a history of calibrations is kept and a crash mid-write can
only damage the last line (unreadable lines are skipped).

Record:
    {"unix_s": 1765000000.0, "time": "2026-12-05T14:02:11-05:00",
     "source": "ble", "device": "D4:2A:...", "baseline_mm": 92.0,
     "noise_mm": 0.74, "trigger_mm": 12.0, "samples": 150,
     "app": "cpr_data_visualizer"}

The same file lives in both repos (Wireless-CPR-Manikin/Python-EMS/visualizer
and EMS-Pipeline/Demo/EMS_CPR); keep them identical. No Qt import.
"""

import json
import os
import time
from datetime import datetime

CALIBRATION_FILENAME = "calibrations.jsonl"

SOURCES = ("ble", "serial", "sim")

# Plausible ranges; anything outside is a bad calibration and is ignored.
BASELINE_RANGE_MM = (20.0, 250.0)   # VL6180X reports 0-255 mm
NOISE_RANGE_MM = (0.0, 10.0)
TRIGGER_RANGE_MM = (5.0, 60.0)


def calibration_dir():
    return os.environ.get("CPR_CALIBRATION_DIR") or os.path.join(
        os.path.expanduser("~"), ".config", "cpr-manikin")


def calibration_path():
    return os.path.join(calibration_dir(), CALIBRATION_FILENAME)


def save_calibration(baseline_mm, noise_mm, trigger_mm, source, device="", samples=0,
                     app="", path=None):
    """Append a calibration; returns the record, or None if it couldn't be saved."""
    now = time.time()
    record = {
        "unix_s": round(now, 3),
        "time": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
        "source": str(source),
        "device": str(device or ""),
        "baseline_mm": round(float(baseline_mm), 2),
        "noise_mm": round(float(noise_mm), 3),
        "trigger_mm": round(float(trigger_mm), 2),
        "samples": int(samples),
        "app": str(app or ""),
    }
    if not is_plausible(record):
        print(f"[CPR calibration] not saved, implausible: {record}")
        return None
    target = path or calibration_path()
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "a") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        print(f"[CPR calibration] could not save to {target}: {exc}")
        return None
    return record


def load_calibrations(path=None):
    """All readable records, oldest first."""
    target = path or calibration_path()
    records = []
    try:
        with open(target) as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        pass
    return records


def is_plausible(record):
    try:
        baseline = float(record["baseline_mm"])
        noise = float(record["noise_mm"])
        trigger = float(record["trigger_mm"])
        float(record["unix_s"])
    except (KeyError, TypeError, ValueError):
        return False
    return (BASELINE_RANGE_MM[0] <= baseline <= BASELINE_RANGE_MM[1]
            and NOISE_RANGE_MM[0] <= noise <= NOISE_RANGE_MM[1]
            and TRIGGER_RANGE_MM[0] <= trigger <= TRIGGER_RANGE_MM[1])


def load_latest(source=None, path=None):
    """
    Newest plausible calibration, preferring one from the same source (the
    BLE and Arduino sensors may be mounted differently). Falls back to the
    newest of any source; None if there is none.
    """
    records = [r for r in load_calibrations(path) if is_plausible(r)]
    if not records:
        return None
    records.sort(key=lambda r: float(r["unix_s"]))
    if source is not None:
        same = [r for r in records if r.get("source") == source]
        if same:
            return same[-1]
    return records[-1]


def apply_to_tracker(tracker, record):
    """Skip a CompressionTracker's calibration phase using a saved calibration."""
    tracker.reset()
    tracker.baseline_mm = float(record["baseline_mm"])
    tracker.noise_mm = float(record["noise_mm"])
    tracker.trigger_mm = float(record["trigger_mm"])


def age_text(record, now=None):
    """'3 min ago', '5 h ago', '2 days ago'."""
    seconds = max(0.0, (now or time.time()) - float(record["unix_s"]))
    if seconds < 90:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 48 * 3600:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} days ago"
