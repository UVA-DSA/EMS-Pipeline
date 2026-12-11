"""
Replay a session recording (EMS_RECORD=1, see session_recorder.py) through the
activity context correction, without the GUI or the inference server.

    python -m EMS_Vision.replay_recording ~/ems_recordings/<run> [--gt ground_truth.csv]

Prints one line per activity prediction: time, model label, corrected label,
evidence. With a ground-truth file it also scores both per segment. The GT file
is CSV lines "start_s,end_s,label" (seconds from the start of the recording);
label may list accepted alternatives separated by "|" (e.g. check_pulse|check_breathing).
Run from Demo/ (or with Demo/ on PYTHONPATH). Edit RULES / thresholds in
activity_context.py and re-run to see the effect.
"""
import argparse
import collections
import json
import os

import cv2
import numpy as np

from EMS_Vision import activity_context
from EMS_Vision.detection_filter import dedupe_detections

DETR_MIN_SCORE = 0.70  # same as the client's BBOX_CONFIDENCE_THRESHOLD


def load_gt(path):
    segments = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if not line:
            continue
        start, end, labels = (x.strip() for x in line.split(",", 2))
        segments.append((float(start), float(end), labels))
    return segments


def gt_at(segments, t):
    for start, end, labels in segments:
        if start <= t < end:
            return labels
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="folder with frames.jsonl and frames.mjpeg")
    ap.add_argument("--gt", help="ground-truth CSV (default: <recording>/ground_truth.csv if present)")
    ap.add_argument("--quiet", action="store_true", help="only the summary")
    args = ap.parse_args()

    rec_dir = os.path.expanduser(args.recording)
    records = [json.loads(line) for line in open(os.path.join(rec_dir, "frames.jsonl"))]
    if not records:
        raise SystemExit("empty recording")
    with open(os.path.join(rec_dir, "frames.mjpeg"), "rb") as f:
        off, n = records[0]["jpeg"]
        f.seek(off)
        frame_shape = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), cv2.IMREAD_COLOR).shape
    gt_path = args.gt or os.path.join(rec_dir, "ground_truth.csv")
    segments = load_gt(gt_path) if os.path.exists(gt_path) else None

    t0 = records[0]["t"]
    ctx = activity_context.ActivityContext(enabled=True)
    rows = []
    for r in records:
        if "detr" in r:
            ctx.add_detections(dedupe_detections(r["detr"], min_score=DETR_MIN_SCORE), frame_shape, t=r["t"])
        act = r.get("act") or {}
        activity = act.get("activity")
        if act.get("status") != "ready" or not isinstance(activity, dict) or not activity.get("probs"):
            continue
        out = ctx.correct(activity, t=r["t"])
        # The label describes the last second of the window: score it at t - 0.5 s.
        rows.append((r["t"] - t0 - 0.5, activity["label"], activity["score"], out["label"], out["score"],
                     out.get("evidence"), out.get("context")))

    if not args.quiet:
        print(f"{'t(s)':>6}  {'model':24} {'corrected':24} evidence")
        for t, raw, rs, cor, cs, ev, applied in rows:
            gt = gt_at(segments, t) if segments else None
            mark = ""
            if gt:
                ok = lambda lab: lab in gt.split("|")
                mark = "FIX" if ok(cor) and not ok(raw) else "BROKE" if ok(raw) and not ok(cor) else ""
            ev_txt = " ".join(f"{k}={v}" for k, v in (ev or {}).items())
            print(f"{t:6.1f}  {raw + f' {rs:.2f}':24} {cor + f' {cs:.2f}':24} {ev_txt}  {mark}"
                  + (f"   [gt {gt}]" if gt else ""))

    if segments:
        per = {"model": collections.Counter(), "corrected": collections.Counter()}
        total = collections.Counter()
        false_comp = collections.Counter()
        for t, raw, _, cor, _, _, _ in rows:
            gt = gt_at(segments, t)
            if gt is None:
                continue
            total[gt] += 1
            for name, lab in (("model", raw), ("corrected", cor)):
                per[name][gt] += lab in gt.split("|")
                false_comp[name] += lab == "chest_compressions" and "chest_compressions" not in gt.split("|")
        n = sum(total.values())
        print(f"\n{'segment label':40} {'model':>8} {'corrected':>10}")
        for gt in dict.fromkeys(s[2] for s in segments):
            print(f"{gt:40} {per['model'][gt]:>3}/{total[gt]:<4} {per['corrected'][gt]:>4}/{total[gt]:<4}")
        for name in ("model", "corrected"):
            print(f"{name:10} correct {sum(per[name].values())}/{n}   false chest_compressions {false_comp[name]}")


if __name__ == "__main__":
    main()
