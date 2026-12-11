"""
Export labelled session recordings (EMS_RECORD=1, see session_recorder.py) for training.

    python -m EMS_Vision.export_recording ~/ems_recordings            # every labelled run
    python -m EMS_Vision.export_recording ~/ems_recordings/<run> ...  # specific runs

For each run folder that has ground_truth.csv, writes next to it:
  video.avi         the recorded JPEG frames stream-copied into an MJPEG AVI
                    (bit-identical to what the live models saw; 480x270 is an
                    odd height, which H.264/yuv420 MP4 can't store unpadded).
                    Nominal fps = the run's mean frame rate; use frame_labels.csv
                    for the real per-frame time. For training, decode frames with
                    cv2.imdecode on the JPEG bytes (as the server does, app.py);
                    cv2.VideoCapture decodes JPEG with ffmpeg's decoder, which
                    differs by a few pixel levels.
  frame_labels.csv  frame_index,frame_id,t_s,label  (one row per video frame;
                    t_s = seconds since the run's first frame; label from
                    ground_truth.csv, "" if the frame falls outside every segment)
Needs ffmpeg on PATH. Existing outputs are overwritten.
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile

import cv2


def load_segments(path):
    segments = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            start, end, label = (x.strip() for x in line.split(",", 2))
            if "|" in label:
                raise ValueError(f"{path}: multi-label segment '{line}' (training needs one label per segment)")
            segments.append((float(start), float(end), label))
    return segments


def label_at(segments, t):
    for start, end, label in segments:
        if start <= t < end:
            return label
    return ""


def export_run(run_dir):
    records = [json.loads(line) for line in open(os.path.join(run_dir, "frames.jsonl"))]
    segments = load_segments(os.path.join(run_dir, "ground_truth.csv"))
    t0 = records[0]["t"]
    duration = records[-1]["t"] - t0
    fps = (len(records) - 1) / duration if duration > 0 else 30.0

    video = os.path.join(run_dir, "video.avi")
    # One JPEG file per frame, then stream-copy: ffmpeg's raw "mjpeg" demuxer
    # mis-splits concatenated JPEGs, so frame boundaries come from frames.jsonl.
    with tempfile.TemporaryDirectory() as tmp, open(os.path.join(run_dir, "frames.mjpeg"), "rb") as mj:
        for i, r in enumerate(records):
            offset, length = r["jpeg"]
            mj.seek(offset)
            with open(os.path.join(tmp, f"{i:06d}.jpg"), "wb") as out:
                out.write(mj.read(length))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}",
             "-i", os.path.join(tmp, "%06d.jpg"), "-c:v", "copy", video],
            check=True,
        )
    cap = cv2.VideoCapture(video)
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n_video != len(records):
        raise RuntimeError(f"{run_dir}: video has {n_video} frames, frames.jsonl has {len(records)}")

    unlabelled = 0
    with open(os.path.join(run_dir, "frame_labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "frame_id", "t_s", "label"])
        for i, r in enumerate(records):
            t = r["t"] - t0
            label = label_at(segments, t)
            unlabelled += not label
            w.writerow([i, r["frame_id"], f"{t:.4f}", label])
    print(f"{os.path.basename(run_dir.rstrip('/'))}: {len(records)} frames, {duration:.1f}s, "
          f"{fps:.1f} fps, {unlabelled} unlabelled frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="run folders, or a folder of run folders")
    args = ap.parse_args()
    runs = []
    for p in map(os.path.expanduser, args.paths):
        if os.path.exists(os.path.join(p, "frames.jsonl")):
            runs.append(p)
        else:
            runs += sorted(os.path.join(p, d) for d in os.listdir(p) if os.path.isdir(os.path.join(p, d)))
    for run in runs:
        if os.path.exists(os.path.join(run, "ground_truth.csv")) and os.path.getsize(os.path.join(run, "frames.jsonl")):
            export_run(run)


if __name__ == "__main__":
    main()
