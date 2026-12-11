"""
Records what the vision models saw and returned, for offline review and for
tuning the activity context correction without re-running the models.

Enable with EMS_RECORD=1. Each run of the video ML client writes
~/ems_recordings/<YYYYmmdd_HHMMSS>/ (root overridable with EMS_RECORD_DIR):

  frames.mjpeg   the exact JPEGs sent to the inference server, back to back
                 (viewable with: ffmpeg -f mjpeg -i frames.mjpeg out.mp4)
  frames.jsonl   one JSON line per frame:
                   t          wall time (s) when the frame was processed
                   frame_id   client frame counter
                   jpeg       [byte offset, length] in frames.mjpeg
                   detr       raw DETR detections, only on frames where DETR ran
                   act        the activity response as received (incl. "probs")
                   shown      what was displayed: label, score, context, evidence

No re-encoding: the client already has the JPEG bytes. ~1.5 MB/s at 30 fps.
Any write error disables the recorder; it never interrupts inference.
"""
import json
import os
import time

ENABLED = os.environ.get("EMS_RECORD", "0") == "1"


class SessionRecorder:
    def __init__(self, root=None):
        root = root or os.environ.get("EMS_RECORD_DIR") or os.path.expanduser("~/ems_recordings")
        self.dir = os.path.join(root, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self._video = open(os.path.join(self.dir, "frames.mjpeg"), "wb")
        self._index = open(os.path.join(self.dir, "frames.jsonl"), "w")
        self._offset = 0
        self._frames = 0
        self.ok = True

    def write(self, frame_id, t, jpeg, detr=None, act=None, shown=None):
        if not self.ok:
            return
        try:
            self._video.write(jpeg)
            record = {"t": round(t, 4), "frame_id": frame_id, "jpeg": [self._offset, len(jpeg)]}
            if detr is not None:
                record["detr"] = detr
            if act is not None:
                record["act"] = act
            if shown is not None:
                record["shown"] = shown
            self._index.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._offset += len(jpeg)
            self._frames += 1
            if self._frames % 300 == 0:  # ~10 s: keep the files readable if the app is killed
                self._video.flush()
                self._index.flush()
        except Exception as e:
            print(f"[SessionRecorder] Recording stopped: {e}")
            self.ok = False

    def close(self):
        for f in (self._video, self._index):
            try:
                f.close()
            except Exception:
                pass
        print(f"[SessionRecorder] Saved {self._frames} frames to {self.dir}")
