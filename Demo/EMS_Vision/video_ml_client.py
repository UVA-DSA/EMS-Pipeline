"""
VideoMLClient — QThread that forwards frames from the vision pipe to the
inference Docker container and publishes results. It does NOT drive the video
widget: the live preview comes from VisionDisplayThread, which draws the
latest results from here on top of every frame.

Rates:
  - Activity recognition runs on every frame (~30 fps). The MTRSAP TensorRT
    engine consumes a fixed 30-step window that was trained on 30 fps video,
    so feeding it fewer frames would change its temporal context.
  - DETR object detection runs at DETR_TARGET_HZ (default 10 Hz).
  - Recent detections can correct the activity prediction (activity_context.py;
    off by default, EMS_ACTIVITY_CONTEXT=1 enables it).
  - Cloud activity recognition (claude_activity.py): with the 'cloud' or
    'hybrid' backend, short clips also go to Claude (one request in flight,
    roughly one per 1-2 s; hybrid only while the local model is unsure);
    claude_activity.choose_activity() picks what is shown. Backend from pipeline_config.activity_backend, switchable while
    running with set_activity_backend().

Signals:
  - overlayUpdated (dict)  -> VisionStreamManager.set_overlay (DirectConnection),
                              drawn by the preview HUD (EMS_Vision/video_hud.py)
  - activityResult (str)   -> VisionInformation box text (emitted on change)
"""
import os
import queue
import time

import numpy as np
import requests
from PyQt5.QtCore import QThread, pyqtSignal

from IO.bbox_engine import (
    BBoxPublisher,
    build_bbox_box,
    is_excluded_bbox_label,
    normalize_bbox_label,
)
from IO.feedback_engine import FeedbackPublisher, format_feedback_text
from EMS_Vision.activity_context import ActivityContext
from EMS_Vision import claude_activity
from EMS_Vision.detection_filter import dedupe_detections
from EMS_Vision import session_recorder

SERVER_BASE_URL = "http://localhost:8000"
DETR_ENDPOINT = "/infer/detr"
ACTIVITY_ENDPOINT_TEMPLATE = "/infer/activity/{stream_id}"
ACTIVITY_STREAM_ID = "ems_stream"
JPEG_QUALITY = 85
REQUEST_TIMEOUT_SECONDS = 5
# Object detection rate; override with EMS_DETR_HZ.
DETR_TARGET_HZ = float(os.environ.get("EMS_DETR_HZ", "10") or "10")
HEALTH_LOG_INTERVAL_FRAMES = 90
# The info box text changes almost every frame (scores); cap GUI-thread updates.
INFO_BOX_MIN_INTERVAL_SECONDS = 0.2
IDLE_LOG_INTERVAL_SECONDS = 2.0
ACTIVITY_FEEDBACK_THRESHOLD = 0.25
BBOX_CONFIDENCE_THRESHOLD = 0.70
MAX_BBOXES_PER_LABEL = 2
REQUIRE_HANDS_FOR_CHEST_COMPRESSIONS_FEEDBACK = False
HANDS_DETECTION_LABEL = "hands"
CHEST_COMPRESSIONS_ACTION_LABEL = "chest_compressions"


def _config(name, default):
    """A setting from Utils/pipeline_config.py (default if missing)."""
    from Utils import pipeline_config
    return getattr(pipeline_config, name, default)


def _opencv():
    # Delay importing OpenCV until after the Qt app is already initialized.
    import cv2

    return cv2


def _overlay_boxes(detections, frame_shape):
    """Boxes for the live preview HUD: [(label, score, (x1, y1, x2, y2))],
    coordinates normalized to the frame."""
    if frame_shape is None or len(frame_shape) < 2:
        return []
    frame_h, frame_w = float(frame_shape[0]), float(frame_shape[1])
    boxes = []
    for det in detections or []:
        if is_excluded_bbox_label(det.get("label")):
            continue
        box = det.get("box_xyxy", [])
        if len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
            score = float(det.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        label = normalize_bbox_label(det.get("label", "?")) or "?"
        boxes.append((label, score, (x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h)))
    return boxes


class VideoMLClient(QThread):
    overlayUpdated = pyqtSignal(object)  # -> VisionStreamManager.set_overlay
    activityResult = pyqtSignal(str)     # -> connect to VisionInformation.setText

    def __init__(self, ml_queue, activity_backend=None, parent=None):
        super().__init__(parent)
        self.ml_queue = ml_queue
        self.is_running = True
        self._frame_id = 0
        self._last_frame_received_at = None
        self._last_idle_log_at = 0.0
        self._last_published_action_feedback = None
        self._last_activity_text = None
        self._last_activity_emit_at = 0.0
        # Latest DETR results, reused by the frames between DETR runs.
        self._detr_period = 1.0 / DETR_TARGET_HZ if DETR_TARGET_HZ > 0 else 0.0
        self._next_detr_at = 0.0
        self._detections = []
        self._bbox_boxes = []
        self._overlay_boxes = []
        self._boxes_at = 0.0
        self._det_line = "none"
        self._bbox_publisher = BBoxPublisher()
        self._feedback_publisher = FeedbackPublisher()
        self._context = ActivityContext()
        self._activity_backend = "local"
        self.set_activity_backend(activity_backend or _config("activity_backend", "local"))
        self._cloud = None              # claude_activity.CloudActivity, created on first use
        self._cloud_failed = None       # why it couldn't be created (e.g. no API key)
        self._local_labels = claude_activity.LabelHistory()
        self._last_logged_cloud_at = None
        print(f"[VideoMLClient] Initialized (activity context correction "
              f"{'on' if self._context.enabled else 'off'}, activity backend {self._activity_backend})")

    def set_activity_backend(self, backend):
        """'local' | 'cloud' | 'hybrid' (claude_activity.ACTIVITY_BACKENDS); safe from any thread."""
        if backend not in claude_activity.ACTIVITY_BACKENDS:
            print(f"[VideoMLClient] Unknown activity backend {backend!r}; using 'local'")
            backend = "local"
        if backend != self._activity_backend:
            print(f"[VideoMLClient] Activity backend: {backend}")
        self._activity_backend = backend

    def _cloud_activity(self):
        """The CloudActivity, created on first use (None if it can't be: no API key)."""
        if self._cloud is None and self._cloud_failed is None:
            if not claude_activity.anthropic_key_available():
                self._cloud_failed = "no ANTHROPIC_API_KEY"
                print("[VideoMLClient] Cloud activity recognition unavailable: no ANTHROPIC_API_KEY "
                      "in Demo/.env; showing the local model")
                return None
            self._cloud = claude_activity.CloudActivity(
                model=_config("claude_activity_model", claude_activity.DEFAULT_MODEL),
                effort=_config("claude_activity_effort", claude_activity.DEFAULT_EFFORT),
                n_frames=_config("claude_activity_frames", claude_activity.DEFAULT_FRAMES),
                span_s=_config("claude_activity_span_s", claude_activity.DEFAULT_SPAN_S),
                budget_usd=_config("claude_activity_budget_usd", claude_activity.DEFAULT_BUDGET_USD),
            )
            print(f"[VideoMLClient] Cloud activity recognition: {self._cloud.recognizer.model}")
        return self._cloud

    def stop(self):
        print("[VideoMLClient] Stopping...")
        self.is_running = False
        self.quit()
        self.wait()
        if self._cloud is not None:
            print(f"[VideoMLClient] {self._cloud.status()}")
            self._cloud.close()
        self._bbox_publisher.close()
        self._feedback_publisher.close()
        print("[VideoMLClient] Stopped")

    def _encode(self, frame_bgr):
        cv2 = _opencv()
        ok, buf = cv2.imencode(
            ".jpg", frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes()

    def _post(self, session, url, image_bytes):
        headers = {
            "Content-Type": "application/octet-stream",
            "x-frame-id": str(self._frame_id),
            "x-timestamp": f"{time.time():.6f}",
        }
        resp = session.post(
            url, data=image_bytes, headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        return resp.json()

    def _build_bbox_boxes(self, detections, frame_shape):
        if frame_shape is None or len(frame_shape) < 2:
            return []

        frame_height, frame_width = frame_shape[:2]
        label_counts = {}
        boxes = []
        ranked_detections = sorted(
            detections or [],
            key=self._detection_score,
            reverse=True,
            )

        for det in ranked_detections:
            try:
                score_value = float(det.get("score", 0))
            except (TypeError, ValueError):
                continue

            if score_value < BBOX_CONFIDENCE_THRESHOLD:
                continue

            label_text = normalize_bbox_label(det.get("label"))
            if not label_text:
                continue

            label_key = label_text.lower()
            if label_counts.get(label_key, 0) >= MAX_BBOXES_PER_LABEL:
                continue

            bbox_box = build_bbox_box(
                label=label_text,
                score=score_value,
                box_xyxy=det.get("box_xyxy", []),
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if bbox_box is None:
                continue

            boxes.append(bbox_box)
            label_counts[label_key] = label_counts.get(label_key, 0) + 1

        return boxes

    def _detection_score(self, detection):
        try:
            return float((detection or {}).get("score", 0) or 0)
        except (AttributeError, TypeError, ValueError):
            return 0.0

    def _build_action_feedback(self, activity, bbox_boxes):
        if not isinstance(activity, dict):
            return ""

        score = activity.get("score", 0)
        try:
            score_value = float(score)
        except (TypeError, ValueError):
            return ""

        if score_value < ACTIVITY_FEEDBACK_THRESHOLD:
            return "Not confident"

        label_text = str(activity.get("label") or "").strip()
        if not label_text:
            return ""

        if (
                REQUIRE_HANDS_FOR_CHEST_COMPRESSIONS_FEEDBACK
                and label_text.lower() == CHEST_COMPRESSIONS_ACTION_LABEL
                and not any(
            str(box.get("label") or "").strip().lower() == HANDS_DETECTION_LABEL
            for box in bbox_boxes
        )
        ):
            print(
                "[VideoMLClient] Suppressed chest_compressions feedback: "
                "no hands detected above bbox threshold"
            )
            return ""

        return format_feedback_text(label_text, score_value)

    def _publish_action_feedback(self, action_feedback):
        if not action_feedback:
            return

        if action_feedback == self._last_published_action_feedback:
            return

        if self._feedback_publisher.publish_action(action_feedback):
            # print(f"[VideoMLClient] Published action feedback: {action_feedback}")
            self._last_published_action_feedback = action_feedback

    def run(self):
        print("[VideoMLClient] Started")

        _log_dir = "/tmp/ems_session_logs"
        os.makedirs(_log_dir, exist_ok=True)
        _log_path = f"{_log_dir}/video_ml_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        _log_f = open(_log_path, "w", buffering=1)
        _log_f.write("# VideoMLClient activity log\n")
        _log_f.write(f"# session_start\t{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        # activity_* = what is shown (after context correction); raw_* = model output.
        _log_f.write("wall_time_s\tframe_id\tactivity_label\tactivity_score\t"
                     "raw_label\traw_score\tcontext\tevidence\t"
                     "shown_source\tshown_label\tshown_score\tcloud_label\tcloud_conf\tcloud_age_s\n")
        print(f"[VideoMLClient] Logging activity to: {_log_path}")
        recorder = session_recorder.SessionRecorder() if session_recorder.ENABLED else None
        if recorder is not None:
            print(f"[VideoMLClient] Recording frames and model outputs to: {recorder.dir}")

        session = requests.Session()
        detr_url = f"{SERVER_BASE_URL}{DETR_ENDPOINT}"
        act_url = SERVER_BASE_URL + ACTIVITY_ENDPOINT_TEMPLATE.format(
            stream_id=ACTIVITY_STREAM_ID
        )

        rate_window_started = time.monotonic()
        detr_runs = 0

        while self.is_running:
            # ml_queue holds raw BGR numpy frames (no overlay drawn yet)
            wait_started = time.monotonic()
            try:
                frame = self.ml_queue.get(timeout=0.2)
            except queue.Empty:
                now = time.monotonic()
                last_frame_age = (
                    now - self._last_frame_received_at
                    if self._last_frame_received_at is not None
                    else now - wait_started
                )
                if now - self._last_idle_log_at >= IDLE_LOG_INTERVAL_SECONDS:
                    print(
                        "[VideoMLClient] Waiting for next frame "
                        f"(last frame {last_frame_age:.1f}s ago)"
                    )
                    self._last_idle_log_at = now
                continue
            except Exception as e:
                print(f"[VideoMLClient] Queue read error: {e}")
                continue

            self._frame_id += 1
            frame_started = time.monotonic()
            frame_wall = time.time()
            detr_raw = None
            act_raw = None
            queue_wait_ms = (frame_started - wait_started) * 1000.0
            self._last_frame_received_at = frame_started
            act_line = "buffering..."
            action_feedback = ""
            detr_ran = False
            encode_ms = 0.0
            detr_ms = 0.0
            act_ms = 0.0

            encode_started = time.monotonic()
            try:
                image_bytes = self._encode(frame)
            except Exception as e:
                print(f"[VideoMLClient] Encode error: {e}")
                continue
            finally:
                encode_ms = (time.monotonic() - encode_started) * 1000.0

            # --- DETR object detection (rate-limited to DETR_TARGET_HZ) ---
            if frame_started >= self._next_detr_at:
                self._next_detr_at += self._detr_period
                if self._next_detr_at < frame_started:  # fell behind / first run
                    self._next_detr_at = frame_started + self._detr_period
                detr_ran = True
                detr_started = time.monotonic()
                try:
                    detr = self._post(session, detr_url, image_bytes)
                    detr_raw = detr.get("detections", [])
                    # Drop duplicate/low-confidence boxes once, for both the
                    # GUI preview and the glasses (see detection_filter).
                    self._detections = dedupe_detections(
                        detr.get("detections", []),
                        min_score=BBOX_CONFIDENCE_THRESHOLD,
                    )
                    self._bbox_boxes = self._build_bbox_boxes(self._detections, frame.shape)
                    det_strs = [
                        f"{normalize_bbox_label(d.get('label', '?')) or '?'} "
                        f"{d.get('score', 0):.2f}"
                        for d in self._detections
                        if not is_excluded_bbox_label(d.get("label"))
                    ]
                    det_strs = det_strs[:3]
                    self._det_line = ", ".join(det_strs) if det_strs else "none"
                    self._context.add_detections(self._detections, frame.shape)
                except Exception as e:
                    self._context.add_detr_failure()
                    self._detections = []
                    self._bbox_boxes = []
                    self._det_line = f"DETR unavailable ({e})"
                finally:
                    detr_ms = (time.monotonic() - detr_started) * 1000.0
                self._overlay_boxes = _overlay_boxes(self._detections, frame.shape)
                self._boxes_at = time.monotonic()
                # Only publish to the glasses when there is a new result.
                self._bbox_publisher.publish(self._frame_id, self._bbox_boxes)
                detr_runs += 1

            # --- Activity recognition (every frame) ---
            act_started = time.monotonic()
            activity = None
            try:
                act = self._post(session, act_url, image_bytes)
                act_raw = act
                activity = self._context.correct(act.get("activity"))
                if isinstance(activity, dict):
                    action_feedback = self._build_action_feedback(activity, self._bbox_boxes)
                    act_line = action_feedback or "Not confident"
                    if activity.get("context") and activity.get("raw_label") != activity.get("label"):
                        act_line += f"  [model: {activity['raw_label']} {float(activity['raw_score']):.2f}]"
                else:
                    buf = act.get("buffer_size", "?")
                    win = act.get("window_size", "?")
                    act_line = f"buffering {buf}/{win}"
            except Exception as e:
                act_line = f"unavailable ({e})"
            finally:
                act_ms = (time.monotonic() - act_started) * 1000.0

            # --- Cloud (Claude) activity recognition and what is shown ---
            backend = self._activity_backend
            local = activity if isinstance(activity, dict) else None
            if local is not None:
                self._local_labels.add(frame_wall, local.get("label"))
            shown, cloud_res = local, None
            cloud = self._cloud_activity() if backend != "local" else None
            if cloud is not None:
                # hybrid: ask Claude only while the local model is unsure (saves ~80% of calls)
                cloud.add_frame(frame_wall, image_bytes,
                                want=backend == "cloud" or claude_activity.hybrid_needs_cloud(local))
                cloud_res = cloud.current(frame_wall)
                shown = claude_activity.choose_activity(
                    backend, local, cloud_res, cloud.available(),
                    self._local_labels.at(cloud_res["frame_t"]) if cloud_res else None)
                if shown is None:
                    action_feedback = ""  # waiting for Claude: the HUD keeps the last action
                    act_line = "waiting for cloud..."
                elif shown.get("source") == "cloud":
                    action_feedback = self._build_action_feedback(shown, self._bbox_boxes)
                    act_line = f"{action_feedback or 'Not confident'}  [cloud]"
                if cloud_res is not None:
                    act_line += (f"\nCloud: {cloud_res['label']} {cloud_res['confidence']:.2f}, "
                                 f"{frame_wall - cloud_res['frame_t']:.1f} s old - {cloud_res.get('evidence', '')}")
                if local is not None and shown is not local and shown is not None and shown.get("source") == "cloud":
                    act_line += f"\nLocal: {local.get('label')} {float(local.get('score') or 0):.2f}"

            # ---- Log activity to file -----------------------------------
            try:
                _act_label = ""
                _act_score = 0.0
                _raw_label, _raw_score, _ctx, _ev = "", "", "", ""
                if isinstance(activity, dict):
                    _act_label = str(activity.get("label") or "").strip()
                    try:
                        _act_score = float(activity.get("score", 0))
                    except (TypeError, ValueError):
                        pass
                    if "raw_label" in activity:
                        _raw_label = str(activity.get("raw_label") or "")
                        _raw_score = f"{float(activity.get('raw_score') or 0):.4f}"
                        _ctx = ",".join(activity.get("context") or [])
                        _ev = ",".join(f"{k}={v}" for k, v in (activity.get("evidence") or {}).items())
                _shown = shown if isinstance(shown, dict) else {}
                _cloud = (f"{cloud_res['label']}\t{cloud_res['confidence']:.2f}\t"
                          f"{frame_wall - cloud_res['frame_t']:.2f}") if cloud_res else "\t\t"
                _log_f.write(
                    f"{time.time():.3f}\t{self._frame_id}\t{_act_label}\t{_act_score:.4f}\t"
                    f"{_raw_label}\t{_raw_score}\t{_ctx}\t{_ev}\t"
                    f"{_shown.get('source', '')}\t{_shown.get('label', '')}\t"
                    f"{float(_shown.get('score') or 0):.4f}\t{_cloud}\n"
                )
            except Exception:
                pass

            # Hand the latest results to the live preview HUD (drawn on every
            # displayed frame) and update the info box only when it changes.
            # "action" is this frame's raw result: the HUD ignores "Not
            # confident" itself, so a stale action can dim.
            self.overlayUpdated.emit({
                "boxes": self._overlay_boxes,
                "boxes_at": self._boxes_at,
                "action": action_feedback,
                "action_source": shown.get("source") if isinstance(shown, dict) else None,
            })
            activity_text = (
                f"[Video ML @ {time.strftime('%H:%M:%S')}]\n"
                f"Activity: {act_line}\nDetections: {self._det_line}"
            )
            if (
                activity_text != self._last_activity_text
                and frame_started - self._last_activity_emit_at >= INFO_BOX_MIN_INTERVAL_SECONDS
            ):
                self.activityResult.emit(activity_text)
                self._last_activity_text = activity_text
                self._last_activity_emit_at = frame_started
            self._publish_action_feedback(action_feedback)
            if recorder is not None:
                rec_shown = None
                if isinstance(shown, dict):
                    rec_shown = {k: shown.get(k) for k in ("label", "score", "context", "evidence", "source")}
                    rec_shown["feedback"] = action_feedback
                # Each Claude reply is recorded once, on the first frame that sees it.
                if cloud_res is not None and cloud_res.get("received_at") != self._last_logged_cloud_at:
                    self._last_logged_cloud_at = cloud_res.get("received_at")
                    rec_shown = rec_shown or {}
                    rec_shown["cloud"] = {k: cloud_res.get(k) for k in (
                        "label", "confidence", "evidence", "frame_t", "received_at", "latency_ms", "cost_usd")}
                recorder.write(self._frame_id, frame_wall, image_bytes, detr_raw, act_raw, rec_shown)
            total_ms = (time.monotonic() - frame_started) * 1000.0

            if self._frame_id % HEALTH_LOG_INTERVAL_FRAMES == 0:
                now = time.monotonic()
                elapsed = max(now - rate_window_started, 1e-6)
                print(
                    f"[VideoMLClient] Frame {self._frame_id} | "
                    f"activity={HEALTH_LOG_INTERVAL_FRAMES / elapsed:.1f}Hz "
                    f"detr={detr_runs / elapsed:.1f}Hz | "
                    f"queue={queue_wait_ms:.1f}ms encode={encode_ms:.1f}ms "
                    f"detr={detr_ms:.1f}ms{'' if detr_ran else '(skipped)'} "
                    f"act={act_ms:.1f}ms total={total_ms:.1f}ms | "
                    f"Activity: {act_line} | Detections: {self._det_line}"
                    + (f" | {self._cloud.status()}" if self._cloud is not None and backend != "local" else "")
                )
                rate_window_started = now
                detr_runs = 0

        session.close()
        if recorder is not None:
            recorder.close()
        try:
            _log_f.close()
        except Exception:
            pass
        print("[VideoMLClient] Exiting")

    # ------------------------------------------------------------------
    # Warmup: called once at app startup (in a daemon thread) so GPU
    # weights are hot before the user presses Start.
    # ------------------------------------------------------------------
    @staticmethod
    def warmup_static():
        """Send a black dummy frame so model weights load into GPU memory."""
        print("[VideoMLClient] Warming up inference server...")
        dummy = np.zeros((270, 480, 3), dtype=np.uint8)
        cv2 = _opencv()
        ok, buf = cv2.imencode(".jpg", dummy, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        if not ok:
            print("[VideoMLClient] Warmup encode failed")
            return
        image_bytes = buf.tobytes()
        headers = {
            "Content-Type": "application/octet-stream",
            "x-frame-id": "0",
            "x-timestamp": "0",
        }
        try:
            s = requests.Session()
            s.post(
                f"{SERVER_BASE_URL}{DETR_ENDPOINT}",
                data=image_bytes, headers=headers, timeout=15,
            )
            s.post(
                f"{SERVER_BASE_URL}{ACTIVITY_ENDPOINT_TEMPLATE.format(stream_id=ACTIVITY_STREAM_ID)}",
                data=image_bytes, headers=headers, timeout=15,
            )
            s.close()
            print("[VideoMLClient] Warmup complete")
        except Exception as e:
            print(f"[VideoMLClient] Warmup failed (Docker not running?): {e}")