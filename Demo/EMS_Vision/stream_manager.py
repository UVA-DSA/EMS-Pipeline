import ctypes
import os
import select
import time

import numpy as np


PIPE_VIDEO = "/tmp/emsvid"
FRAME_WIDTH = 480
FRAME_HEIGHT = 270
# Default preview box until the GUI reports the video widget's size; frames
# are scaled (aspect preserved) to fit whatever box is current, capped here.
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
DISPLAY_MAX_WIDTH = 1920
DISPLAY_MAX_HEIGHT = 1080
PIPE_IDLE_TIMEOUT_SECONDS = 5.0
# Queue depths (drop-oldest). Display: keep latency to ~1 frame. ML: a small
# cushion so brief inference hiccups don't drop activity frames.
DISPLAY_QUEUE_MAX_FRAMES = 2
ML_QUEUE_MAX_FRAMES = 4
# Hide detection boxes if no fresh DETR result arrived within this window.
OVERLAY_BOX_MAX_AGE_SECONDS = 1.0


def _read_exactly(pipe_handle, n_bytes, idle_timeout_seconds=None, on_idle=None):
    data = bytearray()
    while len(data) < n_bytes:
        if idle_timeout_seconds is not None:
            ready, _, _ = select.select([pipe_handle], [], [], idle_timeout_seconds)
            if not ready:
                if on_idle is not None:
                    on_idle()
                continue
        chunk = pipe_handle.read(n_bytes - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def _enqueue_latest(queue_handle, item):
    try:
        queue_handle.put_nowait(item)
    except Exception:
        try:
            queue_handle.get_nowait()
            queue_handle.put_nowait(item)
        except Exception:
            pass


def _build_status_frame(cv2_module, frame_width, frame_height, title, subtitle):
    frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    frame[:] = (28, 28, 28)

    cv2_module.rectangle(frame, (0, 0), (frame_width, 60), (12, 12, 12), -1)
    cv2_module.putText(
        frame,
        title,
        (14, 26),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2_module.LINE_AA,
    )
    cv2_module.putText(
        frame,
        subtitle,
        (14, 50),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.48,
        (175, 220, 255),
        1,
        cv2_module.LINE_AA,
    )
    return frame


def vision_reader_process(pipe_path, frame_queue, running_flag, frame_width, frame_height, ml_queue=None):
    """
    Read raw frames from the display video pipe, add a lightweight overlay,
    and forward the annotated frames back to the GUI bridge queue.
    """
    from Utils.process_guard import die_with_parent

    die_with_parent()
    # Don't block process exit flushing frames nobody will read any more.
    frame_queue.cancel_join_thread()
    if ml_queue is not None:
        ml_queue.cancel_join_thread()
    print(f"[VisionProcess] Starting, PID: {os.getpid()}")

    try:
        import cv2
    except ImportError as exc:
        print(f"[VisionProcess] OpenCV is required for overlay rendering: {exc}")
        return

    expected_bytes = frame_width * frame_height * 3
    frame_count = 0
    session_count = 0
    has_received_stream = False
    pipe_stalled = False
    last_pipe_idle_log_at = 0.0

    # ---- Reader-side diagnostic log (mirrors SRT/local sampler logs) -------
    import zlib as _zlib
    _session_ts = time.strftime("%Y%m%d_%H%M%S")
    _log_dir    = "/tmp/ems_session_logs"
    os.makedirs(_log_dir, exist_ok=True)
    _reader_log_path = f"{_log_dir}/vision_reader_{_session_ts}.tsv"
    _reader_log = open(_reader_log_path, "w", buffering=1)
    _reader_log.write("# vision_reader_process diagnostic log\n")
    _reader_log.write(f"# pipe={pipe_path}  expected_frame_bytes={expected_bytes}\n")
    _reader_log.write("event\tframe_count\ttimestamp\tdetail\n")
    print(f"[VisionProcess] Diagnostic log: {_reader_log_path}")

    def _rlog(event, detail=""):
        _reader_log.write(f"{event}\t{frame_count}\t{time.time():.6f}\t{detail}\n")

    while running_flag.value:
        video_pipe = None
        try:
            print(f"[VisionProcess] Opening {pipe_path} for reading...")
            video_pipe = open(pipe_path, "rb", buffering=0)
            session_count += 1
            pipe_stalled = False
            print(f"[VisionProcess] {pipe_path} opened! Session {session_count}")

            while running_flag.value:
                try:
                    def on_pipe_idle():
                        nonlocal pipe_stalled, last_pipe_idle_log_at
                        pipe_stalled = True
                        now = time.monotonic()
                        if now - last_pipe_idle_log_at < PIPE_IDLE_TIMEOUT_SECONDS:
                            return
                        last_pipe_idle_log_at = now
                        print(
                            "[VisionProcess] No video bytes received for "
                            f"{PIPE_IDLE_TIMEOUT_SECONDS:.1f}s"
                        )
                        if has_received_stream:
                            waiting_frame = _build_status_frame(
                                cv2,
                                frame_width,
                                frame_height,
                                "Video stream stalled",
                                "Waiting for new video frames...",
                            )
                            _enqueue_latest(
                                frame_queue,
                                (
                                    waiting_frame,
                                    "Vision stream stalled\n"
                                    "Waiting for new video frames to resume.",
                                ),
                            )

                    length_bytes = _read_exactly(
                        video_pipe,
                        4,
                        idle_timeout_seconds=PIPE_IDLE_TIMEOUT_SECONDS,
                        on_idle=on_pipe_idle,
                    )
                    if length_bytes is None:
                        print("[VisionProcess] Video pipe closed; waiting for stream to resume")
                        if has_received_stream:
                            waiting_frame = _build_status_frame(
                                cv2,
                                frame_width,
                                frame_height,
                                "Waiting for smartglass video...",
                                "Reconnect the app to resume live video.",
                            )
                            _enqueue_latest(
                                frame_queue,
                                (
                                    waiting_frame,
                                    "Vision stream disconnected\n"
                                    "Waiting for smartglass video to resume.",
                                ),
                            )
                        break

                    frame_length = int.from_bytes(length_bytes, "big")

                    # ---- Diagnostic: log every length prefix ------------
                    if frame_length != expected_bytes:
                        # Catch the bug red-handed: log the raw prefix bytes
                        # and the surrounding context.
                        _hex_prefix = length_bytes.hex()
                        _rlog("BAD_LENGTH_PREFIX",
                              f"got={frame_length} expected={expected_bytes} "
                              f"raw_hex={_hex_prefix} after_frames={frame_count}")
                        print(f"[VisionProcess] BAD LENGTH PREFIX after frame "
                              f"{frame_count}: got {frame_length} "
                              f"(0x{_hex_prefix}) expected {expected_bytes}")
                        # Try to drain whatever follows so we can see what's
                        # actually in the pipe.  Read up to 64KB.
                        try:
                            _drained = pipe_handle.read(65536)
                            _rlog("DRAIN_AFTER_BAD_PREFIX",
                                  f"drained_bytes={len(_drained) if _drained else 0}")
                        except Exception as _exc:
                            _rlog("DRAIN_FAILED", str(_exc))
                        # Bail out — outer loop will reopen the pipe and
                        # resync.
                        break

                    frame_bytes = _read_exactly(
                        video_pipe,
                        frame_length,
                        idle_timeout_seconds=PIPE_IDLE_TIMEOUT_SECONDS,
                        on_idle=on_pipe_idle,
                    )
                    if frame_bytes is None:
                        print("[VisionProcess] Incomplete video frame; waiting for reconnection")
                        if has_received_stream:
                            waiting_frame = _build_status_frame(
                                cv2,
                                frame_width,
                                frame_height,
                                "Video stream interrupted",
                                "Waiting for smartglass video to resume.",
                            )
                            _enqueue_latest(
                                frame_queue,
                                (
                                    waiting_frame,
                                    "Vision stream interrupted\n"
                                    "Waiting for smartglass video to resume.",
                                ),
                            )
                        break

                    if frame_length != expected_bytes:
                        print(
                            "[VisionProcess] Unexpected frame size: "
                            f"expected {expected_bytes} bytes, received {frame_length}"
                        )
                        continue

                    # ---- Diagnostic: hash every frame so we can compare to
                    # the SRT receiver's adler32 log for the same frame_count.
                    if frame_count % 30 == 0:
                        _h = _zlib.adler32(frame_bytes) & 0xFFFFFFFF
                        _rlog("FRAME_OK",
                              f"len={frame_length} adler32={_h:08x}")

                    frame = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(
                        (frame_height, frame_width, 3)
                    ).copy()
                    if pipe_stalled:
                        print("[VisionProcess] Video pipe resumed")
                        pipe_stalled = False
                    frame_count += 1
                    has_received_stream = True

                    # The same clean frame goes to both consumers. Neither this
                    # process nor the consumers mutate it, so no copy is needed
                    # (multiprocessing pickles it per queue anyway).
                    #  - ml_queue: every frame; the activity model needs ~30 fps.
                    #  - frame_queue: live display; the GUI draws the latest ML
                    #    overlay on top, so preview smoothness no longer depends
                    #    on inference latency.
                    if ml_queue is not None:
                        _enqueue_latest(ml_queue, frame)
                    _enqueue_latest(frame_queue, (frame, None))

                    if frame_count % 30 == 0:
                        print(f"[VisionProcess] Processed {frame_count} frames")
                except Exception as exc:
                    if running_flag.value:
                        print(f"[VisionProcess] Error in read loop: {exc}")
                    break
        except Exception as exc:
            if running_flag.value:
                print(f"[VisionProcess] Error opening pipe: {exc}")
        finally:
            if video_pipe is not None:
                try:
                    video_pipe.close()
                except Exception:
                    pass

    print(f"[VisionProcess] Exiting, processed {frame_count} frames")


def _make_display_thread():
    """
    Lazily create the Qt bridge so the spawned process does not need to import
    PyQt at module import time.
    """
    import threading

    from PyQt5.QtCore import QThread, Qt, pyqtSignal
    from PyQt5.QtGui import QImage

    class VisionDisplayThread(QThread):
        """
        Owns the video widget: shows every live frame and draws the most
        recent ML results (boxes + activity) on top. ML results arrive
        asynchronously via set_overlay(), at whatever rate inference runs.
        """

        changePixmap = pyqtSignal(QImage)
        changeVisInfo = pyqtSignal(str)

        def __init__(self, frame_queue):
            super().__init__()
            self.frame_queue = frame_queue
            self.is_running = True
            self._last_info_text = None
            self._overlay_lock = threading.Lock()
            self._overlay = None
            # (width, height) of the video widget; replaced atomically.
            self._display_size = (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            print("[VisionDisplayThread] Initialized")

        def set_display_size(self, width, height):
            """Thread-safe; called from the GUI thread when the widget resizes."""
            self._display_size = (
                max(1, min(int(width), DISPLAY_MAX_WIDTH)),
                max(1, min(int(height), DISPLAY_MAX_HEIGHT)),
            )

        def set_overlay(self, overlay):
            """Thread-safe; called from the ML client thread."""
            with self._overlay_lock:
                self._overlay = overlay

        def stop(self):
            print("[VisionDisplayThread] Stopping...")
            self.is_running = False
            self.quit()
            self.wait()
            print("[VisionDisplayThread] Stopped")

        def _draw_overlay(self, cv2, frame, scale):
            """Draw the latest ML results in place on a BGRA display frame.
            Box coordinates are in source-frame pixels; `scale` maps them
            onto the (already resized) display frame."""
            with self._overlay_lock:
                overlay = self._overlay
            if overlay is None:
                return

            # Text/header grow a little on large previews so they stay legible.
            k = min(2.0, max(1.0, frame.shape[0] / 360.0))
            header_h = int(44 * k)
            font_scale = 0.45 * k
            thickness = max(1, int(round(k)))

            if time.monotonic() - overlay.get("boxes_at", 0.0) <= OVERLAY_BOX_MAX_AGE_SECONDS:
                for box, text in overlay.get("boxes", ()):
                    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0, 255), 2)
                    cv2.putText(
                        # keep labels clear of the header bar
                        frame, text, (x1, max(header_h + 16, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, (0, 220, 0, 255), thickness, cv2.LINE_AA,
                    )

            cv2.rectangle(frame, (0, 0), (frame.shape[1], header_h), (20, 20, 20, 255), -1)
            cv2.putText(
                frame, f"Video ML | {time.strftime('%H:%M:%S')}", (10, int(18 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255, 255), thickness, cv2.LINE_AA,
            )
            cv2.putText(
                frame, f"Activity: {overlay.get('activity', '')}", (10, int(36 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (125, 255, 125, 255), thickness, cv2.LINE_AA,
            )

        def run(self):
            print("[VisionDisplayThread] Started")
            import cv2  # imported here, after the Qt app exists

            while self.is_running:
                try:
                    frame, info_text = self.frame_queue.get(timeout=0.1)
                except Exception:
                    continue
                try:
                    # Scale once, in this thread, to exactly the size the
                    # widget will paint (aspect preserved) — the GUI thread
                    # then only blits. Qt's smooth scaler is single-threaded;
                    # cv2.resize at these sizes spins up OpenCV's worker pool,
                    # which costs far more CPU than the resize itself.
                    box_w, box_h = self._display_size
                    src_h, src_w = frame.shape[:2]
                    scale = min(box_w / src_w, box_h / src_h)
                    out_w = max(1, int(src_w * scale))
                    out_h = max(1, int(src_h * scale))

                    # BGRA bytes are exactly QImage::Format_RGB32 on
                    # little-endian, the format QPainter draws fastest.
                    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                    image = QImage(bgra.data, src_w, src_h, 4 * src_w, QImage.Format_RGB32)
                    if (out_w, out_h) != (src_w, src_h):
                        # returns a new image that owns its pixels
                        image = image.scaled(out_w, out_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                    else:
                        image = image.copy()  # detach from the numpy buffer

                    if info_text is None:  # live frame (status frames carry text)
                        # Draw on the scaled pixels so text stays sharp.
                        ptr = image.bits()
                        ptr.setsize(image.byteCount())
                        canvas = np.frombuffer(ptr, np.uint8).reshape(
                            out_h, image.bytesPerLine() // 4, 4
                        )
                        self._draw_overlay(cv2, canvas, scale)

                    self.changePixmap.emit(image)

                    if info_text and info_text != self._last_info_text:
                        self.changeVisInfo.emit(info_text)
                    self._last_info_text = info_text
                except Exception as exc:
                    print(f"[VisionDisplayThread] Frame render error: {exc}")

            print("[VisionDisplayThread] Exiting run loop")

    return VisionDisplayThread


class VisionStreamManager:
    """
    Manager class that coordinates the vision overlay process and the Qt
    display bridge for the GUI.
    """

    def __init__(self, data_path, videostream_enabled):
        self.data_path = data_path
        self.videostream_enabled = videostream_enabled
        self.pipe_video = PIPE_VIDEO

        import multiprocessing as mp

        self.ctx = mp.get_context("spawn")
        self.frame_queue = self.ctx.Queue(maxsize=DISPLAY_QUEUE_MAX_FRAMES)
        self._ml_queue = self.ctx.Queue(maxsize=ML_QUEUE_MAX_FRAMES)
        self.running_flag = self.ctx.Value(ctypes.c_bool, True)
        self.reader_process = self.ctx.Process(
            target=vision_reader_process,
            args=(
                self.pipe_video,
                self.frame_queue,
                self.running_flag,
                FRAME_WIDTH,
                FRAME_HEIGHT,
                self._ml_queue,
            ),
            daemon=True,
        )

        display_thread = _make_display_thread()
        self.display_thread = display_thread(self.frame_queue)
        print("[VisionStreamManager] Initialized")

    def start(self):
        print("[VisionStreamManager] Starting...")
        self.running_flag.value = True
        self.reader_process.start()
        self.display_thread.start()
        print(f"[VisionStreamManager] Started (Process PID: {self.reader_process.pid})")

    def stop(self):
        print("[VisionStreamManager] Stopping...")
        from Utils.process_guard import wake_fifo_reader

        self.running_flag.value = False
        wake_fifo_reader(self.pipe_video)  # reader may be blocked in open()
        self.reader_process.join(timeout=3)

        if self.reader_process.is_alive():
            print("[VisionStreamManager] Process did not stop, terminating...")
            self.reader_process.terminate()
            self.reader_process.join(timeout=1)

        self.display_thread.stop()
        print("[VisionStreamManager] Stopped")

    @property
    def changePixmap(self):
        return self.display_thread.changePixmap

    @property
    def changeVisInfo(self):
        return self.display_thread.changeVisInfo

    @property
    def ml_queue(self):
        return self._ml_queue

    def set_overlay(self, overlay):
        """Latest ML results to draw on the live preview (thread-safe)."""
        self.display_thread.set_overlay(overlay)

    def set_display_size(self, width, height):
        """Size of the GUI video widget; frames are scaled to fit it."""
        self.display_thread.set_display_size(width, height)


# Compatibility alias in case older code still expects the old manager name.
VideoStreamManager = VisionStreamManager