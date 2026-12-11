"""
Shared machinery for cloud speech backends (Google, AssemblyAI).

A cloud backend is a drop-in replacement for the Whisper SpeechProcessManager:
same audio input (/tmp/emsaudml, raw s16le 16 kHz mono), same signals
(transcript_ready(str), whisper_ready()), same post-processing (number
normalisation) and the same /tmp/ems_session_logs/transcript_*.tsv log, so
nothing downstream can tell which backend produced a transcript.

Threads (both daemons: they never block interpreter exit):

  pipe reader   Opens the audio FIFO non-blocking and holds it open for as long
                as a writer is connected; drains it into a bounded buffer no
                matter what the cloud service is doing, so the audio writers
                never stall or see a broken pipe. Oldest audio is dropped if
                the service falls behind.

  session       Runs streaming sessions on top of that buffer. A session is
                opened only while the scene is active (set_active(True): the
                GUI's Start .. Stop) AND audio is actually arriving, and it is
                closed gracefully when the audio stops (source disconnected),
                at Stop, or when the backend needs to rotate. Audio outside a
                scene is discarded, so an idle app never opens a (billed)
                session. Errors are retried with backoff and reported once
                through status_message; FatalSpeechError (bad key, no credit)
                stops retrying until the next scene.

Subclasses implement _connect(), _run_session(feed) and _cancel_session().
"""
import collections
import os
import select
import threading
import time

from PyQt5.QtCore import QObject, pyqtSignal

from EMS_Speech.transcript_utils import TranscriptLog, normalize_numbers

PIPE_AUDIO_ML = "/tmp/emsaudml"

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2          # s16le mono
CHUNK_BYTES = 3200                          # 100 ms per message
MAX_BUFFERED_CHUNKS = 50                    # 5 s of backlog before oldest audio is dropped

# End a session when no audio has arrived for this long (source stopped or
# disconnected). Keeps billing tied to audio actually flowing.
AUDIO_IDLE_END_SECONDS = 3.0


class FatalSpeechError(Exception):
    """Not worth retrying (bad credentials, no credit): give up until the next scene."""


class RetryableSpeechError(Exception):
    """Transient failure; retry after *retry_after* seconds (default: backoff)."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class AudioBuffer:
    """Thread-safe bounded FIFO of (audio_position_bytes, pcm) chunks; drops oldest when full."""

    def __init__(self, max_chunks):
        self._items = collections.deque(maxlen=max_chunks)
        self._cond = threading.Condition()
        self.dropped = 0

    def put(self, pos, pcm):
        with self._cond:
            if len(self._items) == self._items.maxlen:
                self.dropped += 1
            self._items.append((pos, pcm))
            self._cond.notify()

    def get(self, timeout):
        with self._cond:
            if not self._items:
                self._cond.wait(timeout)
            return self._items.popleft() if self._items else None


def pipe_reader(path, buffer, stop_event, log_prefix="[CloudSpeech]"):
    """
    Drain the audio FIFO into *buffer*, in CHUNK_BYTES pieces tagged with their
    position in the audio stream (bytes since the first sample).

    O_NONBLOCK makes open() return at once even with no writer, so this thread
    can always be stopped. Linux does not report a FIFO as readable before its
    first writer connects, so select() simply waits; once a writer has closed,
    read() returns EOF and the FIFO is reopened to wait for the next writer.
    The FIFO is never closed while a writer is connected.
    """
    fd = None
    inode = None
    connected = False
    pending = bytearray()
    pos = 0
    last_inode_check = 0.0

    def close_fd():
        nonlocal fd
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None

    try:
        while not stop_event.is_set():
            if fd is None:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                    inode = os.fstat(fd).st_ino
                except FileNotFoundError:
                    stop_event.wait(0.25)
                    continue

            ready, _, _ = select.select([fd], [], [], 0.2)
            if not ready:
                # While waiting for a writer, follow the FIFO if it is
                # recreated (setup_pipes unlinks and re-makes it).
                now = time.monotonic()
                if not connected and now - last_inode_check > 1.0:
                    last_inode_check = now
                    try:
                        same = os.stat(path).st_ino == inode
                    except FileNotFoundError:
                        same = False
                    if not same:
                        close_fd()
                continue

            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                continue

            if data:
                if not connected:
                    connected = True
                    print(f"{log_prefix} Audio source connected")
                pending += data
                while len(pending) >= CHUNK_BYTES:
                    buffer.put(pos, bytes(pending[:CHUNK_BYTES]))
                    del pending[:CHUNK_BYTES]
                    pos += CHUNK_BYTES
            else:
                # EOF: the writer went away.
                n = len(pending) & ~1   # whole samples only
                if n:
                    buffer.put(pos, bytes(pending[:n]))
                    pos += n
                pending.clear()
                if connected:
                    print(f"{log_prefix} Audio source disconnected; waiting for it to return")
                connected = False
                close_fd()
    except Exception as exc:
        print(f"{log_prefix} Audio pipe reader stopped with error: {exc}")
    finally:
        close_fd()
        print(f"{log_prefix} Audio pipe reader exited")


class SessionAudio:
    """
    The audio of one streaming session. next() blocks for the next chunk and
    returns None once the session should end; end_reason says why
    ("stop", "scene ended", "idle", "rotate").
    """

    def __init__(self, manager, first, max_seconds=None):
        self._m = manager
        self._pending = first
        self._max_seconds = max_seconds
        self._started = time.monotonic()
        self._last_audio = self._started
        # Session t=0 in the scene's audio clock (audio before Start excluded).
        self.start_s = (first[0] - manager._scene_origin_bytes) / BYTES_PER_SECOND
        self.end_reason = None

    def next(self):
        while True:
            if self._pending is not None:
                item, self._pending = self._pending, None
                self._last_audio = time.monotonic()
                return item[1]
            now = time.monotonic()
            if self._m._stop.is_set():
                self.end_reason = "stop"
            elif not self._m._active.is_set():
                self.end_reason = "scene ended"
            elif self._max_seconds is not None and now - self._started > self._max_seconds:
                self.end_reason = "rotate"
            elif now - self._last_audio > AUDIO_IDLE_END_SECONDS:
                self.end_reason = "idle"
            if self.end_reason is not None:
                return None
            self._pending = self._m._buffer.get(timeout=0.1)

    def __iter__(self):
        while True:
            chunk = self.next()
            if chunk is None:
                return
            yield chunk


class SpeechSignals(QObject):
    transcript_ready = pyqtSignal(str)
    whisper_ready = pyqtSignal()       # name kept for GUI compatibility: "STT ready"
    status_message = pyqtSignal(str)   # user-facing status / error text


class CloudSpeechStreamManager:
    """
    Base class for cloud backends. GUI interface (same as SpeechProcessManager,
    plus set_active and status_message):
        start(), stop(), set_active(bool),
        transcript_ready(str), whisper_ready(), status_message(str)
    """

    NAME = "Cloud speech"
    LOG_PREFIX = "[CloudSpeech]"
    pipe_audio_ml = PIPE_AUDIO_ML

    def __init__(self, pipe_path=None):
        self._pipe_path = pipe_path or self.pipe_audio_ml
        self._signals = SpeechSignals()
        self._stop = threading.Event()
        self._active = threading.Event()
        self._buffer = AudioBuffer(MAX_BUFFERED_CHUNKS)
        self._log = None
        self._prev_end_s = 0.0
        self._scene_origin_bytes = 0   # stream position where the scene's audio starts
        self._last_status = None
        self._in_error = False
        self._parked = False
        self._started = False
        self._reader = threading.Thread(
            target=pipe_reader,
            args=(self._pipe_path, self._buffer, self._stop, self.LOG_PREFIX),
            name=f"{self.NAME}-pipe-reader",
            daemon=True,
        )
        self._session_thread = threading.Thread(
            target=self._session_loop, name=f"{self.NAME}-session", daemon=True
        )
        print(f"{self.LOG_PREFIX} Initialized")

    # ---- subclass hooks ----------------------------------------------------
    def _connect(self):
        """Validate credentials / build the client. Return True when ready;
        report and return False to give up. May retry while not stopped."""
        raise NotImplementedError

    def _run_session(self, feed):
        """Stream *feed* (a SessionAudio) to the service and hand every final
        result to _emit_final(). Return normally when the feed ends; raise
        RetryableSpeechError / FatalSpeechError / any exception on failure."""
        raise NotImplementedError

    def _cancel_session(self):
        """Hard-cancel the active session (called from stop() if it hangs)."""

    # ---- lifecycle ---------------------------------------------------------
    def start(self):
        if self._started:
            return
        self._started = True
        print(f"{self.LOG_PREFIX} Starting...")
        self._reader.start()
        self._session_thread.start()

    def set_active(self, active):
        """Open sessions only while a scene is running (Start .. Stop)."""
        if active and not self._active.is_set():
            print(f"{self.LOG_PREFIX} Scene started: streaming enabled")
            self._active.set()
        elif not active and self._active.is_set():
            print(f"{self.LOG_PREFIX} Scene ended: streaming disabled")
            self._active.clear()

    def stop(self):
        print(f"{self.LOG_PREFIX} Stopping...")
        self._active.clear()
        self._stop.set()
        if self._started:
            # Give the active session a moment to return its final results,
            # then cut it off.
            self._session_thread.join(timeout=3.0)
            if self._session_thread.is_alive():
                self._cancel_session()
                self._session_thread.join(timeout=2.0)
            self._reader.join(timeout=2.0)
            for t in (self._session_thread, self._reader):
                if t.is_alive():
                    print(f"{self.LOG_PREFIX} {t.name} still busy; leaving it (daemon)")
        if self._buffer.dropped:
            print(f"{self.LOG_PREFIX} Dropped {self._buffer.dropped} audio chunks (service fell behind)")
        print(f"{self.LOG_PREFIX} Stopped")

    @property
    def transcript_ready(self):
        return self._signals.transcript_ready

    @property
    def whisper_ready(self):
        return self._signals.whisper_ready

    @property
    def status_message(self):
        return self._signals.status_message

    # ---- helpers for subclasses -------------------------------------------
    def _status(self, msg, error=False):
        print(f"{self.LOG_PREFIX} {msg}")
        if error:
            self._in_error = True
        if msg != self._last_status and not self._stop.is_set():
            self._last_status = msg
            self._signals.status_message.emit(msg)

    def _emit_final(self, text, start_s=None, end_s=None):
        """
        Hand one final transcript to the pipeline. Times are in the scene's
        audio clock (seconds of audio received since Start), like the
        ground-truth Start/End fields.
        """
        text = normalize_numbers(text.strip())
        if not text:
            return
        if end_s is None:
            end_s = self._prev_end_s
        if start_s is None:
            start_s = self._prev_end_s
        self._prev_end_s = max(self._prev_end_s, end_s)
        if self._log is not None:
            self._log.write(start_s, end_s, text)
        if not self._stop.is_set():
            print(f"{self.LOG_PREFIX} Transcript: {text}")
            self._signals.transcript_ready.emit(text)

    # ---- session thread ----------------------------------------------------
    def _session_loop(self):
        try:
            if not self._connect():
                return   # reason already reported; the pipe reader keeps draining
            self._log = TranscriptLog()
            print(f"{self.LOG_PREFIX} Logging timestamped transcript to: {self._log.path}")
            if self._stop.is_set():
                return
            self._signals.whisper_ready.emit()
            self._status(f"{self.NAME} ready.")

            backoff = 1.0
            while not self._stop.is_set():
                first = self._buffer.get(timeout=0.2)
                if first is None:
                    continue
                if not self._active.is_set():
                    # Outside a scene: discard, never open a session, and
                    # start the scene's audio clock after this audio.
                    self._scene_origin_bytes = first[0] + len(first[1])
                    continue
                if self._parked:
                    continue   # given up (fatal error) until the next scene
                try:
                    self._run_session(SessionAudio(self, first, self._session_max_seconds()))
                    if self._in_error:
                        self._in_error = False
                        self._status(f"{self.NAME} recovered.")
                    backoff = 1.0
                except FatalSpeechError as exc:
                    self._parked = True
                    self._status(f"{self.NAME} stopped: {_short(exc)}", error=True)
                except Exception as exc:
                    if self._stop.is_set():
                        break
                    wait = getattr(exc, "retry_after", None) or backoff
                    reason = _short(exc) if isinstance(exc, RetryableSpeechError) \
                        else f"{type(exc).__name__}: {_short(exc)}"
                    self._status(f"{self.NAME} error ({reason}); retrying in {wait:.0f}s.", error=True)
                    self._stop.wait(wait)
                    backoff = min(backoff * 2, 10.0)
        except Exception as exc:
            self._status(f"{self.NAME} stopped: {type(exc).__name__}: {_short(exc)}", error=True)
        finally:
            if self._log is not None:
                self._log.close()
            print(f"{self.LOG_PREFIX} Session thread exited")

    def _session_max_seconds(self):
        """Rotate sessions after this many seconds (None: never)."""
        return None


def _short(exc, limit=160):
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
