"""
Google Cloud Speech-to-Text backend.

Drop-in replacement for the Whisper SpeechProcessManager: same audio input
(/tmp/emsaudml, raw s16le 16 kHz mono), same signals (transcript_ready(str),
whisper_ready()), same text post-processing (number normalisation) and the same
/tmp/ems_session_logs/transcript_*.tsv session log, so nothing downstream can
tell which backend produced a transcript.

Two daemon threads:

  pipe reader   Opens the audio FIFO non-blocking and holds it open for as long
                as a writer is connected; drains it into a bounded buffer no
                matter what Google is doing (connecting, failing, rotating), so
                the audio writers never stall or see a broken pipe. Oldest
                audio is dropped if Google falls behind.

  session       Runs Google streaming sessions on top of that buffer. A session
                starts when audio arrives and ends (gracefully, keeping its
                final results) when the source goes quiet, on Stop, or just
                before Google's ~5 min stream limit, after which the next
                session continues from the buffer. Errors are retried with
                backoff and reported once through status_message.

stop() always returns within a few seconds, and the threads never block
interpreter exit.
"""
import collections
import os
import select
import threading
import time

from PyQt5.QtCore import QObject, pyqtSignal

from EMS_Speech.transcript_utils import TranscriptLog, normalize_numbers
from Utils.runtime_paths import demo_path

PIPE_AUDIO_ML = "/tmp/emsaudml"

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2          # s16le mono
CHUNK_BYTES = 3200                          # 100 ms per request, as Google recommends
MAX_BUFFERED_CHUNKS = 50                    # 5 s of backlog before oldest audio is dropped

# Google closes a stream after ~305 s; rotate a little before that.
SESSION_MAX_SECONDS = 290.0
# End a session when no audio has arrived for this long (source stopped or
# disconnected); Google itself aborts a stream after ~10 s without audio.
AUDIO_IDLE_END_SECONDS = 3.0

RECOGNITION_MODEL = os.environ.get("EMS_GSPEECH_MODEL", "latest_long")
LANGUAGE_CODE = os.environ.get("EMS_GSPEECH_LANGUAGE", "en-US")

# Where the GUI looks for the service-account key (first match wins), unless
# GOOGLE_APPLICATION_CREDENTIALS is already set.
CREDENTIAL_CANDIDATES = (
    demo_path("EMS_Speech", "EMS_GSpeech", "service-account.json"),
    demo_path("service-account.json"),
)
_GCLOUD_ADC = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")


def configure_credentials():
    """
    Point GOOGLE_APPLICATION_CREDENTIALS at the service-account key if it is not
    set already. Returns the credentials file in use, or None if there is none.
    """
    current = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if current:
        return current if os.path.isfile(current) else None
    for candidate in CREDENTIAL_CANDIDATES:
        if candidate.is_file():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(candidate)
            return str(candidate)
    if os.path.isfile(_GCLOUD_ADC):
        return _GCLOUD_ADC
    return None


def credentials_available():
    """True if Google credentials can be found (key file or gcloud ADC)."""
    current = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if current:
        return os.path.isfile(current)
    return any(c.is_file() for c in CREDENTIAL_CANDIDATES) or os.path.isfile(_GCLOUD_ADC)


class _AudioBuffer:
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


def _pipe_reader(path, buffer, stop_event):
    """
    Drain the audio FIFO into *buffer*, in CHUNK_BYTES pieces tagged with their
    position in the session's audio stream (bytes since the first sample).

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
                    print("[GoogleSpeech] Audio source connected")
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
                    print("[GoogleSpeech] Audio source disconnected; waiting for it to return")
                connected = False
                close_fd()
    except Exception as exc:
        print(f"[GoogleSpeech] Audio pipe reader stopped with error: {exc}")
    finally:
        close_fd()
        print("[GoogleSpeech] Audio pipe reader exited")


class _Signals(QObject):
    transcript_ready = pyqtSignal(str)
    whisper_ready = pyqtSignal()       # name kept for GUI compatibility: "STT ready"
    status_message = pyqtSignal(str)   # user-facing status / error text


class _SessionWorker:
    """Runs Google streaming sessions over the shared audio buffer."""

    def __init__(self, buffer, stop_event, signals):
        self._buffer = buffer
        self._stop = stop_event
        self._signals = signals
        self._call = None
        self._call_lock = threading.Lock()
        self._last_status = None
        self._in_error = False
        self._prev_end_s = 0.0
        self._log = None
        self.thread = threading.Thread(target=self._run, name="gspeech-session", daemon=True)

    # ---- helpers ----------------------------------------------------------
    def _status(self, msg, error=False):
        print(f"[GoogleSpeech] {msg}")
        if error:
            self._in_error = True
        if msg != self._last_status and not self._stop.is_set():
            self._last_status = msg
            self._signals.status_message.emit(msg)

    def cancel_active_call(self):
        with self._call_lock:
            call = self._call
        if call is None:
            return
        for target in (call, getattr(call, "_wrapped", None)):
            cancel = getattr(target, "cancel", None)
            if cancel is not None:
                try:
                    cancel()
                except Exception:
                    pass
                return

    # ---- thread body ------------------------------------------------------
    def _run(self):
        try:
            client, speech = self._connect()
            if client is None:
                return   # reason already reported; the pipe reader keeps draining
            self._streaming_config = speech.StreamingRecognitionConfig(
                config=speech.RecognitionConfig(
                    encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                    sample_rate_hertz=SAMPLE_RATE,
                    language_code=LANGUAGE_CODE,
                    enable_automatic_punctuation=True,
                    enable_word_time_offsets=True,
                    model=RECOGNITION_MODEL,
                ),
                interim_results=False,
            )
            self._request_cls = speech.StreamingRecognizeRequest

            self._log = TranscriptLog()
            print(f"[GoogleSpeech] Logging timestamped transcript to: {self._log.path}")
            if self._stop.is_set():
                return
            self._signals.whisper_ready.emit()
            self._status("Google Speech connected.")

            backoff = 1.0
            while not self._stop.is_set():
                first = self._buffer.get(timeout=0.2)
                if first is None:
                    continue
                try:
                    self._run_session(client, first)
                    if self._in_error:
                        self._in_error = False
                        self._status("Google Speech recovered.")
                    backoff = 1.0
                except Exception as exc:
                    if self._stop.is_set():
                        break
                    self._status(
                        f"Google Speech error ({type(exc).__name__}: {_short(exc)}); retrying.",
                        error=True,
                    )
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 10.0)
        except Exception as exc:
            self._status(f"Google Speech stopped: {type(exc).__name__}: {_short(exc)}", error=True)
        finally:
            if self._log is not None:
                self._log.close()
            print("[GoogleSpeech] Session thread exited")

    def _connect(self):
        try:
            from google.cloud import speech
            import google.auth
            from google.auth.exceptions import DefaultCredentialsError, RefreshError
            from google.auth.transport.requests import Request
        except ImportError:
            self._status(
                "Google Speech unavailable: google-cloud-speech is not installed in this "
                "Python environment (pip install google-cloud-speech).",
                error=True,
            )
            return None, None

        backoff = 2.0
        while not self._stop.is_set():
            try:
                creds, _project = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                creds.refresh(Request())   # fail now on a bad key, not at the first audio
                return speech.SpeechClient(credentials=creds), speech
            except DefaultCredentialsError:
                self._status(
                    "Google Speech unavailable: no credentials. Put the service-account key at "
                    "Demo/EMS_Speech/EMS_GSpeech/service-account.json or set "
                    "GOOGLE_APPLICATION_CREDENTIALS.",
                    error=True,
                )
                return None, None
            except RefreshError as exc:
                self._status(
                    f"Google Speech unavailable: credentials rejected ({_short(exc)}).",
                    error=True,
                )
                return None, None
            except Exception as exc:
                self._status(
                    f"Google Speech: cannot reach Google ({_short(exc)}); retrying.",
                    error=True,
                )
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 15.0)
        return None, None

    def _run_session(self, client, first):
        session_start_s = first[0] / BYTES_PER_SECOND
        started = time.monotonic()

        def requests():
            item = first
            last_audio = time.monotonic()
            while True:
                if item is not None:
                    yield self._request_cls(audio_content=item[1])
                    last_audio = time.monotonic()
                now = time.monotonic()
                # Ending the request stream half-closes it: Google still returns
                # the final results for everything already sent.
                if self._stop.is_set():
                    return
                if now - started > SESSION_MAX_SECONDS:
                    print("[GoogleSpeech] Rotating streaming session (time limit)")
                    return
                if now - last_audio > AUDIO_IDLE_END_SECONDS:
                    return
                item = self._buffer.get(timeout=0.1)

        responses = client.streaming_recognize(self._streaming_config, requests())
        with self._call_lock:
            self._call = responses
        try:
            for response in responses:
                for result in response.results:
                    if result.is_final and result.alternatives:
                        self._handle_final(result, session_start_s)
        finally:
            with self._call_lock:
                self._call = None

    def _handle_final(self, result, session_start_s):
        alt = result.alternatives[0]
        text = normalize_numbers(alt.transcript.strip())
        if not text:
            return
        # Times are in the session's audio clock (seconds of audio since the
        # source first connected), like the ground-truth Start/End fields.
        end_s = session_start_s + result.result_end_time.total_seconds()
        if alt.words:
            start_s = session_start_s + alt.words[0].start_time.total_seconds()
        else:
            start_s = max(self._prev_end_s, session_start_s)
        self._prev_end_s = end_s

        if self._log is not None:
            self._log.write(start_s, end_s, text)
        if not self._stop.is_set():
            print(f"[GoogleSpeech] Transcript: {text}")
            self._signals.transcript_ready.emit(text)


def _short(exc, limit=160):
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class GoogleSpeechStreamManager:
    """
    Manager used by the GUI to run Google Cloud STT on the audio ML pipe and
    surface transcripts through Qt signals (same interface as SpeechProcessManager).
    """

    pipe_audio_ml = PIPE_AUDIO_ML

    def __init__(self, pipe_path=None):
        self._pipe_path = pipe_path or self.pipe_audio_ml
        self._signals = _Signals()
        self._stop = threading.Event()
        self._buffer = _AudioBuffer(MAX_BUFFERED_CHUNKS)
        self._reader = threading.Thread(
            target=_pipe_reader,
            args=(self._pipe_path, self._buffer, self._stop),
            name="gspeech-pipe-reader",
            daemon=True,
        )
        self._session = _SessionWorker(self._buffer, self._stop, self._signals)
        self._started = False
        print("[GoogleSpeechStreamManager] Initialized")

    def start(self):
        if self._started:
            return
        self._started = True
        print("[GoogleSpeechStreamManager] Starting...")
        self._reader.start()
        self._session.thread.start()
        print("[GoogleSpeechStreamManager] Started")

    def stop(self):
        print("[GoogleSpeechStreamManager] Stopping...")
        self._stop.set()
        if self._started:
            # Give the active session a moment to return its final results,
            # then cut it off.
            self._session.thread.join(timeout=3.0)
            if self._session.thread.is_alive():
                self._session.cancel_active_call()
                self._session.thread.join(timeout=2.0)
            self._reader.join(timeout=2.0)
            for t in (self._session.thread, self._reader):
                if t.is_alive():
                    print(f"[GoogleSpeechStreamManager] {t.name} still busy; leaving it (daemon)")
        if self._buffer.dropped:
            print(
                f"[GoogleSpeechStreamManager] Dropped {self._buffer.dropped} audio chunks "
                "(Google fell behind)"
            )
        print("[GoogleSpeechStreamManager] Stopped")

    @property
    def transcript_ready(self):
        return self._signals.transcript_ready

    @property
    def whisper_ready(self):
        return self._signals.whisper_ready

    @property
    def status_message(self):
        return self._signals.status_message
