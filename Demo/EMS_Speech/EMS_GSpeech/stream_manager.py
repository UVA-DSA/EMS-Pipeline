"""
Google Cloud Speech-to-Text backend (see EMS_Speech/cloud_stream.py for the
shared pipe/scene/retry machinery and the output contract).

Google closes a stream after ~305 s, so sessions are rotated at 290 s; the
pipe and the buffer are untouched by a rotation.
"""
import os
import threading

from EMS_Speech.cloud_stream import (
    SAMPLE_RATE,
    CloudSpeechStreamManager,
    FatalSpeechError,
)
from Utils.env_config import load_env_file, resolve_demo_relative
from Utils.runtime_paths import demo_path

load_env_file()   # Demo/.env: GOOGLE_APPLICATION_CREDENTIALS and the overrides below

SESSION_MAX_SECONDS = 290.0

RECOGNITION_MODEL = os.environ.get("EMS_GSPEECH_MODEL", "latest_long")
LANGUAGE_CODE = os.environ.get("EMS_GSPEECH_LANGUAGE", "en-US")

# Credentials: GOOGLE_APPLICATION_CREDENTIALS (shell or Demo/.env; a relative
# path is taken from Demo/). If it is not set, these files are tried in order.
CREDENTIAL_CANDIDATES = (
    demo_path("EMS_Speech", "EMS_GSpeech", "service-account.json"),
    demo_path("service-account.json"),
)
_GCLOUD_ADC = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")


def configure_credentials():
    """
    Point GOOGLE_APPLICATION_CREDENTIALS at the service-account key (absolute
    path), from Demo/.env or the default locations. Returns the credentials
    file in use, or None if there is none.
    """
    load_env_file()
    current = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if current:
        path = resolve_demo_relative(current)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(path)
        return str(path) if path.is_file() else None
    for candidate in CREDENTIAL_CANDIDATES:
        if candidate.is_file():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(candidate)
            return str(candidate)
    if os.path.isfile(_GCLOUD_ADC):
        return _GCLOUD_ADC
    return None


def credentials_available():
    """True if Google credentials can be found (key file or gcloud ADC)."""
    load_env_file()
    current = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if current:
        return resolve_demo_relative(current).is_file()
    return any(c.is_file() for c in CREDENTIAL_CANDIDATES) or os.path.isfile(_GCLOUD_ADC)


class GoogleSpeechStreamManager(CloudSpeechStreamManager):
    NAME = "Google Speech"
    LOG_PREFIX = "[GoogleSpeech]"

    def __init__(self, pipe_path=None):
        super().__init__(pipe_path)
        self._client = None
        self._speech = None
        self._call = None
        self._call_lock = threading.Lock()

    def _session_max_seconds(self):
        return SESSION_MAX_SECONDS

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
            return False

        backoff = 2.0
        while not self._stop.is_set():
            try:
                creds, _project = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                creds.refresh(Request())   # fail now on a bad key, not at the first audio
                self._client = speech.SpeechClient(credentials=creds)
                break
            except DefaultCredentialsError:
                self._status(
                    "Google Speech unavailable: no credentials. Set GOOGLE_APPLICATION_CREDENTIALS "
                    "in Demo/.env to the service-account JSON (see Demo/.env.example).",
                    error=True,
                )
                return False
            except RefreshError as exc:
                self._status(f"Google Speech unavailable: credentials rejected ({exc}).", error=True)
                return False
            except Exception as exc:
                self._status(f"Google Speech: cannot reach Google ({exc}); retrying.", error=True)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 15.0)
        if self._client is None:
            return False

        self._speech = speech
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
        return True

    def _run_session(self, feed):
        from google.api_core import exceptions as gexc

        request_cls = self._speech.StreamingRecognizeRequest
        # Ending the request stream (feed ends) half-closes it: Google still
        # returns the final results for everything already sent.
        requests = (request_cls(audio_content=chunk) for chunk in feed)
        try:
            responses = self._client.streaming_recognize(self._streaming_config, requests)
            with self._call_lock:
                self._call = responses
            for response in responses:
                for result in response.results:
                    if result.is_final and result.alternatives:
                        self._handle_final(result, feed.start_s)
        except (gexc.Unauthenticated, gexc.PermissionDenied) as exc:
            raise FatalSpeechError(f"credentials rejected ({exc})")
        finally:
            with self._call_lock:
                self._call = None
        if feed.end_reason == "rotate":
            print(f"{self.LOG_PREFIX} Rotated streaming session (time limit)")

    def _handle_final(self, result, session_start_s):
        alt = result.alternatives[0]
        end_s = session_start_s + result.result_end_time.total_seconds()
        if alt.words:
            start_s = session_start_s + alt.words[0].start_time.total_seconds()
        else:
            start_s = max(self._prev_end_s, session_start_s)
        self._emit_final(alt.transcript, start_s, end_s)

    def _cancel_session(self):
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
