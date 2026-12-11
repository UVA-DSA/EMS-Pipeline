"""
AssemblyAI real-time speech-to-text backend with Medical Mode
(see EMS_Speech/cloud_stream.py for the shared pipe/scene/retry machinery and
the output contract).

Protocol (v3 streaming WebSocket, https://www.assemblyai.com/docs/streaming):
  connect   wss://streaming.us.assemblyai.com/v3/ws?<params>, header Authorization: <key>
  send      binary PCM chunks (20..1000 ms each); {"type":"Terminate"} to end
  receive   Begin -> Turn* -> Termination; Error{error_code,error} before an error close

Billing is per second the WebSocket is open (idle included), so a session is
opened only while the scene is active and audio is flowing, and closed with
Terminate as soon as the audio stops (source disconnected), the scene ends, or
the app stops. Each Termination reports the billed duration; the running total
for the scene is printed and shown when a session closes.

Configuration (Demo/.env or the shell environment; see Demo/.env.example):
  ASSEMBLYAI_API_KEY          API key (required)
  EMS_AAI_MODEL               speech model (default assemblyai-stt-3-7-realtime)
  EMS_AAI_DOMAIN              "medical-v1" (default) / "off" to disable Medical Mode
  EMS_AAI_HOST                streaming.us.assemblyai.com (US data residency)
  EMS_AAI_MIN_TURN_SILENCE    ms, default 800  (AssemblyAI's medical recommendation)
  EMS_AAI_MAX_TURN_SILENCE    ms, default 2000 (their live-scribe suggestion)
"""
import asyncio
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from EMS_Speech.cloud_stream import (
    SAMPLE_RATE,
    CloudSpeechStreamManager,
    FatalSpeechError,
    RetryableSpeechError,
)
from EMS_Speech.EMS_AssemblyAI.ems_keyterms import keyterms
from Utils.env_config import load_env_file

load_env_file()   # Demo/.env: ASSEMBLYAI_API_KEY and the overrides below

SPEECH_MODEL = os.environ.get("EMS_AAI_MODEL", "assemblyai-stt-3-7-realtime")
DOMAIN = os.environ.get("EMS_AAI_DOMAIN", "medical-v1").strip()
if DOMAIN.lower() in ("", "off", "none", "false", "0"):
    DOMAIN = ""
HOST = os.environ.get("EMS_AAI_HOST", "streaming.us.assemblyai.com")
MIN_TURN_SILENCE_MS = int(os.environ.get("EMS_AAI_MIN_TURN_SILENCE", "800"))
MAX_TURN_SILENCE_MS = int(os.environ.get("EMS_AAI_MAX_TURN_SILENCE", "2000"))

STREAMING_URL = f"wss://{HOST}/v3/ws"
TOKEN_URL = f"https://{HOST}/v3/token?expires_in_seconds=60"

MIN_CHUNK_BYTES = 640            # 20 ms: AssemblyAI rejects shorter audio messages
TERMINATION_WAIT_SECONDS = 10.0  # after Terminate, wait this long for Termination


def load_api_key():
    """The API key from ASSEMBLYAI_API_KEY (shell or Demo/.env), or None."""
    load_env_file()
    return os.environ.get("ASSEMBLYAI_API_KEY", "").strip() or None


def api_key_available():
    return load_api_key() is not None


class _SessionState:
    def __init__(self):
        self.session_id = None
        self.terminated = asyncio.Event()
        self.billed_s = 0.0
        self.error_code = None
        self.error_text = None


class AssemblyAISpeechStreamManager(CloudSpeechStreamManager):
    NAME = "AssemblyAI"
    LOG_PREFIX = "[AssemblyAI]"

    def __init__(self, pipe_path=None):
        super().__init__(pipe_path)
        self._api_key = None
        self._loop = None
        self._task = None
        self._billed_total_s = 0.0

    # ---- connect: check the key without opening a (billed) session ---------
    def _connect(self):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self._status(
                "AssemblyAI unavailable: aiohttp is not installed (pip install aiohttp).",
                error=True,
            )
            return False

        self._api_key = load_api_key()
        if not self._api_key:
            self._status(
                "AssemblyAI unavailable: no API key. Set ASSEMBLYAI_API_KEY in Demo/.env "
                "(see Demo/.env.example).",
                error=True,
            )
            return False

        # Creating a short-lived streaming token validates the key for free.
        backoff = 2.0
        while not self._stop.is_set():
            request = urllib.request.Request(TOKEN_URL, headers={"Authorization": self._api_key})
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    response.read()
                return True
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                if exc.code in (401, 403) or "invalid api key" in body.lower():
                    self._status("AssemblyAI unavailable: API key rejected.", error=True)
                    return False
                self._status(f"AssemblyAI: key check failed (HTTP {exc.code}); retrying.", error=True)
            except Exception as exc:
                self._status(f"AssemblyAI: cannot reach AssemblyAI ({exc}); retrying.", error=True)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 15.0)
        return False

    # ---- one streaming session ---------------------------------------------
    def _connection_params(self):
        params = {
            "sample_rate": SAMPLE_RATE,
            "encoding": "pcm_s16le",
            "speech_model": SPEECH_MODEL,
            "min_turn_silence": MIN_TURN_SILENCE_MS,
            "max_turn_silence": MAX_TURN_SILENCE_MS,
        }
        if DOMAIN:
            params["domain"] = DOMAIN
        terms = keyterms()
        if terms:
            params["keyterms_prompt"] = json.dumps(terms)
        return params

    def _run_session(self, feed):
        try:
            asyncio.run(self._session_async(feed))
        except asyncio.CancelledError:
            if self._stop.is_set():
                return
            raise RetryableSpeechError("session cancelled")

    async def _session_async(self, feed):
        import aiohttp

        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        state = _SessionState()
        close_code = None
        url = STREAMING_URL + "?" + urllib.parse.urlencode(self._connection_params())
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as http:
                try:
                    ws = await http.ws_connect(
                        url, headers={"Authorization": self._api_key}, max_msg_size=0
                    )
                except aiohttp.WSServerHandshakeError as exc:
                    if exc.status in (401, 403):
                        raise FatalSpeechError(f"API key rejected (HTTP {exc.status})")
                    raise RetryableSpeechError(f"connection refused (HTTP {exc.status})")
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    raise RetryableSpeechError(f"cannot reach AssemblyAI ({exc})")

                async with ws:
                    sender = asyncio.create_task(self._send_audio(ws, feed, state))
                    try:
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                self._handle_message(json.loads(msg.data), feed, state)
                            elif msg.type == aiohttp.WSMsgType.ERROR:
                                break
                    finally:
                        if not sender.done():
                            sender.cancel()
                        await asyncio.gather(sender, return_exceptions=True)
                    close_code = ws.close_code
        finally:
            self._loop = None
            self._task = None
        self._finish_session(feed, state, close_code)

    async def _send_audio(self, ws, feed, state):
        while True:
            chunk = await asyncio.to_thread(feed.next)
            if chunk is None:
                break
            if len(chunk) < MIN_CHUNK_BYTES:
                chunk += b"\0" * (MIN_CHUNK_BYTES - len(chunk))
            await ws.send_bytes(chunk)
        # Always Terminate: flushes the last turn and stops billing.
        await ws.send_str(json.dumps({"type": "Terminate"}))
        try:
            await asyncio.wait_for(state.terminated.wait(), TERMINATION_WAIT_SECONDS)
        except asyncio.TimeoutError:
            print(f"{self.LOG_PREFIX} No Termination after {TERMINATION_WAIT_SECONDS:.0f}s; closing")
            await ws.close()

    def _handle_message(self, msg, feed, state):
        kind = msg.get("type")
        if kind == "Turn":
            if not msg.get("end_of_turn"):
                return   # partial: superseded by the turn's final message
            text = (msg.get("transcript") or "").strip()
            if not text:
                return
            words = msg.get("words") or []
            if words:
                start_s = feed.start_s + words[0].get("start", 0) / 1000.0
                end_s = feed.start_s + words[-1].get("end", 0) / 1000.0
            else:
                start_s = max(self._prev_end_s, feed.start_s)
                end_s = start_s
            self._emit_final(text, start_s, end_s)
        elif kind == "Begin":
            state.session_id = msg.get("id")
            config = msg.get("configuration") or {}
            print(f"{self.LOG_PREFIX} Session {state.session_id} opened: {config}")
            if DOMAIN and "domain" in config and config.get("domain") != DOMAIN:
                self._status(f"AssemblyAI: Medical Mode not applied (domain={config.get('domain')!r}).")
        elif kind == "SpeechStarted":
            return   # voice activity before each turn; nothing to do
        elif kind == "Termination":
            state.billed_s = float(msg.get("session_duration_seconds") or 0.0)
            state.terminated.set()
        elif kind == "Error":
            state.error_code = msg.get("error_code")
            state.error_text = msg.get("error") or ""
            print(f"{self.LOG_PREFIX} Error {state.error_code}: {state.error_text}")
        else:
            print(f"{self.LOG_PREFIX} Message: {msg}")

    def _finish_session(self, feed, state, close_code):
        self._billed_total_s += state.billed_s
        print(
            f"{self.LOG_PREFIX} Session {state.session_id} closed "
            f"(reason: {feed.end_reason or 'server'}, close code {close_code}); "
            f"billed {state.billed_s:.1f}s, scene total {_fmt_minutes(self._billed_total_s)}"
        )
        code = state.error_code
        if code is None and not state.terminated.is_set() and close_code not in (None, 1000):
            code = close_code
        if code is not None:
            text = state.error_text or f"connection closed (code {code})"
            if code == 3008:
                return   # max session duration: just reconnect
            if code == 1008 and "too many" in text.lower():
                raise RetryableSpeechError(text, retry_after=60)
            if code in (1008, 1011):
                raise FatalSpeechError(text)
            raise RetryableSpeechError(f"{text} (code {code})")
        if not state.terminated.is_set() and feed.end_reason is None:
            raise RetryableSpeechError("connection lost")
        if feed.end_reason == "idle" and not self._stop.is_set():
            self._status(
                "AssemblyAI: audio stopped, session closed "
                f"(billed this scene: {_fmt_minutes(self._billed_total_s)})."
            )

    def _cancel_session(self):
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def stop(self):
        super().stop()
        if self._billed_total_s:
            print(f"{self.LOG_PREFIX} Billed this scene: {_fmt_minutes(self._billed_total_s)}")


def _fmt_minutes(seconds):
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}:{secs:02d} min"
