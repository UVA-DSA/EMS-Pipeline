"""
CPR quality hand-off from the manikin process to the smart-glasses server.

Same pattern as bbox_engine / feedback_engine: the producer appends one JSON
line per update to a log file, and the WebRTC server (a separate process)
polls it and forwards the latest update to the glasses.

The manikin process publishes only while compressions are really happening
(see EMS_CPR.manikin_process), so the glasses never get idle-sensor values.

Line format:
    {"type": "cpr", "cpr": {"rate": 112.0, "depth": 5.4, "count": 37}, "t": 1733432531.2}
rate in compressions/min, depth in cm, t = publish time (Unix seconds).
"""

import asyncio
import json
import logging
import os
import threading
import time

LOGGER = logging.getLogger(__name__)

DEFAULT_CPR_ENGINE_PATH = "/tmp/ems_cpr.log"
POLL_INTERVAL_SECONDS = 0.1
# The server forwards an update only if it is at most this old. The glasses
# hide the CPR panel ~3 s after the last message, so stale data never shows.
MAX_FORWARD_AGE_SECONDS = 2.0


def get_cpr_engine_path():
    return os.environ.get("CPR_ENGINE_PATH") or DEFAULT_CPR_ENGINE_PATH


def reset_cpr_engine(path=None):
    engine_path = path or get_cpr_engine_path()
    os.makedirs(os.path.dirname(engine_path) or ".", exist_ok=True)
    with open(engine_path, "wb"):
        pass


def build_cpr_payload(rate_cpm, depth_cm, count=None, t=None):
    cpr = {"rate": round(float(rate_cpm), 1), "depth": round(float(depth_cm), 2)}
    if count is not None:
        cpr["count"] = int(count)
    return {"type": "cpr", "cpr": cpr, "t": float(time.time() if t is None else t)}


def decode_cpr_payload(raw_line):
    try:
        message = json.loads(raw_line.decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(message, dict) or message.get("type") != "cpr":
        return None
    cpr = message.get("cpr")
    if not isinstance(cpr, dict):
        return None
    try:
        rate = float(cpr["rate"])
        depth = float(cpr["depth"])
        t = float(message.get("t", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    out = {"rate": rate, "depth": depth}
    if "count" in cpr:
        try:
            out["count"] = int(cpr["count"])
        except (TypeError, ValueError):
            pass
    return {"type": "cpr", "cpr": out, "t": t}


class CPRPublisher:
    """Appends CPR updates to the engine log (thread-safe, never raises)."""

    def __init__(self, path=None):
        self.path = path or get_cpr_engine_path()
        self._fd = None
        self._lock = threading.Lock()

    def publish(self, rate_cpm, depth_cm, count=None):
        encoded = (json.dumps(build_cpr_payload(rate_cpm, depth_cm, count)) + "\n").encode("utf-8")
        with self._lock:
            try:
                if self._fd is None:
                    self._fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o666)
                os.write(self._fd, encoded)
                return True
            except OSError as exc:
                LOGGER.debug("CPR publish skipped for %s: %s", self.path, exc)
                return False

    def close(self):
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = None


class CPRBroker:
    """Server side: follows the engine log and keeps the latest update."""

    def __init__(self, path=None, poll_interval_seconds=POLL_INTERVAL_SECONDS):
        self.path = path or get_cpr_engine_path()
        self.poll_interval_seconds = poll_interval_seconds
        self._task = None
        self._running = False
        self._version = 0
        self._offset = 0
        self._buffer = b""
        self._latest = None

    @property
    def current_version(self):
        return self._version

    def current_payload(self, max_age_s=MAX_FORWARD_AGE_SECONDS):
        """Latest update if it is fresh enough to forward, else None."""
        latest = self._latest
        if latest is None or time.time() - latest["t"] > max_age_s:
            return None
        return {"type": "cpr", "cpr": dict(latest["cpr"])}

    async def start(self):
        if self._running:
            return
        if not os.path.exists(self.path):
            reset_cpr_engine(self.path)
        # Skip history: only updates published from now on matter.
        try:
            self._offset = os.path.getsize(self.path)
        except OSError:
            self._offset = 0
        self._buffer = b""
        self._running = True
        self._task = asyncio.create_task(self._receive_loop())
        LOGGER.info("CPR broker watching %s", self.path)

    async def stop(self):
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

    async def _receive_loop(self):
        try:
            while self._running:
                self._consume_new_updates()
                await asyncio.sleep(self.poll_interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.info("CPR broker stopped: %s", exc)

    def _consume_new_updates(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self._offset:  # log was reset
            self._offset = 0
            self._buffer = b""
        if size == self._offset:
            return
        with open(self.path, "rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        self._offset += len(chunk)
        self._buffer += chunk
        lines = self._buffer.splitlines(keepends=True)
        self._buffer = b""
        if lines and not lines[-1].endswith(b"\n"):
            self._buffer = lines.pop()
        for line in lines:
            payload = decode_cpr_payload(line.rstrip(b"\n"))
            if payload is not None:
                self._latest = payload
                self._version += 1
