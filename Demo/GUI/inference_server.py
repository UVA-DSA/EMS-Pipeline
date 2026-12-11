"""
Status and auto-start of the vision inference server (Docker container).

On app launch the monitor checks the server and, if it isn't running,
starts the container in the background (`docker run -d ...`, no sudo: the
user is in the docker group). It never blocks the GUI and never makes Start
wait: the video ML client already retries until the server answers.

The container is left running when the app closes, so the next launch is
instant. It is only started automatically once, at launch; if it stops later
(crash, `docker stop`), the chip turns red and a click starts it again.

Ready means GET /health answers: the server warms its models up before it
starts serving, so that is the moment inference really works. A server
already listening on the port (e.g. started by hand under another name)
counts as ready and is left alone.

Overrides (environment): EMS_INFERENCE_IMAGE, EMS_INFERENCE_CONTAINER,
EMS_INFERENCE_AUTOSTART=0 (show status only).
"""

import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from PyQt5.QtCore import QThread, pyqtSignal

from EMS_Vision.video_ml_client import SERVER_BASE_URL

# cardiac_v2_ft: CLIP activity model (12 classes) with heads fine-tuned on the
# smart-glasses demo recordings. :cardiac_v2 is the GoPro-trained version (run it with
# EMS_ACTIVITY_CONTEXT=1, the correction was tuned for it); :latest / :v1 is the older ResNet50 model.
IMAGE = os.environ.get("EMS_INFERENCE_IMAGE", "keshara2032/egoems-inference-server:cardiac_v2_ft")
CONTAINER = os.environ.get("EMS_INFERENCE_CONTAINER", "egoems-inference-server")
AUTOSTART = os.environ.get("EMS_INFERENCE_AUTOSTART", "1") != "0"
PORT = urlparse(SERVER_BASE_URL).port or 8000
HEALTH_URL = f"{SERVER_BASE_URL}/health"

# Running this long without answering /health counts as stuck.
SLOW_START_S = 180.0
DOCKER_TIMEOUT_S = 8.0


def run_command():
    return ["docker", "run", "-d", "--rm", "--gpus", "all", "--name", CONTAINER,
            "-p", f"{PORT}:8000", IMAGE]


def health_ok(timeout=1.0):
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _docker(args, timeout=DOCKER_TIMEOUT_S):
    """(returncode, stdout, stderr); returncode None if docker is missing or hung."""
    try:
        proc = subprocess.run(["docker"] + args, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return None, "", "docker is not installed"
    except subprocess.TimeoutExpired:
        return None, "", f"docker {args[0]} timed out"
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def classify_docker_error(text):
    """Map docker CLI errors to (state, reason)."""
    lowered = text.lower()
    if "not installed" in lowered:
        return "docker_missing", "Docker is not installed"
    if "permission denied" in lowered:
        return "no_permission", "No permission to use Docker (add your user to the docker group)"
    if "cannot connect to the docker daemon" in lowered or "is the docker daemon running" in lowered:
        return "docker_down", "The Docker service is not running (sudo systemctl start docker)"
    if "timed out" in lowered:
        return "docker_down", "Docker is not responding"
    return "error", text.splitlines()[-1][:200] if text else "unknown Docker error"


def container_state():
    """
    (state, info): state is 'running', 'exited', 'created', ..., 'absent', or
    a docker error state; info has started_at / exit_code / reason.
    """
    code, out, err = _docker(["inspect", "-f",
                              "{{.State.Status}}|{{.State.StartedAt}}|{{.State.ExitCode}}", CONTAINER])
    if code == 0 and out:
        status, started_at, exit_code = (out.split("|") + ["", ""])[:3]
        return status, {"started_at": started_at, "exit_code": exit_code}
    text = err or out
    if code is not None and "no such object" in text.lower():
        return "absent", {}
    state, reason = classify_docker_error(text)
    return state, {"reason": reason}


def image_present():
    code, _out, _err = _docker(["image", "inspect", "--format", "{{.Id}}", IMAGE])
    return code == 0


def container_logs(lines=15):
    code, out, err = _docker(["logs", "--tail", str(lines), CONTAINER])
    return (out + ("\n" + err if err else "")).strip() if code == 0 else ""


class InferenceServerMonitor(QThread):
    """
    Polls the server every few seconds off the GUI thread and emits
    statusChanged(dict) on every change:
        state   ready | starting | slow | stopped | docker_down |
                no_permission | docker_missing | error | checking
        detail  human-readable reason
        managed True if it's our container (vs. another server on the port)
        since   time.time() the state began
    request_start() (any thread) starts or restarts the container.
    """

    statusChanged = pyqtSignal(dict)

    POLL_S = 2.0
    POLL_READY_S = 4.0

    def __init__(self, autostart=AUTOSTART):
        super().__init__()
        self.autostart = autostart
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._start_requested = False
        self._lock = threading.Lock()
        self._launch = None          # Popen of `docker run -d` (can take minutes if pulling)
        self._launch_started = 0.0
        self._last = None
        self._since = time.time()
        self._autostart_done = False
        self._start_issued_at = None  # when we last started it, for "ready after N s"
        self._last_error = None       # failed start, shown until the next click / success

    # -- control (any thread) -------------------------------------------
    def request_start(self):
        with self._lock:
            self._start_requested = True
        self._wake.set()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self.wait(int((DOCKER_TIMEOUT_S + 2) * 1000))

    # -- loop -----------------------------------------------------------
    def run(self):
        while not self._stop.is_set():
            try:
                status = self._check()
            except Exception as exc:  # never let the monitor die
                status = {"state": "error", "detail": f"status check failed: {exc}", "managed": False}
            self._emit(status)
            delay = self.POLL_READY_S if status.get("state") == "ready" else self.POLL_S
            self._wake.wait(delay)
            self._wake.clear()

    def _emit(self, status):
        key = (status.get("state"), status.get("detail"))
        if self._last is None or key[0] != self._last[0]:
            self._since = time.time()
        status["since"] = self._since
        if status.get("state") == "ready" and self._start_issued_at is not None:
            status["startup_s"] = round(time.time() - self._start_issued_at, 1)
            self._start_issued_at = None
        if key != self._last or status.get("state") in ("starting", "slow"):
            self._last = key
            self.statusChanged.emit(status)

    def _check(self):
        status = self._check_inner()
        if status.get("state") == "error" and status.get("managed"):
            self._last_error = status
        elif status.get("state") in ("ready", "starting"):
            self._last_error = None
        elif status.get("state") == "stopped" and self._last_error is not None:
            return self._last_error
        return status

    def _check_inner(self):
        with self._lock:
            start_requested, self._start_requested = self._start_requested, False
        if start_requested:
            self._last_error = None

        # A `docker run` we issued is still going (pulling the image, or slow daemon).
        if self._launch is not None:
            code = self._launch.poll()
            if code is None:
                waited = time.time() - self._launch_started
                detail = ("downloading the image (about 10 GB)…" if waited > 15
                          else "starting the container…")
                return {"state": "starting", "detail": detail, "managed": True}
            _out, err = self._launch.communicate()
            self._launch = None
            if code != 0:
                state, reason = classify_docker_error(err or "")
                if state == "error":
                    reason = _explain_run_error(err or "")
                return {"state": state, "detail": reason, "managed": True, "log": err}

        state, info = container_state()
        healthy = health_ok()

        if healthy:  # (a click while ready does nothing)
            managed = state == "running"
            detail = (f"{CONTAINER} on port {PORT}" if managed
                      else f"a server is already answering on port {PORT} (not started by this app)")
            self._autostart_done = True
            return {"state": "ready", "detail": detail, "managed": managed}

        if state in ("docker_missing", "docker_down", "no_permission", "error"):
            return {"state": state, "detail": info.get("reason", ""), "managed": False}

        want_start = start_requested or (self.autostart and not self._autostart_done)
        self._autostart_done = True

        if state == "running":
            if start_requested:
                # Clicked while it runs but doesn't answer: restart it.
                code, _out, err = _docker(["restart", CONTAINER], timeout=60)
                self._start_issued_at = time.time()
                if code != 0:
                    return {"state": "error", "detail": classify_docker_error(err)[1], "managed": True}
                return {"state": "starting", "detail": "restarting the container…", "managed": True}
            running_for = _seconds_since(info.get("started_at"))
            if running_for is not None and running_for > SLOW_START_S:
                return {"state": "slow", "detail": f"running {int(running_for)} s but not answering "
                                                   f"on port {PORT} (click to restart)",
                        "managed": True, "log": container_logs()}
            secs = f" ({int(running_for)} s)" if running_for is not None else ""
            return {"state": "starting", "detail": f"loading models{secs}…", "managed": True}

        if want_start:
            return self._start(state)

        if state == "absent":
            return {"state": "stopped", "detail": "not running (click to start)", "managed": False}
        exit_code = info.get("exit_code", "")
        return {"state": "stopped",
                "detail": f"container {state}" + (f" (exit code {exit_code})" if exit_code not in ("", "0") else "")
                          + " (click to start)",
                "managed": True, "log": container_logs()}

    def _start(self, state):
        self._start_issued_at = time.time()
        if state in ("exited", "created"):
            code, _out, err = _docker(["start", CONTAINER], timeout=60)
            if code != 0:
                return {"state": "error", "detail": _explain_run_error(err), "managed": True, "log": err}
            return {"state": "starting", "detail": "starting the container…", "managed": True}
        if shutil.which("docker") is None:
            return {"state": "docker_missing", "detail": "Docker is not installed", "managed": False}
        try:
            # Not tied to our lifetime on purpose: the container outlives the app.
            self._launch = subprocess.Popen(run_command(), stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, text=True,
                                            stdin=subprocess.DEVNULL)
        except OSError as exc:
            return {"state": "error", "detail": f"could not run docker: {exc}", "managed": False}
        self._launch_started = time.time()
        detail = "starting the container…" if image_present() else "downloading the image (about 10 GB)…"
        return {"state": "starting", "detail": detail, "managed": True}


def _explain_run_error(err):
    lowered = err.lower()
    if "port is already allocated" in lowered or "address already in use" in lowered:
        return f"port {PORT} is used by another program"
    if "could not select device driver" in lowered or ("nvidia" in lowered and "gpu" in lowered):
        return "Docker can't use the GPU (NVIDIA container toolkit missing or GPU busy)"
    if "is already in use by container" in lowered:
        return f"a container named {CONTAINER} already exists (docker rm {CONTAINER})"
    if "pull access denied" in lowered or "manifest unknown" in lowered:
        return f"image {IMAGE} not found"
    return err.strip().splitlines()[-1][:200] if err.strip() else "docker run failed"


def _seconds_since(docker_time):
    """Seconds since a Docker RFC 3339 timestamp (nanosecond precision), or None."""
    if not docker_time or docker_time.startswith("0001"):
        return None
    try:
        from datetime import datetime, timezone
        base = docker_time.rstrip("Z").split(".")[0]
        started = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        return max(0.0, time.time() - started.timestamp())
    except ValueError:
        return None
