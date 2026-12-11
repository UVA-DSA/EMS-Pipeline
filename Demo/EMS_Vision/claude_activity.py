"""
claude_activity.py

Cloud activity recognition with the Claude API. A few recent smart-glasses
frames (a short clip, oldest first) go to Claude, which names the EMS action
the wearer is doing now. Runs next to the local activity model (the inference
container); VideoMLClient picks what is shown per ACTIVITY_BACKENDS:

    local   the local model only (no API calls)
    cloud   Claude's label; nothing new is shown while no fresh, confident
            Claude result exists (the local model is used only if Claude is
            unavailable: no key, budget used up, repeated errors)
    hybrid  the local model; Claude is asked only while the local model is
            unsure (score below HYBRID_CALL_BELOW_CONFIDENCE, or no_action), and
            its answer is shown if confident. Costs ~1/4 of calling all the time.

Labels: the local model's 12 cardiac classes (same strings, so the HUD and
glasses feedback treat them the same), a few non-cardiac assessment steps the
local model doesn't know (stroke checks, vitals, ECG leads), and "other" with a
free-text name for any other clearly-EMS action.

Cost and latency choices:
  * Each call is independent: the instructions are fixed and prompt-cached;
    the per-call input is the clip (~180 tokens per 480x270 frame) plus a
    one-line summary of Claude's recent labels.
  * One request in flight at a time; a tick that finds one running is skipped,
    never queued. During a long steady step (same confident label several
    times) the rate drops to one call every STEADY_INTERVAL_S.
  * A per-session spending cap (estimated from response.usage) switches cloud
    recognition off once reached.
  * Structured output: the reply is JSON whose "action" can only be one of the
    labels, so there is nothing to clean up or re-ask.

Credentials: ANTHROPIC_API_KEY in Demo/.env (see Utils/env_config.py), the same
key the Claude protocol predictor uses.

Quick test from Demo/ on a recording (EMS_RECORD=1):
    python -m EMS_Vision.eval_cloud_activity ~/ems_recordings/<run> --max-calls 5
"""

import base64
import json
import os
import threading
import time
from collections import deque

import anthropic

from Utils.env_config import ENV_FILE, load_env_file


ACTIVITY_BACKENDS = ("local", "cloud", "hybrid")

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
DEFAULT_TIMEOUT_S = 6.0        # a reply later than this describes the past, not now
DEFAULT_MAX_RETRIES = 0        # a retry would arrive too late; the next tick asks again
DEFAULT_FRAMES = 3             # frames per call, evenly spread over DEFAULT_SPAN_S, newest last
DEFAULT_SPAN_S = 2.0
DEFAULT_INTERVAL_S = 0.0       # time between calls (0 = next call as soon as the reply arrives)
STEADY_INTERVAL_S = 2.0        # ... while the same confident label keeps coming back
STEADY_REPEATS = 3
STEADY_MIN_CONFIDENCE = 0.8
DEFAULT_STALE_S = 4.0          # results older than this (from the newest frame sent) are not shown
DEFAULT_MIN_CONFIDENCE = 0.5   # below this, hybrid shows the local model instead
DEFAULT_BUDGET_USD = 5.0       # per session (one VideoMLClient run); 0 = no cap
MAX_CONSECUTIVE_ERRORS = 5     # then cloud is treated as unavailable until a call succeeds
ERROR_BACKOFF_S = 10.0
HISTORY_LEN = 4                # previous Claude labels quoted in each request

NO_ACTION = "no_action"
OTHER = "other"

# label -> what it looks like from the wearer's head-mounted camera.
# The first 12 are the local model's classes (same strings, same meaning as the
# labelled demo recordings, ~/ems_recordings/README.md).
ACTIONS = {
    "no_action": "No EMS action: idle, looking around, walking somewhere other than to the patient, "
                 "standing by, talking without touching the patient, packing up or removing equipment.",
    "approach_patient": "Walking up to the patient (or manikin) and kneeling down, before touching them.",
    "check_responsiveness": "Checking if the patient responds: tapping or shaking the shoulders, or a flat "
                            "hand pressed on the chest or sternum (sternal rub), usually right after arriving.",
    "check_breathing": "Looking, listening and feeling for breathing: a hand on or near the face or mouth, "
                       "or a hand resting on the chest while the wearer looks at it. No pressing.",
    "check_pulse": "Fingers on the side of the neck (carotid pulse), or two fingers on the wrist.",
    "chest_compressions": "Hands interlocked (one on top of the other), arms straight, pressing rhythmically "
                          "on the center of the chest. The chest and hands move between frames.",
    "place_bvm": "Picking up the bag-valve-mask (a blue mask with a bag) and fitting the mask over the "
                 "patient's mouth and nose, until the first squeeze of the bag.",
    "ventilate_patient": "Squeezing the bag of a bag-valve-mask whose mask is sealed on the patient's face.",
    "turn_on_aed": "Opening the AED case or lid and pressing its power button.",
    "attach_defib_pads": "Taking the defibrillator pads out, peeling the backing, and sticking them on the "
                         "patient's bare chest, until the hands leave the pads.",
    "clear_patient": "AED pads are on and the wearer's hands are lifted off and held away from the patient "
                     "(not touching), while the AED analyses or before a shock.",
    "administer_shock_aed": "Reaching for and pressing the AED's shock button (flashing, often orange or "
                            "red), including holding it while the AED charges.",
    "check_facial_droop": "Stroke check: looking closely at the patient's face while they smile or show "
                          "their teeth, comparing the two sides of the mouth.",
    "check_arm_drift": "Stroke check: the patient holds both arms straight out in front, palms up, and the "
                       "wearer watches whether one arm drifts down (or holds and releases the arms).",
    "check_blood_pressure": "Wrapping a blood-pressure cuff around the upper arm, pumping the bulb or "
                            "starting an automatic monitor, listening with a stethoscope at the elbow, or "
                            "reading the gauge.",
    "apply_pulse_oximeter": "Clipping a pulse oximeter onto a fingertip, or reading its small display.",
    "check_blood_glucose": "Finger-stick glucose check: cleaning or pricking a fingertip, putting a drop of "
                           "blood on a test strip in a glucometer, or reading the glucometer.",
    "attach_ecg_leads": "Sticking ECG electrode stickers on the chest, arms or legs and clipping the lead "
                        "wires on (e.g. a 12-lead ECG), or looking at the ECG monitor's waveform.",
}
LOCAL_MODEL_ACTIONS = list(ACTIONS)[:12]
LABELS = list(ACTIONS) + [OTHER]

# Approximate USD per million tokens, for the session budget and logs only
# (input, output, cache read, cache write). Thinking tokens are billed as output.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
# Measured per call on the 11 demo runs (3 frames, cached instructions) and the
# typical reply time; used by eval_cloud_activity.py --dry-run for cost estimates.
TYPICAL_COST_PER_CALL_USD = {
    "claude-opus-5-5": 0.0044, "claude-opus-5": 0.0060, "claude-sonnet-5-5": 0.0023, "claude-haiku-5-5": 0.0001,
}
TYPICAL_LATENCY_S = 1.3

# Models where thinking can be turned off (faster first answer); on the others
# thinking is always on and `effort` is the only control.
THINKING_OFF_MODELS = {"claude-opus-5", "claude-haiku-5-5", "claude-sonnet-5"}
# Models that support the server-side refusal fallback (Haiku 5.5 does not).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-2", "claude-fable-5-1"}


def _action_list_text():
    return "\n".join(f"- {name}: {desc}" for name, desc in ACTIONS.items())


def build_system_prompt():
    # Must stay byte-identical between calls so it is served from the prompt
    # cache: no timestamps, counters or other per-call values in here.
    return f"""You are the activity-recognition component of a real-time decision-support system for EMS providers. The provider wears smart glasses with a forward-facing camera; a display in the glasses shows your answer while they work.

Each request holds a short clip from that camera: a few frames about one second apart, oldest first, each labelled with its time relative to the newest frame. The view is first-person: the hands you see are the wearer's. The patient is often a training manikin; treat it as a patient. Frames are small (480x270) and can be blurred by head movement.

Name the action the wearer is performing at the time of the NEWEST frame. Use the older frames for motion and context: pressing versus resting, squeezing the bag versus holding it, hands moving onto versus off the patient. When the newest frame is ambiguous, prefer the action that the clip as a whole shows is ongoing.

Actions:
{_action_list_text()}
- {OTHER}: the wearer is clearly doing a hands-on EMS task that none of the actions above describes. Put a short snake_case name for it in other_action (for example "apply_tourniquet"). Use {NO_ACTION} instead when nothing clinical is happening.

How to tell similar actions apart:
- check_pulse is fingers on the neck; check_breathing is a hand at the face or resting on the chest; check_responsiveness is tapping the shoulders or a flat hand pressed on the sternum. Only chest_compressions has interlocked hands pushing repeatedly.
- place_bvm ends at the first squeeze; after that it is ventilate_patient. Holding the bag-valve-mask without squeezing, after ventilating has started, is still ventilate_patient.
- attach_defib_pads covers handling and sticking the pads; once the hands come off the stuck pads it is clear_patient (if hands stay away) or the next action.
- turn_on_aed is the power button when the AED is first opened; administer_shock_aed is the shock button after the pads are on.
- Walking toward the patient is approach_patient; walking anywhere else is {NO_ACTION}.

The request may also say what you answered for the previous clips. Steps usually follow on from one another, but decide from the frames: do not repeat an earlier answer the frames no longer show.

Reply with:
- evidence: at most 15 words on what the frames show (hands, objects, motion) that decides the action.
- action: one label from the list (or {OTHER}).
- other_action: the snake_case name when action is {OTHER}, otherwise an empty string.
- confidence: your probability, between 0 and 1, that the action is right. Use lower values when the view is blurred, the hands are out of view, or two actions fit."""


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string", "description": "At most 15 words on what decides the action."},
        "action": {"type": "string", "enum": LABELS},
        "other_action": {"type": "string", "description": "snake_case name when action is 'other', else empty."},
        "confidence": {"type": "number", "description": "Probability between 0 and 1."},
    },
    "required": ["evidence", "action", "other_action", "confidence"],
    "additionalProperties": False,
}


def estimate_cost_usd(model, usage):
    """USD estimate for one response's usage (None if the model isn't priced)."""
    prices = PRICES_PER_MTOK.get(model)
    if prices is None or usage is None:
        return None
    p_in, p_out, p_read, p_write = prices
    tokens = (
        (usage.input_tokens or 0) * p_in
        + (usage.output_tokens or 0) * p_out
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * p_read
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * p_write
    )
    return tokens / 1e6


def _format_age(seconds):
    return "now" if abs(seconds) < 0.05 else f"{-seconds:+.1f} s"


class ClaudeActivityRecognizer:
    """
    recognizer = ClaudeActivityRecognizer()
    result = recognizer.classify([(t, jpeg_bytes), ...], history=[(age_s, label), ...])

    Frames are (time in seconds, JPEG bytes), oldest first. Returns a dict
    {label, action, other_action, confidence, evidence, latency_ms, cost_usd,
    usage} or None (API error, refusal, timeout; the reason is printed and kept
    in last_error).
    """

    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, timeout_s=DEFAULT_TIMEOUT_S,
                 max_retries=DEFAULT_MAX_RETRIES, client=None, log_prefix="[ClaudeActivity]"):
        self.model = model
        self.effort = effort
        self.log_prefix = log_prefix
        if client is None:
            load_env_file()
            if not os.environ.get("ANTHROPIC_API_KEY"):
                print(f"{log_prefix} ANTHROPIC_API_KEY is not set: add it to {ENV_FILE}")
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        self.client = client
        self._system = [{"type": "text", "text": build_system_prompt(),
                         "cache_control": {"type": "ephemeral"}}]
        self.last_error = None
        self.last_latency_ms = None

    def _request_kwargs(self):
        kwargs = {"output_config": {"effort": self.effort,
                                    "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}}}
        if self.model in THINKING_OFF_MODELS:
            kwargs["thinking"] = {"type": "disabled"}
        if self.model in FALLBACK_MODELS:
            # If the model declines on policy grounds, the API re-runs the
            # request on Anthropic's recommended fallback model.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        return kwargs

    @staticmethod
    def build_content(frames, history=None, local_hint=None):
        """User message content: the clip (each frame labelled with its age), then optional context."""
        t_newest = frames[-1][0]
        content = []
        for t, jpeg in frames:
            content.append({"type": "text", "text": f"Frame at {_format_age(t - t_newest)}:"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.standard_b64encode(jpeg).decode("ascii")}})
        notes = []
        if history:
            notes.append("Your answers for the previous clips (newest last): "
                         + ", ".join(f"{label} ({age:.0f} s ago)" for age, label in history) + ".")
        if local_hint:
            notes.append(f"A small on-device model trained on cardiac-arrest steps guesses: {local_hint}. "
                         "It is often wrong; trust the frames.")
        notes.append("What action is the wearer performing in the newest frame?")
        content.append({"type": "text", "text": "\n".join(notes)})
        return content

    def classify(self, frames, history=None, local_hint=None):
        if not frames:
            return None
        t0 = time.perf_counter()
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=2048,
                system=self._system,
                messages=[{"role": "user", "content": self.build_content(frames, history, local_hint)}],
                **self._request_kwargs(),
            )
        except anthropic.AuthenticationError:
            return self._fail(f"authentication failed: check ANTHROPIC_API_KEY in {ENV_FILE}", t0)
        except anthropic.RateLimitError:
            return self._fail("rate limited", t0)
        except anthropic.APITimeoutError:
            return self._fail("request timed out", t0)
        except anthropic.APIStatusError as e:
            return self._fail(f"API error {e.status_code}: {e.message}", t0)
        except anthropic.APIConnectionError as e:
            return self._fail(f"network error: {e}", t0)
        latency_ms = (time.perf_counter() - t0) * 1000
        self.last_latency_ms = latency_ms

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            return self._fail(f"request declined (category={category})", t0)
        if response.stop_reason == "max_tokens":
            return self._fail("reply cut off at max_tokens", t0)
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except ValueError:
            return self._fail(f"reply was not valid JSON: {text[:200]!r}", t0)

        action = data.get("action")
        if action not in LABELS:
            return self._fail(f"unknown action {action!r}", t0)
        other = str(data.get("other_action") or "").strip().lower().replace(" ", "_")
        try:
            confidence = min(max(float(data.get("confidence")), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.0
        self.last_error = None
        return {
            "label": other if action == OTHER and other else action,
            "action": action,
            "other_action": other,
            "confidence": confidence,
            "evidence": str(data.get("evidence") or "").strip(),
            "latency_ms": latency_ms,
            "cost_usd": estimate_cost_usd(self.model, response.usage),
            "usage": {
                "input": response.usage.input_tokens,
                "cache_read": getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
                "output": response.usage.output_tokens,
            },
            "model": response.model,
        }

    def _fail(self, reason, t0):
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        self.last_error = reason
        print(f"{self.log_prefix} {reason}")
        return None


def anthropic_key_available():
    load_env_file()
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


# Hybrid: Claude is asked only while the local model is unsure (no prediction yet,
# no_action, or score below HYBRID_CALL_BELOW_CONFIDENCE: also how actions it doesn't
# know, like stroke checks, look to it). Claude's answer replaces the local label
# when Claude is at least HYBRID_CLOUD_MIN_CONFIDENCE sure and either names an
# action the local model doesn't know, or the local model is still unsure and
# hasn't changed its mind since the frame Claude saw (Claude's replies are
# ~1.5-2 s old when shown, so at step changes the local model, with no lag, wins).
# On the 11 labelled demo runs, replayed offline: as accurate as asking Claude
# all the time (86.5% vs 86.6% with the fine-tuned local model) with ~1/5 of the
# calls: ~$0.11-0.19 per 3 minutes instead of ~$0.52 (Opus 5.5).
HYBRID_CALL_BELOW_CONFIDENCE = 0.6
HYBRID_CLOUD_MIN_CONFIDENCE = 0.6


def hybrid_needs_cloud(local):
    """True while the local model is unsure: worth asking Claude (hybrid backend)."""
    if not isinstance(local, dict) or not local.get("label"):
        return True
    if local.get("label") == NO_ACTION:
        return True
    try:
        return float(local.get("score")) < HYBRID_CALL_BELOW_CONFIDENCE
    except (TypeError, ValueError):
        return True


def choose_activity(backend, local, cloud, cloud_available, local_label_then=None):
    """
    What to show, per backend. local: the local model's activity dict (label,
    score) or None; cloud: CloudActivity.current() or None; local_label_then:
    the local label at the time of the newest frame Claude saw.
    Returns (activity dict with label/score/source, or None for "nothing new").
    """
    def from_cloud():
        return {"label": cloud["label"], "score": cloud["confidence"], "source": "cloud",
                "evidence": cloud.get("evidence")}

    def from_local():
        if not isinstance(local, dict):
            return None
        return dict(local, source="local")

    if backend == "local" or cloud is None and not cloud_available:
        return from_local()
    if backend == "cloud":
        if cloud is None:
            return None  # waiting for the first fresh reply
        if cloud["confidence"] < DEFAULT_MIN_CONFIDENCE:
            return {"label": "not confident", "score": cloud["confidence"], "source": "cloud"}
        return from_cloud()
    # hybrid
    if cloud is not None and cloud["confidence"] >= HYBRID_CLOUD_MIN_CONFIDENCE:
        local_label = local.get("label") if isinstance(local, dict) else None
        if cloud["label"] not in LOCAL_MODEL_ACTIONS:
            return from_cloud()
        if hybrid_needs_cloud(local) and local_label_then == local_label:
            return from_cloud()
    return from_local()


class LabelHistory:
    """(time, label) of recent local predictions, to ask "what did it say at time t?"."""

    def __init__(self, keep_s=10.0):
        self.keep_s = keep_s
        self._items = deque()

    def add(self, t, label):
        if not self._items or self._items[-1][1] != label:
            self._items.append((t, label))
        while len(self._items) > 1 and t - self._items[1][0] > self.keep_s:
            self._items.popleft()

    def at(self, t):
        label = None
        for ti, li in self._items:
            if ti > t:
                break
            label = li
        return label


class FrameBuffer:
    """Recent (time, JPEG) frames; picks an evenly spaced clip ending at the newest frame."""

    def __init__(self, keep_s=DEFAULT_SPAN_S + 1.0):
        self.keep_s = keep_s
        self._frames = deque()

    def add(self, t, jpeg):
        self._frames.append((t, jpeg))
        while self._frames and t - self._frames[0][0] > self.keep_s:
            self._frames.popleft()

    def clear(self):
        self._frames.clear()

    def clip(self, n=DEFAULT_FRAMES, span_s=DEFAULT_SPAN_S):
        """n frames nearest to newest - span_s ... newest (fewer, never repeated, if the buffer is short)."""
        if not self._frames:
            return []
        frames = list(self._frames)
        t_new = frames[-1][0]
        targets = [t_new - span_s * (n - 1 - i) / max(n - 1, 1) for i in range(n)]
        picked, used = [], set()
        for target in targets:
            i = min(range(len(frames)), key=lambda k: abs(frames[k][0] - target))
            if i not in used:
                used.add(i)
                picked.append(frames[i])
        return picked


class CloudActivity:
    """
    Live cloud recognition for VideoMLClient: feed every frame with add_frame();
    read the latest usable result with current(). Calls run on one background
    thread, at most one in flight.
    """

    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, timeout_s=DEFAULT_TIMEOUT_S,
                 n_frames=DEFAULT_FRAMES, span_s=DEFAULT_SPAN_S, interval_s=DEFAULT_INTERVAL_S,
                 stale_s=DEFAULT_STALE_S, budget_usd=DEFAULT_BUDGET_USD, recognizer=None):
        self.recognizer = recognizer or ClaudeActivityRecognizer(model=model, effort=effort, timeout_s=timeout_s)
        self.n_frames, self.span_s = n_frames, span_s
        self.interval_s, self.stale_s = interval_s, stale_s
        self.budget_usd = budget_usd
        self.buffer = FrameBuffer(keep_s=span_s + 1.0)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._job = None
        self._busy = False
        self._latest = None
        self._history = deque(maxlen=HISTORY_LEN)
        self._next_at = 0.0
        self._errors_in_a_row = 0
        self._retry_at = 0.0
        self.calls = 0
        self.failures = 0
        self.spent_usd = 0.0
        self.disabled_reason = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="ClaudeActivity", daemon=True)
        self._thread.start()

    # -- called from the video thread ------------------------------------
    def add_frame(self, t, jpeg, want=True, local_hint=None):
        """
        Buffer a frame (t = wall-clock seconds). If `want` (hybrid: the local
        model is unsure), start a call when one is due and none is running.
        """
        self.buffer.add(t, jpeg)
        if not want or self.disabled_reason or t < self._next_at or t < self._retry_at:
            return
        with self._lock:
            if self._busy:
                return  # skip this tick; never queue
            clip = self.buffer.clip(self.n_frames, self.span_s)
            if not clip:
                return
            self._busy = True
            self._job = (clip, local_hint)
            self._next_at = t + self._interval()
        self._wake.set()

    def current(self, now=None):
        """Latest result if it describes the last stale_s seconds, else None."""
        now = time.time() if now is None else now
        with self._lock:
            res = self._latest
        if res is None or now - res["frame_t"] > self.stale_s:
            return None
        return res

    def available(self):
        """False when cloud results can't be expected soon (disabled, or failing repeatedly)."""
        return self.disabled_reason is None and self._errors_in_a_row < MAX_CONSECUTIVE_ERRORS

    def status(self):
        state = self.disabled_reason or ("failing: " + (self.recognizer.last_error or "?")
                                         if not self.available() else "ok")
        return (f"cloud {self.recognizer.model} {state} | calls {self.calls} "
                f"failed {self.failures} | ~${self.spent_usd:.2f}")

    def close(self):
        self._running = False
        self._wake.set()

    # -- background thread -------------------------------------------------
    def _interval(self):
        hist = list(self._history)
        if len(hist) >= STEADY_REPEATS:
            recent = hist[-STEADY_REPEATS:]
            if len({h["label"] for h in recent}) == 1 and all(
                    h["confidence"] >= STEADY_MIN_CONFIDENCE for h in recent):
                return STEADY_INTERVAL_S
        return self.interval_s

    def _loop(self):
        while self._running:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None or not self._running:
                continue
            clip, local_hint = job
            frame_t = clip[-1][0]
            history = [(frame_t - h["frame_t"], h["label"]) for h in self._history]
            res = self.recognizer.classify(clip, history=history, local_hint=local_hint)
            with self._lock:
                self.calls += 1
                if res is None:
                    self.failures += 1
                    self._errors_in_a_row += 1
                    if self._errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                        self._retry_at = time.time() + ERROR_BACKOFF_S
                else:
                    self._errors_in_a_row = 0
                    res["frame_t"] = frame_t
                    res["received_at"] = time.time()
                    self._latest = res
                    self._history.append(res)
                    self.spent_usd += res.get("cost_usd") or 0.0
                    if self.budget_usd and self.spent_usd >= self.budget_usd:
                        self.disabled_reason = f"budget of ${self.budget_usd:.2f} used up"
                        print(f"{self.recognizer.log_prefix} {self.disabled_reason}; cloud recognition off")
                self._busy = False
