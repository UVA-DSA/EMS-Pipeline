"""
protocol_manager.py

Runs EMS protocol prediction in a background thread, with the same start/stop
interface as SpeechProcessManager. Two backends, chosen by
pipeline_config.protocol_backend:

    'claude'   - Claude API (EMS_Agent/claude_protocol_predictor.py)
    'tinybert' - local EMSTinyBERT model (EMS_Agent/Interface/EMSTinyBERTSystem.py)

Both produce the top-3 protocols with a confidence each, highest first. The
GUI protocol box shows all three; the video HUD and the smart glasses show
only the top one.

Usage in GUI.py:
    self.ProtocolManager = ProtocolManager()
    self.ProtocolManager.protocol_prediction.connect(self.UpdateProtocolBoxes)
    self.ProtocolManager.start()
    ...
    # Feed a transcript line to the model:
    self.ProtocolManager.feed_transcript(transcript_text)
    ...
    self.ProtocolManager.stop()
"""

import queue
import time
from PyQt5.QtCore import QThread, pyqtSignal

from IO.feedback_engine import FeedbackPublisher, format_feedback_text


# ── Lightweight transcript carrier ───────────────────────────────────────────
# EMSAgentInference expects queue items with a .transcript attribute.
# We also add stub fields that the evaluation branch reads so it doesn't crash
# even when pipeline_config.evaluation is False.

class TranscriptItem:
    """Minimal object that satisfies EMSAgentInference's queue item interface."""
    def __init__(self, transcript: str):
        self.transcript = transcript
        self.transcriptionDuration = 0
        self.confidence = 0.0


# ── Lightweight protocol result carrier ──────────────────────────────────────
# UpdateProtocolBoxes reads .protocol and .protocol_confidence from each item
# in the list it receives.

class ProtocolPrediction:
    """Wraps a single (protocol, confidence) pair for the GUI."""
    def __init__(self, protocol: str, confidence: float):
        self.protocol = protocol
        self.protocol_confidence = confidence
        self.intervention = ""   # stub — InterventionBox reads this


# ── Manager ──────────────────────────────────────────────────────────────────

class ProtocolManager:
    """
    Loads the protocol predictor in a background QThread and feeds it
    transcripts via a queue.  Emits protocol_prediction(list[ProtocolPrediction])
    for the GUI to display.

    Initialisation happens inside the thread's run() so the GUI stays
    responsive (the local model takes ~10 s to load).
    """

    def __init__(self):
        self._speech_queue: queue.Queue = queue.Queue(maxsize=100)
        self._thread = _ProtocolThread(self._speech_queue)
        print('[ProtocolManager] Initialized')

    # ── public API ────────────────────────────────────────────────────────────

    def start(self):
        print('[ProtocolManager] Starting...')
        self._thread.start()
        print('[ProtocolManager] Started')

    def stop(self):
        print('[ProtocolManager] Stopping...')
        self._thread.stop()
        # Unblock the queue.get() inside run()
        try:
            self._speech_queue.put_nowait('Kill')
        except queue.Full:
            pass
        print('[ProtocolManager] Stopped')

    def feed_transcript(self, transcript: str):
        """
        Call this every time a new transcript line arrives (from Whisper or
        Google STT).  Non-blocking — drops the item if the queue is full.
        """
        if not transcript or not transcript.strip():
            return
        try:
            self._speech_queue.put_nowait(TranscriptItem(transcript))
        except queue.Full:
            # Queue full means the model is behind; silently drop rather than block
            print('[ProtocolManager] Queue full, dropping transcript')

    @property
    def protocol_prediction(self):
        """PyQt signal — connect to UpdateProtocolBoxes."""
        return self._thread.protocol_prediction


# ── Predictor backends ────────────────────────────────────────────────────────
# Each loader returns a function: narrative -> [(protocol, confidence), ...]
# (top 3, highest first), or None if the backend could not be started.

WARMUP_TEXT = "patient unresponsive, possible cardiac arrest"


def _load_claude_predictor():
    try:
        from Utils import pipeline_config
        from EMS_Agent.claude_protocol_predictor import ClaudeProtocolPredictor
    except ImportError as e:
        print(f'[_ProtocolThread] Import error: {e} (is the `anthropic` package installed?)')
        return None

    predictor = ClaudeProtocolPredictor(
        model=getattr(pipeline_config, 'claude_protocol_model', 'claude-opus-5'),
        effort=getattr(pipeline_config, 'claude_protocol_effort', 'low'),
        timeout_s=getattr(pipeline_config, 'claude_protocol_timeout_s', 8.0),
    )
    print(f'[_ProtocolThread] Claude protocol predictor ready ({predictor.model})')

    # One warmup request: it checks the API key, and it puts the system prompt
    # and output schema into Anthropic's caches so the first real update is fast.
    if predictor.predict(WARMUP_TEXT):
        print(f'[_ProtocolThread] Warmup done in {predictor.last_latency_ms:.0f} ms — ready for transcripts')
    else:
        print('[_ProtocolThread] Warmup request failed (see message above); '
              'will keep trying on each transcript')
    return predictor.predict


def _load_tinybert_predictor():
    try:
        import time as _time
        from EMS_Agent.Interface.utils import AttrDict
        from EMS_Agent.Interface.default_sets import seed_everything
        from EMS_Agent.Interface.EMSTinyBERTSystem import EMSTinyBERT
        from Utils import pipeline_config
    except ImportError as e:
        print(f'[_ProtocolThread] Import error: {e}')
        return None

    seed_everything(3407)

    config = AttrDict({
        'max_len': 512,
        'fusion': None,
        'cls': 'fc',
        'backbone': 'nlpie/tiny-clinicalbert',
        'cluster': 'group',
        'attn': 'la',
        'graph': 'hetero',
    })
    model_date = pipeline_config.protocol_model_type  # e.g. 'DKEC-TinyClinicalBERT'

    try:
        t0 = _time.time()
        model = EMSTinyBERT(config, model_date)
        print(f'[_ProtocolThread] Model loaded in {_time.time()-t0:.1f}s')

        # Warmup pass so first real inference isn't slow
        model(WARMUP_TEXT)
        print('[_ProtocolThread] Warmup done — ready for transcripts')
    except Exception as e:
        print(f'[_ProtocolThread] Failed to load model: {e}')
        import traceback; traceback.print_exc()
        return None

    def predict(narrative):
        protocol_arr, prob_arr, _one_hot, _logits = model(narrative)
        return [(str(p), float(c)) for p, c in zip(protocol_arr, prob_arr)]

    return predict


# ── Background thread ─────────────────────────────────────────────────────────

class _ProtocolThread(QThread):
    # Emits a list of ProtocolPrediction objects (top-3), matching what
    # UpdateProtocolBoxes expects.
    protocol_prediction = pyqtSignal(list)

    def __init__(self, speech_queue: queue.Queue):
        super().__init__()
        self._speech_queue = speech_queue
        self._running = True
        self._feedback_publisher = FeedbackPublisher()
        print('[_ProtocolThread] Initialized')

    def stop(self):
        print('[_ProtocolThread] Stopping...')
        self._running = False
        self.quit()
        self.wait(5000)
        self._feedback_publisher.close()
        print('[_ProtocolThread] Stopped')

    def _drain_pending(self):
        """Transcripts that queued up while the last prediction ran, oldest first."""
        items = []
        while True:
            try:
                items.append(self._speech_queue.get_nowait())
            except queue.Empty:
                return items

    def run(self):
        from Utils import pipeline_config
        backend = str(getattr(pipeline_config, 'protocol_backend', 'tinybert')).lower()
        print(f'[_ProtocolThread] Started — loading protocol predictor (backend: {backend})...')

        if backend == 'claude':
            predict = _load_claude_predictor()
        elif backend == 'tinybert':
            predict = _load_tinybert_predictor()
        else:
            print(f"[_ProtocolThread] Unknown protocol_backend {backend!r} "
                  f"(expected 'claude' or 'tinybert')")
            predict = None

        if predict is None:
            print('[_ProtocolThread] Protocol prediction will not be available.')
            return

        # Accumulate transcript lines into a growing narrative, exactly like
        # the original EMSAgentInference does.
        narrative = ""

        # ── Inference loop ─────────────────────────────────────────────────────
        while self._running:
            try:
                received = self._speech_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            # Fold in everything else that arrived while the last prediction was
            # running, so we predict once on the latest narrative instead of
            # working through a backlog of stale ones (an API call can take
            # longer than the gap between transcript lines).
            batch = [received] + self._drain_pending()
            if any(item == 'Kill' for item in batch):
                print('[_ProtocolThread] Kill signal received')
                break

            if not self._running:
                break

            new_text = " ".join(item.transcript.strip() for item in batch
                                if item.transcript and item.transcript.strip())
            if not new_text:
                continue

            narrative = (narrative + " " + new_text).strip()

            print(f'[_ProtocolThread] Running inference on narrative ({len(narrative)} chars)...')
            try:
                t0 = time.time()
                predictions = predict(narrative)
                print(f'[_ProtocolThread] Inference done in {(time.time()-t0)*1000:.0f}ms')
            except Exception as e:
                print(f'[_ProtocolThread] Inference error: {e}')
                import traceback; traceback.print_exc()
                continue

            if not self._running:
                break
            if not predictions:
                continue   # keep showing the previous prediction

            for prot, conf in predictions:
                print(f'[_ProtocolThread]   {prot}, {conf:.2f}')

            # Top-3 for the GUI protocol box (the HUD takes the first one)
            top3 = [ProtocolPrediction(str(prot), float(conf)) for prot, conf in predictions]
            self.protocol_prediction.emit(top3)

            # Only the most likely protocol goes to the smart glasses
            top_protocol = format_feedback_text(
                top3[0].protocol,
                top3[0].protocol_confidence,
            )
            if top_protocol:
                if self._feedback_publisher.publish_protocol(top_protocol):
                    print(
                        f"[_ProtocolThread] Published protocol feedback: "
                        f"{top_protocol}"
                    )

        print('[_ProtocolThread] Exiting')
