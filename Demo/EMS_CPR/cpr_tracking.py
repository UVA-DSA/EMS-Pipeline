# Vendored verbatim from Wireless-CPR-Manikin (Python-EMS/visualizer/cpr_tracking.py @ 87d0334).
# Keep in sync with that repo: change it there first, then copy it here.
"""Sample type, range-to-depth parsing and compression detection for the CPR manikin.

No Qt import: used by the standalone visualizer (cpr_data_visualizer.py), the
BLE reader (cpr_ble_central.py) and the CognitiveEMS panel (GUI/cpr_stream.py).
"""

import statistics
from collections import deque
from dataclasses import dataclass

NORMAL_DISTANCE_BASELINE_MM = 92.0  # fallback only; real baseline is measured at session start

# --- Compression detection tuning ---
CALIBRATION_SECONDS = 3.0        # Baseline measurement window.
CALIBRATION_NOISE_K = 5.0        # Prominence threshold multiplier (K * noise std dev).
MIN_COMPRESSION_DEPTH_MM = 12.0  # Minimum depth, floor for trigger threshold.
MIN_PEAK_INTERVAL_SECONDS = 0.40 # Minimum time between peaks (max ~150 cpm, noise filter).
RATE_HISTORY_SIZE = 8            # Peak intervals kept for median rate.
RATE_STALE_SECONDS = 3.0         # No peak in this time -> rate shows "--".
SMOOTHING_SAMPLES = 3            # Moving average window on raw range.


@dataclass(frozen=True)
class CPRDisplaySample:
    """One sample ready to plot: absolute depth already computed from baseline."""
    timestamp_s: float
    range_mm: float
    depth_mm: float
    sequence: int


def parse_pipe_line(line, baseline_mm):
    """Parse CSV line (timestamp_ns, range_mm, sequence) into CPRDisplaySample, or None on error."""
    values = line.strip().split(",")
    if len(values) < 3:
        return None

    timestamp_ns = int(values[0])
    range_mm = float(values[1])
    sequence = int(values[2])

    # Negative range indicates sensor error; skip rather than plot as depth 0.
    if range_mm < 0:
        return None

    depth_mm = max(0.0, baseline_mm - range_mm)
    return CPRDisplaySample(timestamp_ns / 1e9, range_mm, depth_mm, sequence)


class CompressionTracker:
    """Streaming peak/valley detector: a compression is confirmed once depth
    reverses by `trigger_mm` (prominence) from its running extreme, rather
    than requiring a return to a fixed baseline. See README "How Compressions
    Are Detected"."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear all state; called on connect or per new session to re-calibrate baseline."""
        self._calibration = []
        self.baseline_mm = None
        self.trigger_mm = MIN_COMPRESSION_DEPTH_MM
        self.noise_mm = 0.0
        self._recent = deque(maxlen=SMOOTHING_SAMPLES)
        self._recent_times = deque(maxlen=SMOOTHING_SAMPLES)

        # State machine: _direction = 1 (rising/peak-seeking), -1 (falling/valley-seeking).
        self._direction = None
        self._extreme_depth = None
        self._extreme_time = None
        self._last_valley_depth = None
        self._last_peak_s = None
        self._intervals = deque(maxlen=RATE_HISTORY_SIZE)  # Peak intervals for rate calc.

        self.peaks = deque()  # (time_s, depth_mm) tuples for plot markers.
        self.last_depth_mm = None
        self.compression_count = 0

    # -- status ---------------------------------------------------------
    @property
    def is_calibrating(self):
        """True until the resting baseline has been measured."""
        return self.baseline_mm is None

    def calibration_progress(self, sample_rate_hz=50.0):
        """Fraction (0-1) of CALIBRATION_SECONDS collected so far."""
        needed = max(2, int(CALIBRATION_SECONDS * sample_rate_hz))
        return min(1.0, len(self._calibration) / needed)

    # -- main entry -----------------------------------------------------
    def feed(self, timestamp_s, range_mm):
        """Process one sample. Returns (time, depth) when a compression is confirmed, else None.

        Prominence-based detection: when depth reverses by trigger_mm from its extreme,
        a peak (compression) or valley (recovery) is confirmed. Compression = peak - valley.
        """
        if range_mm is None or range_mm < 0:
            return None  # sensor error; skip

        self._recent.append(float(range_mm))
        smoothed = sum(self._recent) / len(self._recent)
        # Stamp the average at the centre of its window. Using the newest
        # sample's time would report every peak one sample period late.
        self._recent_times.append(timestamp_s)
        timestamp_s = sum(self._recent_times) / len(self._recent_times)

        if self.baseline_mm is None:
            # Calibration phase: collect quiet baseline.
            self._calibration.append((timestamp_s, smoothed))
            if self._calibration[-1][0] - self._calibration[0][0] >= CALIBRATION_SECONDS:
                self._finish_calibration()
            return None

        depth = self.baseline_mm - smoothed

        if self._direction is None:
            # First sample post-calibration: seed the state machine.
            self._direction = 1
            self._extreme_depth = depth
            self._extreme_time = timestamp_s
            self._last_valley_depth = depth
            return None

        if self._direction == 1:  # Rising (compressing).
            if depth > self._extreme_depth:
                # Update the running max (peak so far).
                self._extreme_depth = depth
                self._extreme_time = timestamp_s
                return None
            # Reversal: depth fell by trigger_mm, so peak is confirmed.
            if self._extreme_depth - depth >= self.trigger_mm:
                peak_depth, peak_time = self._extreme_depth, self._extreme_time
                self._direction = -1  # Now seeking valley.
                self._extreme_depth = depth
                self._extreme_time = timestamp_s
                return self._emit_compression(peak_time, peak_depth)
            return None

        # Falling (releasing). Running minimum is the valley.
        if depth < self._extreme_depth:
            self._extreme_depth = depth
            self._extreme_time = timestamp_s
            return None
        # Reversal: depth rose by trigger_mm, so valley is confirmed; ready for next peak.
        if depth - self._extreme_depth >= self.trigger_mm:
            self._last_valley_depth = self._extreme_depth
            self._direction = 1  # Now seeking peak.
            self._extreme_depth = depth
            self._extreme_time = timestamp_s
        return None

    # -- internals ------------------------------------------------------
    def _finish_calibration(self):
        """Compute baseline/noise/trigger from the calibration window and start detecting."""
        values = [v for _, v in self._calibration]
        # median/MAD instead of mean/std: robust to a hand resting on the chest during calibration.
        median = statistics.median(values)
        mad = statistics.median([abs(v - median) for v in values])
        noise = 1.4826 * mad or 0.5  # 0.5 mm floor: VL6180X reports integer mm

        self.baseline_mm = median
        self.noise_mm = noise
        self.trigger_mm = max(CALIBRATION_NOISE_K * noise, MIN_COMPRESSION_DEPTH_MM)

    def _emit_compression(self, peak_time, peak_depth):
        """Record a confirmed compression or reject as noise/repeat.

        Filters: depth >= MIN_COMPRESSION_DEPTH_MM (12mm) and interval >= MIN_PEAK_INTERVAL_SECONDS (0.4s).
        Returns (peak_time, depth) or None if rejected.
        """
        # Compression = peak minus the valley (recovery) point.
        depth = peak_depth - self._last_valley_depth
        interval = None if self._last_peak_s is None else (peak_time - self._last_peak_s)

        # Reject shallow compressions and too-close peaks (noise, bouncing).
        accepted = depth >= MIN_COMPRESSION_DEPTH_MM and (
            interval is None or interval >= MIN_PEAK_INTERVAL_SECONDS
        )
        if not accepted:
            return None

        # Record this peak: add interval to rate history, track depth, store for plot.
        if interval is not None:
            self._intervals.append(interval)
        self._last_peak_s = peak_time
        self.last_depth_mm = depth
        self.compression_count += 1
        self.peaks.append((peak_time, depth))
        return peak_time, depth

    # -- outputs --------------------------------------------------------
    def rate_cpm(self, now_s):
        """Median of recent intervals -- one missed/extra peak can't drag the
        number, and it goes stale instead of holding an old rate."""
        if self._last_peak_s is None or now_s - self._last_peak_s > RATE_STALE_SECONDS:
            return 0.0
        if not self._intervals:
            return 0.0
        median_interval = statistics.median(self._intervals)
        return 60.0 / median_interval if median_interval > 0 else 0.0

    def display_depth_mm(self, now_s):
        """Depth of the most recent accepted rep, or None once it's gone stale."""
        if self._last_peak_s is None or now_s - self._last_peak_s > RATE_STALE_SECONDS:
            return None
        return self.last_depth_mm

    def depth_for_plot(self, range_mm):
        """Absolute depth (baseline - range) for the plotted line; 0 for a sensor-error sample."""
        if range_mm < 0:
            return 0.0
        base = self.baseline_mm if self.baseline_mm is not None else NORMAL_DISTANCE_BASELINE_MM
        return max(0.0, base - range_mm)

    def trim_peaks(self, cutoff_s):
        """Drop peaks older than cutoff_s so the marker list tracks the visible plot window."""
        while self.peaks and self.peaks[0][0] < cutoff_s:
            self.peaks.popleft()
