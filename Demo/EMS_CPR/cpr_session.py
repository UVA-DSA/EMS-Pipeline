# Vendored verbatim from Wireless-CPR-Manikin (Python-EMS/visualizer/cpr_session.py @ 8ca523e).
# Keep in sync with that repo: change it there first, then copy it here.
"""
cpr_session.py

Session lifecycle (start/end, end-of-session log) and the American Red Cross
rate/depth feedback functions. Standalone -- no PyQt import, so it's
usable/testable without the GUI.

Feedback ranges (American Red Cross, 2022):
    rate  target = [100, 120] cpm
    depth target = [5, 6] cm = [50, 60] mm
"""

import csv
import os
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

RATE_TARGET_CPM = (100, 120)
DEPTH_TARGET_MM = (50, 60)   # 5-6 cm


def rate_feedback(rate_cpm: Optional[float]) -> Optional[str]:
    """"Go faster"/"Go slower"/"Doing great" against the Red Cross rate target, or None."""
    if not rate_cpm:
        return None
    lo, hi = RATE_TARGET_CPM
    if rate_cpm < lo:
        return "Go faster"
    if rate_cpm > hi:
        return "Go slower"
    return "Doing great"


def depth_feedback(depth_mm: Optional[float]) -> Optional[str]:
    """"Compress deeper"/"Too deep"/"Doing great" against the Red Cross depth target, or None."""
    if depth_mm is None:
        return None
    lo, hi = DEPTH_TARGET_MM
    if depth_mm < lo:
        return "Compress deeper"
    if depth_mm > hi:
        return "Too deep"
    return "Doing great"


@dataclass
class CompressionEvent:
    """One recorded compression: when, how deep, and the rate at that moment."""
    t_s: float
    depth_mm: float
    rate_cpm: Optional[float]


@dataclass
class SessionSummary:
    """Aggregate stats for one completed session, printed and saved as summary.txt."""
    session_id: str
    duration_s: float
    n_compressions: int
    mean_depth_mm: Optional[float]
    mean_rate_cpm: Optional[float]
    pct_depth_in_target: Optional[float]
    pct_rate_in_target: Optional[float]
    saved_to: str
    start_host_s: Optional[float] = None
    raw_log_path: Optional[str] = None


class SessionRecorder:
    """One CPR practice attempt: start -> compressions logged -> end.

    Independent of the BLE/Serial connection, and can host several
    sessions in a row without reconnecting.
    """

    def __init__(self, target_duration_s: Optional[float] = 60.0, out_dir: str = "./sessions",
                 raw_log_path: Optional[str] = None):
        self.target_duration_s = target_duration_s
        self.out_dir = out_dir
        self.raw_log_path = raw_log_path    # per-packet CSV covering this session, if logging
        self.session_id: Optional[str] = None
        self.start_s: Optional[float] = None
        self.compressions: List[CompressionEvent] = []

    def start(self, t_s: float) -> None:
        """Begin a session at t_s; clears any compressions from a prior run."""
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.start_s = t_s
        self.compressions = []

    def elapsed(self, t_s: float) -> float:
        """Seconds since start(), or 0 before start() is called."""
        return 0.0 if self.start_s is None else t_s - self.start_s

    def remaining(self, t_s: float) -> Optional[float]:
        """Seconds left in a timed session, or None for a manual-stop session."""
        if self.target_duration_s is None:
            return None
        return max(0.0, self.target_duration_s - self.elapsed(t_s))

    def is_due(self, t_s: float) -> bool:
        """True once a timed session has hit its target duration."""
        return self.target_duration_s is not None and self.elapsed(t_s) >= self.target_duration_s

    def record_compression(self, t_s: float, depth_mm: float, rate_cpm: Optional[float]) -> None:
        """Log one completed compression."""
        self.compressions.append(CompressionEvent(t_s, depth_mm, rate_cpm))

    def end(self, t_s: float) -> SessionSummary:
        """Close the session, compute the summary, and save it to disk."""
        depths = [c.depth_mm for c in self.compressions]
        rates = [c.rate_cpm for c in self.compressions if c.rate_cpm]
        n = len(self.compressions)
        in_depth = sum(1 for d in depths if DEPTH_TARGET_MM[0] <= d <= DEPTH_TARGET_MM[1])
        in_rate = sum(1 for r in rates if RATE_TARGET_CPM[0] <= r <= RATE_TARGET_CPM[1])
        session_dir = os.path.join(self.out_dir, self.session_id)

        summary = SessionSummary(
            session_id=self.session_id,
            duration_s=t_s - self.start_s,
            n_compressions=n,
            mean_depth_mm=statistics.mean(depths) if depths else None,
            mean_rate_cpm=statistics.mean(rates) if rates else None,
            pct_depth_in_target=(in_depth / n * 100) if n else None,
            pct_rate_in_target=(in_rate / len(rates) * 100) if rates else None,
            saved_to=session_dir,
            start_host_s=self.start_s,
            raw_log_path=self.raw_log_path,
        )
        self._save(session_dir, summary)
        self._print(summary)
        return summary

    def _save(self, session_dir: str, summary: SessionSummary) -> None:
        """Write compressions.csv (per-rep) and summary.txt (the same lines as _print)."""
        os.makedirs(session_dir, exist_ok=True)
        with open(os.path.join(session_dir, "summary.txt"), "w") as f:
            f.write(self._summary_text(summary))
        with open(os.path.join(session_dir, "compressions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s_since_start", "depth_mm", "rate_cpm"])
            for c in self.compressions:
                w.writerow([
                    round(c.t_s - self.start_s, 3),
                    round(c.depth_mm, 1),
                    round(c.rate_cpm, 1) if c.rate_cpm else "",
                ])

    def _summary_text(self, s: SessionSummary) -> str:
        lines = [
            f"Session {s.session_id}",
            f"duration        : {s.duration_s:.1f}s",
            f"compressions    : {s.n_compressions}",
            f"mean depth      : {s.mean_depth_mm:.1f} mm" if s.mean_depth_mm else "mean depth      : --",
            f"mean rate       : {s.mean_rate_cpm:.1f} cpm" if s.mean_rate_cpm else "mean rate       : --",
            f"depth in target : {s.pct_depth_in_target:.0f}%" if s.pct_depth_in_target is not None else "depth in target : --",
            f"rate in target  : {s.pct_rate_in_target:.0f}%" if s.pct_rate_in_target is not None else "rate in target  : --",
            f"saved to        : {s.saved_to}",
            f"start host time : {s.start_host_s:.3f} s (raw log host_ns / 1e9)" if s.start_host_s else "start host time : --",
            f"raw samples     : {s.raw_log_path}" if s.raw_log_path else "raw samples     : --",
        ]
        return "\n".join(lines) + "\n"

    def _print(self, s: SessionSummary) -> None:
        print(f"\n=== {self._summary_text(s)}")
