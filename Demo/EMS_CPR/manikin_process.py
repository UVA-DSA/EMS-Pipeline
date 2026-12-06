"""
The manikin process: link -> compression tracking -> GUI + smart glasses.

Runs as a spawned child of the GUI (GUI/manikin_stream.py), so a hung
Bluetooth stack can't freeze the GUI, and the GUI can always kill it.

    link (BLE / serial / simulator, EMS_CPR.manikin_link)
      -> plausibility check per sample
      -> CompressionTracker (Farjan's detector, with the saved calibration)
      -> GUI: batches of waveform samples, peaks, metrics, link status (mp.Queue)
      -> glasses: rate/depth via IO.cpr_engine, only while CPR is really happening

"Really happening" (VALID_*): the link is streaming, at least
VALID_MIN_STREAK compressions in a row, and plausible rate and depth. The
idle sensor, a single bump, or a stalled link never reach the glasses.

Rate is the median interval of the current set of compressions only (a set
ends after a gap longer than max(STREAK_GAP_S, 2.5 x the median interval)),
so after a pause for breaths it isn't mixed with the previous set.

With data collection on, everything is recorded to <data_path>/manikindata/.
"""

import asyncio
import csv
import json
import os
import queue
import signal
import statistics
import threading
import time
from collections import deque

try:
    from .cpr_tracking import (CompressionTracker, MIN_COMPRESSION_DEPTH_MM,
                               NORMAL_DISTANCE_BASELINE_MM)
    from .cpr_calibration import apply_to_tracker, load_latest
    from .manikin_link import make_link
except ImportError:
    from cpr_tracking import (CompressionTracker, MIN_COMPRESSION_DEPTH_MM,
                              NORMAL_DISTANCE_BASELINE_MM)
    from cpr_calibration import apply_to_tracker, load_latest
    from manikin_link import make_link

PLAUSIBLE_RANGE_MM = (1, 254)       # VL6180X: 0 and 255 are errors / out of range
VALID_MIN_STREAK = 3
VALID_RATE_CPM = (40.0, 200.0)
VALID_DEPTH_MM = (5.0, 90.0)
STREAK_GAP_S = 60.0 / VALID_RATE_CPM[0]  # slower than 40/min is not CPR
RATE_WINDOW = 8                          # intervals in the rate median
PUBLISH_INTERVAL_S = 0.5
GUI_FLUSH_INTERVAL_S = 0.04
STATUS_INTERVAL_S = 1.0
STOP_DEADLINE_S = 5.0

SIM_CALIBRATION = {
    "source": "sim", "device": "SIMULATOR", "baseline_mm": 92.0, "noise_mm": 0.5,
    "trigger_mm": MIN_COMPRESSION_DEPTH_MM, "unix_s": 0.0, "time": "", "app": "built-in",
}


def manikin_process_main(config, out_queue, stop_event):
    """Process entry point. config: dict, see ManikinRunner."""
    try:
        from Utils.process_guard import die_with_parent
        die_with_parent()
    except Exception:
        pass
    out_queue.cancel_join_thread()
    runner = ManikinRunner(config, out_queue, stop_event)
    try:
        asyncio.run(runner.main())
    except Exception as exc:
        import traceback
        traceback.print_exc()
        runner.send({"status": dict(runner.status_dict(), state="error", detail=f"manikin process crashed: {exc}")})
    print("[Manikin] process exiting")


class _Recorder:
    """CSV files under <data_path>/manikindata/ (one set per run)."""

    def __init__(self, directory, calibration):
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self._files = []
        self.samples = self._open("samples.csv", (
            "host_s", "arrival_ns", "device_ts_ms", "sequence", "range_mm",
            "rssi_dbm", "tx_drops", "connection", "plausible"))
        self.compressions = self._open("compressions.csv", (
            "host_s", "depth_mm", "rate_cpm", "streak", "total"))
        self.events = self._open("link_events.csv", ("unix_s", "state", "detail"))
        self.published = self._open("published.csv", ("unix_s", "rate_cpm", "depth_cm", "streak"))
        with open(os.path.join(directory, "calibration.json"), "w") as handle:
            json.dump(calibration, handle, indent=2)

    def _open(self, name, header):
        handle = open(os.path.join(self.directory, name), "w", newline="")
        writer = csv.writer(handle)
        writer.writerow(header)
        self._files.append(handle)
        return writer

    def flush(self):
        for handle in self._files:
            try:
                handle.flush()
            except OSError:
                pass

    def close(self):
        for handle in self._files:
            try:
                handle.close()
            except OSError:
                pass


class ManikinRunner:
    """
    config keys:
        source        "ble" | "serial" | "sim"
        ble_address   optional, pin one manikin
        serial_port   optional, else auto-detected
        sim_faults    optional, see SimulatedManikinLink
        save_enabled  record to <data_path>/manikindata/
        data_path     session data folder
        cpr_engine_path  optional override of the glasses feed log
    """

    def __init__(self, config, out_queue, stop_event):
        self.config = dict(config)
        self.source = self.config.get("source", "ble")
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.tracker = CompressionTracker()
        self.calibration, self.calibration_note = self._load_calibration()
        self.link = make_link(
            self.source, self.on_sample, self.on_status,
            ble_address=self.config.get("ble_address"),
            serial_port=self.config.get("serial_port"),
            sim_faults=self.config.get("sim_faults"),
        )
        self.publisher = None
        self.recorder = None

        self._samples = []        # (host_s, depth_mm or None) since last flush
        self._peaks = []          # (host_s, depth_mm) since last flush
        self._status_dirty = True
        self._last_status_sent = 0.0
        self._rx_times = deque()  # monotonic times of recent samples, for rx rate
        self._lost_marks = deque()  # (monotonic, lost total) for recent loss
        self._dropped_batches = 0

        self.streak = 0
        self._streak_intervals = deque(maxlen=RATE_WINDOW)
        self._last_peak_s = None
        self._valid = False
        self._last_publish = 0.0
        self._stopping = False

    # -- setup ----------------------------------------------------------
    def _load_calibration(self):
        if self.source == "sim":
            record = dict(SIM_CALIBRATION)
            note = "Simulator: built-in calibration"
        else:
            record = load_latest(self.source)
            if record is None:
                record = {
                    "source": self.source, "device": "", "baseline_mm": NORMAL_DISTANCE_BASELINE_MM,
                    "noise_mm": 0.5, "trigger_mm": MIN_COMPRESSION_DEPTH_MM, "unix_s": 0.0,
                    "time": "", "app": "default",
                }
                note = ("Not calibrated: using default baseline "
                        f"{NORMAL_DISTANCE_BASELINE_MM:.0f} mm. Calibrate in the manikin app.")
            else:
                note = ""
        apply_to_tracker(self.tracker, record)
        return record, note

    # -- link callbacks -------------------------------------------------
    def on_status(self, state, detail):
        print(f"[Manikin] {state}: {detail}")
        self._status_dirty = True
        if self.recorder is not None:
            self.recorder.events.writerow((round(time.time(), 3), state, detail))
        if state != "streaming":
            self._update_validity(time.time())

    def on_sample(self, sample):
        now_mono = time.monotonic()
        self._rx_times.append(now_mono)
        r = sample.range_mm
        plausible = r is not None and PLAUSIBLE_RANGE_MM[0] <= r <= PLAUSIBLE_RANGE_MM[1]
        if self.recorder is not None:
            self.recorder.samples.writerow((
                round(sample.host_s, 4), sample.arrival_ns, sample.device_ts_ms, sample.sequence,
                r, sample.rssi_dbm, sample.tx_drops, sample.connection, int(plausible)))
        if not plausible:
            self._samples.append((sample.host_s, None))
            return
        peak = self.tracker.feed(sample.host_s, float(r))
        self._samples.append((sample.host_s, self.tracker.depth_for_plot(float(r))))
        if peak is not None:
            self._on_compression(*peak)

    def _streak_timeout(self):
        if not self._streak_intervals:
            return STREAK_GAP_S
        return max(STREAK_GAP_S, 2.5 * statistics.median(self._streak_intervals))

    def _streak_alive(self, now):
        return self._last_peak_s is not None and now - self._last_peak_s <= self._streak_timeout()

    def _end_streak_if_stale(self, now):
        if self.streak and not self._streak_alive(now):
            self.streak = 0
            self._streak_intervals.clear()

    def streak_rate_cpm(self, now):
        self._end_streak_if_stale(now)
        if not self._streak_intervals:
            return None
        median = statistics.median(self._streak_intervals)
        return 60.0 / median if median > 0 else None

    def _on_compression(self, peak_s, depth_mm):
        if self._streak_alive(peak_s):
            self._streak_intervals.append(peak_s - self._last_peak_s)
        else:
            self.streak = 0
            self._streak_intervals.clear()
        self.streak += 1
        self._last_peak_s = peak_s
        self._peaks.append((peak_s, depth_mm))
        self.tracker.trim_peaks(peak_s - 30.0)  # the tracker keeps every peak otherwise
        rate = self.streak_rate_cpm(peak_s)
        if self.recorder is not None:
            self.recorder.compressions.writerow((
                round(peak_s, 4), round(depth_mm, 1), round(rate, 1) if rate else "",
                self.streak, self.tracker.compression_count))

    # -- metrics / validity ---------------------------------------------
    def metrics(self, now):
        rate = self.streak_rate_cpm(now)
        depth = self.tracker.display_depth_mm(now)
        return {
            "rate_cpm": round(rate, 1) if rate else None,
            "depth_mm": round(depth, 1) if depth is not None else None,
            "streak": self.streak,
            "total": self.tracker.compression_count,
            "valid": self._valid,
        }

    def _update_validity(self, now):
        rate = self.streak_rate_cpm(now)
        depth = self.tracker.display_depth_mm(now)
        valid = (
            self.link.state == "streaming"
            and self.streak >= VALID_MIN_STREAK
            and rate is not None and VALID_RATE_CPM[0] <= rate <= VALID_RATE_CPM[1]
            and depth is not None and VALID_DEPTH_MM[0] <= depth <= VALID_DEPTH_MM[1]
        )
        became_valid = valid and not self._valid
        self._valid = valid
        if valid and (became_valid or now - self._last_publish >= PUBLISH_INTERVAL_S):
            self._last_publish = now
            depth_cm = depth / 10.0
            if self.publisher is not None:
                self.publisher.publish(rate, depth_cm, self.streak)
            if self.recorder is not None:
                self.recorder.published.writerow((round(now, 3), round(rate, 1), round(depth_cm, 2), self.streak))

    # -- GUI messages ---------------------------------------------------
    def status_dict(self):
        now = time.monotonic()
        while self._rx_times and now - self._rx_times[0] > 2.0:
            self._rx_times.popleft()
        self._lost_marks.append((now, self.link.lost, self.link.received))
        while len(self._lost_marks) > 1 and now - self._lost_marks[0][0] > 10.0:
            self._lost_marks.popleft()
        _, lost0, rx0 = self._lost_marks[0]
        lost = self.link.lost - lost0
        got = self.link.received - rx0
        return {
            "state": self.link.state or "starting",
            "detail": self.link.detail,
            "source": self.source,
            "device": self.link.device,
            "connections": self.link.connection,
            "received": self.link.received,
            "lost": self.link.lost,
            "loss_pct": round(100.0 * lost / (lost + got), 1) if lost + got > 0 else None,
            "rx_hz": round(len(self._rx_times) / 2.0, 1),
            "rssi_dbm": self.link.rssi_dbm,
            "tx_drops": self.link.tx_drops,
            "released_stale": getattr(self.link, "released_stale", 0),
            "recording": self.recorder.directory if self.recorder is not None else "",
        }

    def calibration_dict(self):
        return dict(self.calibration, note=self.calibration_note)

    def send(self, message):
        try:
            self.out_queue.put_nowait(message)
        except queue.Full:
            self._dropped_batches += 1
        except Exception:
            pass

    def flush_to_gui(self, force_status=False):
        now = time.time()
        self._update_validity(now)
        message = {"t": now, "metrics": self.metrics(now)}
        if self._samples:
            message["samples"] = self._samples
            self._samples = []
        if self._peaks:
            message["peaks"] = self._peaks
            self._peaks = []
        mono = time.monotonic()
        if force_status or self._status_dirty or mono - self._last_status_sent >= STATUS_INTERVAL_S:
            message["status"] = self.status_dict()
            self._status_dirty = False
            self._last_status_sent = mono
        self.send(message)

    # -- main -----------------------------------------------------------
    def _request_stop(self):
        if self._stopping:
            return
        self._stopping = True
        # Last resort if a Bluetooth call refuses to return.
        timer = threading.Timer(STOP_DEADLINE_S, os._exit, (0,))
        timer.daemon = True
        timer.start()

    async def main(self):
        loop = asyncio.get_running_loop()
        try:
            loop.add_signal_handler(signal.SIGTERM, self._request_stop)
        except (NotImplementedError, RuntimeError):
            pass

        try:
            from IO.cpr_engine import CPRPublisher
        except ImportError:
            CPRPublisher = None
        if CPRPublisher is not None:
            self.publisher = CPRPublisher(self.config.get("cpr_engine_path"))

        if self.config.get("save_enabled") and self.config.get("data_path"):
            try:
                self.recorder = _Recorder(os.path.join(self.config["data_path"], "manikindata"),
                                          self.calibration_dict())
            except OSError as exc:
                print(f"[Manikin] recording disabled: {exc}")

        self.send({"calibration": self.calibration_dict()})
        link_task = asyncio.ensure_future(self.link.run())
        last_disk_flush = time.monotonic()
        try:
            while not self._stopping and not self.stop_event.is_set():
                if link_task.done():
                    # run() never returns normally; this is a bug or missing dependency.
                    exc = link_task.exception()
                    self.link.report("error", f"link stopped: {type(exc).__name__}: {exc}")
                    self.flush_to_gui(force_status=True)
                    print(f"[Manikin] link task ended: {exc!r}")
                    await asyncio.sleep(3.0)
                    link_task = asyncio.ensure_future(self.link.run())
                await asyncio.sleep(GUI_FLUSH_INTERVAL_S)
                self.flush_to_gui()
                if self.recorder is not None and time.monotonic() - last_disk_flush > 1.0:
                    self.recorder.flush()
                    last_disk_flush = time.monotonic()
        finally:
            self._request_stop()
            link_task.cancel()
            try:
                await asyncio.wait_for(link_task, 4.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
            self.link.report("stopped", "")
            self.flush_to_gui(force_status=True)
            if self.publisher is not None:
                self.publisher.close()
            if self.recorder is not None:
                self.recorder.close()
