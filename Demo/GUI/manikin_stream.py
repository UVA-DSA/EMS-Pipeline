"""
GUI side of the CPR manikin: starts EMS_CPR.manikin_process in a spawned
child and turns its queue messages into Qt signals.

The child owns the Bluetooth/serial link, so a stuck Bluetooth stack can
never freeze the GUI; stop() always returns within a few seconds (graceful
stop, then SIGTERM, then SIGKILL).
"""

import multiprocessing as mp
import queue
import time

from PyQt5.QtCore import QObject, QThread, pyqtSignal

from EMS_CPR.manikin_process import manikin_process_main

SOURCE_LABELS = {
    "ble": "Bluetooth",
    "serial": "Arduino (USB)",
    "sim": "Simulator",
}


class _QueueReader(QThread):
    message = pyqtSignal(dict)

    def __init__(self, data_queue):
        super().__init__()
        self.data_queue = data_queue
        self.is_running = True

    def run(self):
        while self.is_running:
            try:
                item = self.data_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break
            if isinstance(item, dict):
                self.message.emit(item)

    def stop(self):
        self.is_running = False
        self.wait(2000)


class ManikinStreamManager(QObject):
    """
    Signals (delivered on the GUI thread):
        statusChanged(dict)       link state, see ManikinRunner.status_dict
        calibrationLoaded(dict)   the calibration in use (+ "note")
        dataReceived(dict)        {"samples", "peaks", "metrics", "t"}
    """

    statusChanged = pyqtSignal(dict)
    calibrationLoaded = pyqtSignal(dict)
    dataReceived = pyqtSignal(dict)

    def __init__(self, source, data_path="", save_enabled=False, serial_port=None,
                 ble_address=None, sim_faults=None):
        super().__init__()
        self.source = source
        self.config = {
            "source": source,
            "data_path": data_path,
            "save_enabled": bool(save_enabled),
            "serial_port": serial_port,
            "ble_address": ble_address,
            "sim_faults": sim_faults,
        }
        self.ctx = mp.get_context("spawn")
        self.data_queue = self.ctx.Queue(maxsize=100)
        self.stop_event = self.ctx.Event()
        self.process = None
        self.reader = _QueueReader(self.data_queue)
        self.reader.message.connect(self._dispatch)

    def start(self):
        self.process = self.ctx.Process(
            target=manikin_process_main,
            args=(self.config, self.data_queue, self.stop_event),
            daemon=True,
            name="ManikinProcess",
        )
        self.process.start()
        self.reader.start()
        print(f"[ManikinStream] started ({self.source}), PID {self.process.pid}")

    def stop(self):
        """Safe from any thread; returns within ~7 s even if the child hangs."""
        started = time.monotonic()
        self.stop_event.set()
        proc = self.process
        if proc is not None:
            proc.join(timeout=4.0)
            if proc.is_alive():
                print("[ManikinStream] process didn't stop, terminating…")
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                print("[ManikinStream] process still alive, killing…")
                proc.kill()
                proc.join(timeout=1.0)
        self.reader.stop()
        print(f"[ManikinStream] stopped ({time.monotonic() - started:.1f}s)")

    def _dispatch(self, message):
        if "calibration" in message:
            self.calibrationLoaded.emit(message["calibration"])
        if "status" in message:
            self.statusChanged.emit(message["status"])
        if "samples" in message or "peaks" in message or "metrics" in message:
            self.dataReceived.emit(message)
