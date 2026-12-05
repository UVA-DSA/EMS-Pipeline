import socket
import threading
import netifaces as ni
import time
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot


def get_local_ipv4():
    for interface in ni.interfaces():
        addresses = ni.ifaddresses(interface)
        if ni.AF_INET in addresses:
            for link in addresses[ni.AF_INET]:
                if 'addr' in link and not link['addr'].startswith('127.'):
                    return link['addr']
    return 'No local IPv4 found.'


def is_internet_available(host="8.8.8.8", port=53, timeout=3):
    # Per-socket timeout: socket.setdefaulttimeout() would change the default
    # for every socket the GUI process creates afterwards.
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class InternetCheckThread(QThread):
    internet_status_signal = pyqtSignal(bool)

    def __init__(self, check_interval=1, parent=None):
        super(InternetCheckThread, self).__init__(parent)
        self.check_interval = check_interval
        self.is_running = True
        self.prev_state = None
        self._stop_event = threading.Event()

    def run(self):
        while self.is_running:
            internet_avail = is_internet_available()
            if not self.is_running:
                break
            if(self.prev_state != internet_avail):
                self.internet_status_signal.emit(internet_avail)
            self.prev_state = internet_avail
            self._stop_event.wait(self.check_interval)  # returns at once on stop()

    def stop(self):
        self.is_running = False
        self._stop_event.set()
        self.wait(5000)  # at most one in-flight connect (3 s timeout)
