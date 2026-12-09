"""
Sample sources for the CPR manikin, all with the same interface:

    BleManikinLink       wireless manikin (XIAO nRF52840 + VL6180X, BLE notifications)
    SerialManikinLink    Arduino + VL6180X over USB serial (arduino/vl6180_cpr_depth)
    SimulatedManikinLink fake manikin for testing without hardware

A link runs inside the manikin process's asyncio loop until cancelled. It
calls on_sample(ManikinSample) for every reading and on_status(state, detail)
whenever the connection state changes. It never gives up: every failure is
reported and retried with backoff (0.5, 1, 2, 4, 5, 5, ... s).

States: searching, connecting, waiting, streaming, stalled, reconnecting,
adapter_off, error. Only "streaming" means data is flowing.

BLE robustness (see README "Manikin connection"):
- Heartbeat: the firmware (Wireless-CPR-Manikin @87d0334 and later) hangs up
  on an app that doesn't write its keepalive characteristic at least every
  6 s; we write it every KEEPALIVE_S from connect until teardown. Older
  firmware without the characteristic still works (logged once, then skipped).
- Stale connections: if a previous run crashed, BlueZ can still hold the
  connection, and the node (one connection at a time) stops advertising, so
  no scan finds it. On start, and after repeated failed searches, we ask
  BlueZ over D-Bus for a connected device with our service/name and
  disconnect it.
- Stall watchdog: a connection that stops delivering data is shown as
  "stalled" after STALL_WARN_S and torn down after STALL_RECONNECT_S, before
  the firmware's 4 s supervision timeout would notice.
- Every bleak call has a timeout, so a hung BlueZ call can't freeze the link.
- Reconnects match the last device's address first (no need to wait for its
  service UUID in the advertisement).
- Bluetooth off / no adapter / bluetoothd not running is detected and shown
  as "adapter_off" instead of a generic error, and polled until it's back.
"""

import asyncio
import glob
import math
import os
import random
import struct
import termios
import time
import tty
from collections import deque, namedtuple

try:  # package import (EMS_CPR.manikin_link)
    from .cpr_depth_reader import parse_arduino_line
except ImportError:  # run from this folder
    from cpr_depth_reader import parse_arduino_line


ManikinSample = namedtuple(
    "ManikinSample",
    "host_s range_mm sequence arrival_ns device_ts_ms rssi_dbm tx_drops connection",
)

# Must match the firmware (firmware/src/ble_comm.c in Wireless-CPR-Manikin).
SERVICE_UUID = "2ed86a94-a463-4cbd-8bd6-f0824bf8918d"
SAMPLE_UUID = "f523630c-ec40-4425-92b3-ae69f4a43bb1"
KEEPALIVE_UUID = "4a788e6d-3e08-4f25-8b66-7364c9ca45c6"  # any write = heartbeat
KEEPALIVE_S = 2.0  # the node disconnects after 6 s without one
DEVICE_NAME_PREFIX = "Wireless_CPR_Node"
PACKET_FMT = "<IIBbB"  # seq u32, device_ts_ms u32, range_mm u8, rssi_dbm i8, tx_drops u8
PACKET_LEN = struct.calcsize(PACKET_FMT)  # 11; calibration firmware appends 2 bytes

STALL_WARN_S = 1.0
STALL_RECONNECT_S = 2.5
FIRST_DATA_TIMEOUT_S = 4.0
STABLE_SESSION_S = 5.0  # a session this long resets the retry backoff


class LinkLost(Exception):
    """The current connection is gone; reconnect."""


class Backoff:
    STEPS = (0.5, 1.0, 2.0, 4.0, 5.0)

    def __init__(self, steps=None):
        self.steps = tuple(steps or self.STEPS)
        self._i = 0

    def reset(self):
        self._i = 0

    def next(self):
        delay = self.steps[min(self._i, len(self.steps) - 1)]
        self._i += 1
        return delay


class DeviceClock:
    """Converts device timestamps (ms since boot) to host time (seconds).

    From Wireless-CPR-Manikin cpr_ble_central.py: packets arrive in bursts,
    one per BLE connection event, so arrival time is a poor sample time.
    arrival - device_time = clock offset + delay, and the delay is never
    negative, so the smallest value over the last 500 samples (10 s) is the
    best offset estimate. Never steps backwards.
    """

    WINDOW_SAMPLES = 500

    def __init__(self):
        self._offsets = deque(maxlen=self.WINDOW_SAMPLES)
        self._last_device_s = None
        self._last_host_s = 0.0

    def reset(self):
        self._offsets.clear()
        self._last_device_s = None
        self._last_host_s = 0.0

    def to_host_s(self, device_ts_ms, arrival_s):
        device_s = device_ts_ms / 1000.0
        if self._last_device_s is not None and device_s < self._last_device_s:
            self.reset()  # device rebooted (or the uptime counter wrapped)
        self._last_device_s = device_s
        self._offsets.append(arrival_s - device_s)
        self._last_host_s = max(device_s + min(self._offsets), self._last_host_s + 1e-6)
        return self._last_host_s


class ManikinLink:
    source = ""
    first_data_timeout_s = FIRST_DATA_TIMEOUT_S

    def __init__(self, on_sample, on_status):
        self._on_sample = on_sample
        self._on_status = on_status
        self.state = None
        self.detail = ""
        self.device = ""
        self.connection = 0      # connections made so far
        self.received = 0        # samples delivered
        self.lost = 0            # samples missing according to sequence numbers
        self.rssi_dbm = None
        self.tx_drops = None
        self.backoff = Backoff()
        self._last_seq = None
        self._last_rx = 0.0
        self._streaming = False

    # -- for subclasses -------------------------------------------------
    def report(self, state, detail=""):
        if state == self.state and detail == self.detail:
            return
        self.state = state
        self.detail = detail
        try:
            self._on_status(state, detail)
        except Exception as exc:
            print(f"[ManikinLink] status callback failed: {exc}")

    def _begin_connection(self, device):
        self.device = device
        self.connection += 1
        self._last_seq = None
        self._streaming = False
        self._last_rx = time.monotonic()

    def _deliver(self, sample):
        self._last_rx = time.monotonic()
        seq = sample.sequence
        if self._last_seq is not None:
            gap = seq - self._last_seq
            if 1 < gap < 1000:
                self.lost += gap - 1
        self._last_seq = seq
        self.received += 1
        if not self._streaming:
            self._streaming = True
        try:
            self._on_sample(sample)
        except Exception as exc:
            print(f"[ManikinLink] sample callback failed: {exc}")

    async def _supervise(self, lost_event, lost_reason):
        """Watch the open connection; returns only by raising LinkLost."""
        started = time.monotonic()
        while True:
            try:
                await asyncio.wait_for(lost_event.wait(), 0.2)
            except asyncio.TimeoutError:
                pass
            if lost_event.is_set():
                raise LinkLost(lost_reason[0] or "connection lost")
            now = time.monotonic()
            if not self._streaming:
                self.report("waiting", f"{self.device}: connected, waiting for data")
                if now - started > self.first_data_timeout_s:
                    raise LinkLost(f"no data within {self.first_data_timeout_s:.0f} s of connecting")
                continue
            silent = now - self._last_rx
            if silent > STALL_RECONNECT_S:
                raise LinkLost(f"no data for {silent:.1f} s")
            if silent > STALL_WARN_S:
                self.report("stalled", f"{self.device}: no data for over {STALL_WARN_S:.0f} s")
            else:
                self.report("streaming", self.device)
                if now - started > STABLE_SESSION_S:
                    self.backoff.reset()

    async def run(self):
        raise NotImplementedError


# ---------------------------------------------------------------- BLE ---

def classify_ble_error(exc):
    """(state, short reason) for a bleak/BlueZ exception."""
    name = type(exc).__name__
    text = str(exc) or name
    lowered = text.lower()
    if any(s in lowered for s in ("not powered", "notready", "no bluetooth adapter",
                                  "adapter", "rfkill", "serviceunknown")):
        return "adapter_off", "Bluetooth is off or unavailable"
    if isinstance(exc, asyncio.TimeoutError) or "timeout" in lowered or "timed out" in lowered:
        return "reconnecting", "timed out"
    if "inprogress" in lowered or "in progress" in lowered:
        return "reconnecting", "Bluetooth busy (operation in progress)"
    if name == "BleakCharacteristicNotFoundError":
        return "error", "manikin firmware has no sample characteristic (wrong firmware?)"
    if name == "BleakDeviceNotFoundError" or "not found" in lowered:
        return "reconnecting", "device not found"
    return "reconnecting", f"{name}: {text}"[:160]


async def _bluez_call(bus, path, interface, member, signature="", body=None, timeout=2.0):
    from dbus_fast import Message, MessageType

    reply = await asyncio.wait_for(bus.call(Message(
        destination="org.bluez", path=path, interface=interface, member=member,
        signature=signature, body=body or [])), timeout)
    if reply.message_type == MessageType.ERROR:
        raise RuntimeError(f"{reply.error_name}: {reply.body[0] if reply.body else ''}")
    return reply


async def bluez_snapshot(timeout=2.0):
    """(bus, managed objects) from BlueZ. Caller must bus.disconnect()."""
    from dbus_fast import BusType
    from dbus_fast.aio import MessageBus

    bus = await asyncio.wait_for(MessageBus(bus_type=BusType.SYSTEM).connect(), timeout)
    try:
        reply = await _bluez_call(bus, "/", "org.freedesktop.DBus.ObjectManager",
                                  "GetManagedObjects", timeout=timeout)
    except BaseException:
        bus.disconnect()
        raise
    return bus, reply.body[0]


def _prop(props, key, default=None):
    value = props.get(key)
    return default if value is None else getattr(value, "value", value)


async def bluez_adapter_state():
    """'ok', 'off', 'missing', 'service_down', or 'unknown' (can't tell)."""
    try:
        bus, objects = await bluez_snapshot()
    except Exception as exc:
        text = str(exc)
        if "ServiceUnknown" in text or "org.bluez" in text and "not" in text.lower():
            return "service_down"
        return "unknown"
    bus.disconnect()
    adapters = [ifaces["org.bluez.Adapter1"] for ifaces in objects.values()
                if "org.bluez.Adapter1" in ifaces]
    if not adapters:
        return "missing"
    return "ok" if any(_prop(a, "Powered", False) for a in adapters) else "off"


def _is_our_device(props, address=None):
    if address and str(_prop(props, "Address", "")).upper() == address.upper():
        return True
    uuids = [str(u).lower() for u in (_prop(props, "UUIDs", []) or [])]
    if SERVICE_UUID in uuids:
        return True
    name = str(_prop(props, "Name", "") or _prop(props, "Alias", "") or "")
    return name.startswith(DEVICE_NAME_PREFIX)


async def bluez_release_stale(address=None):
    """Disconnect any manikin BlueZ still holds connected. Returns released addresses."""
    released = []
    try:
        bus, objects = await bluez_snapshot()
    except Exception:
        return released
    try:
        for path, ifaces in objects.items():
            props = ifaces.get("org.bluez.Device1")
            if not props or not _prop(props, "Connected", False):
                continue
            if not _is_our_device(props, address):
                continue
            try:
                await _bluez_call(bus, path, "org.bluez.Device1", "Disconnect", timeout=4.0)
                released.append(str(_prop(props, "Address", path)))
            except Exception as exc:
                print(f"[ManikinLink] could not release {path}: {exc}")
    finally:
        bus.disconnect()
    return released


class BleManikinLink(ManikinLink):
    source = "ble"
    SCAN_S = 4.0
    CONNECT_TIMEOUT_S = 10.0
    RELEASE_EVERY_FAILED_SEARCHES = 3

    def __init__(self, on_sample, on_status, address=None):
        super().__init__(on_sample, on_status)
        self.address = address  # pinned, or learned on first connect
        self._clock = DeviceClock()
        self.released_stale = 0

    async def _release_stale(self, why):
        released = await bluez_release_stale(self.address)
        if released:
            self.released_stale += len(released)
            print(f"[ManikinLink] released stale BLE connection(s) {released} ({why})")
            await asyncio.sleep(1.0)  # let the node restart advertising
        return released

    async def run(self):
        from bleak import BleakClient, BleakScanner  # noqa: F401  (fail early if missing)

        await self._release_stale("startup")
        failed_searches = 0
        while True:
            adapter = await bluez_adapter_state()
            if adapter in ("off", "missing", "service_down"):
                self.report("adapter_off", {
                    "off": "Bluetooth is turned off",
                    "missing": "no Bluetooth adapter found",
                    "service_down": "Bluetooth service (bluetoothd) is not running",
                }[adapter])
                await asyncio.sleep(2.0)
                continue

            if failed_searches == 0:  # afterwards keep showing "not found"
                if self.connection == 0 and not self.address:
                    self.report("searching", "looking for the manikin")
                else:
                    self.report("reconnecting", f"looking for {self.address or 'the manikin'}")

            try:
                device = await self._find()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state, reason = classify_ble_error(exc)
                self.report(state, f"scan failed: {reason}")
                await asyncio.sleep(self.backoff.next())
                continue

            if device is None:
                failed_searches += 1
                if failed_searches % self.RELEASE_EVERY_FAILED_SEARCHES == 0:
                    await self._release_stale("not advertising")
                self.report("reconnecting" if self.connection else "searching",
                            "manikin not found: is it on and in range?")
                await asyncio.sleep(0.5)  # the scan itself was the wait
                continue
            failed_searches = 0

            try:
                await self._session(device)
            except asyncio.CancelledError:
                raise
            except LinkLost as exc:
                self.report("reconnecting", str(exc))
            except Exception as exc:
                state, reason = classify_ble_error(exc)
                self.report(state, reason)
            await asyncio.sleep(self.backoff.next())

    async def _find(self):
        from bleak import BleakScanner

        address = (self.address or "").upper()

        def match(device, adv):
            if address and device.address.upper() == address:
                return True
            if SERVICE_UUID in [u.lower() for u in (adv.service_uuids or [])]:
                return True
            name = adv.local_name or device.name or ""
            return name.startswith(DEVICE_NAME_PREFIX)

        return await asyncio.wait_for(
            BleakScanner.find_device_by_filter(match, timeout=self.SCAN_S), self.SCAN_S + 3.0)

    async def _session(self, device):
        from bleak import BleakClient

        lost = asyncio.Event()
        reason = [""]

        def on_disconnect(_client):
            reason[0] = "manikin disconnected"
            lost.set()

        self.report("connecting", device.address)
        heartbeat = None
        client = BleakClient(device, disconnected_callback=on_disconnect,
                             services=[SERVICE_UUID], timeout=self.CONNECT_TIMEOUT_S)
        try:
            await asyncio.wait_for(client.connect(), self.CONNECT_TIMEOUT_S + 2.0)
            self.address = device.address
            self._clock.reset()
            self._begin_connection(device.address)
            # The node's 6 s heartbeat timer starts at connect, so beat before subscribing.
            heartbeat = asyncio.ensure_future(self._keepalive(client))
            await asyncio.wait_for(client.start_notify(SAMPLE_UUID, self._on_notify), 5.0)
            await self._supervise(lost, reason)
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
            await self._teardown(client)

    async def _keepalive(self, client):
        """Tell the node every KEEPALIVE_S that we're still reading."""
        try:  # connect() already discovered the services
            supported = client.services.get_characteristic(KEEPALIVE_UUID) is not None
        except Exception:
            supported = True  # can't tell; try writing anyway
        if not supported:
            print("[ManikinLink] firmware has no keepalive characteristic "
                  "(older than Wireless-CPR-Manikin @87d0334); not sending heartbeats")
            return
        failures = 0
        while client.is_connected:
            try:
                await asyncio.wait_for(
                    client.write_gatt_char(KEEPALIVE_UUID, b"\x01", response=False), 1.0)
                failures = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # The node allows 6 s, so one missed beat is harmless; the stall
                # watchdog handles a link that is really gone.
                failures += 1
                if failures == 1:
                    print(f"[ManikinLink] heartbeat write failed ({type(exc).__name__}: {exc})")
            await asyncio.sleep(KEEPALIVE_S)

    async def _teardown(self, client):
        self._streaming = False
        try:
            if client.is_connected:
                try:
                    await asyncio.wait_for(client.stop_notify(SAMPLE_UUID), 1.0)
                except Exception:
                    pass
                await asyncio.wait_for(client.disconnect(), 3.0)
        except Exception as exc:
            print(f"[ManikinLink] BLE disconnect failed ({type(exc).__name__}: {exc}); "
                  f"asking BlueZ directly")
            await self._release_stale("disconnect failed")

    def _on_notify(self, _characteristic, data):
        arrival_ns = time.time_ns()
        if len(data) < PACKET_LEN:
            return
        seq, device_ts_ms, range_mm, rssi, tx_drops = struct.unpack_from(PACKET_FMT, bytes(data))
        self.rssi_dbm = rssi
        self.tx_drops = tx_drops
        host_s = self._clock.to_host_s(device_ts_ms, arrival_ns / 1e9)
        self._deliver(ManikinSample(host_s, range_mm, seq, arrival_ns, device_ts_ms, rssi,
                                    tx_drops, self.connection))


# ------------------------------------------------------------- serial ---

def find_serial_port():
    """Best guess at the Arduino's port, or None."""
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    for path in by_id:
        if "arduino" in os.path.basename(path).lower():
            return path
    candidates = sorted(glob.glob("/dev/ttyACM*")) + by_id + sorted(glob.glob("/dev/ttyUSB*"))
    return candidates[0] if candidates else None


def open_raw_serial(port, baud=115200):
    """Open a tty in raw, non-blocking mode (no pyserial needed)."""
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        tty.setraw(fd)
        attrs = termios.tcgetattr(fd)
        speed = getattr(termios, f"B{int(baud)}")
        attrs[4] = attrs[5] = speed
        attrs[2] |= termios.CLOCAL | termios.CREAD
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        termios.tcflush(fd, termios.TCIFLUSH)
    except BaseException:
        os.close(fd)
        raise
    return fd


class SerialManikinLink(ManikinLink):
    """Arduino sketch output: "Range:<mm>:Seq:<n>" lines (errors give range -1)."""

    source = "serial"
    first_data_timeout_s = 6.0  # the board resets when the port opens

    def __init__(self, on_sample, on_status, port=None, baud=115200):
        super().__init__(on_sample, on_status)
        self.port = port
        self.baud = baud
        self.backoff = Backoff((0.5, 1.0))  # checking for the port is cheap
        self._last_host_s = 0.0

    async def run(self):
        while True:
            port = self.port or find_serial_port()
            if not port:
                self.report("reconnecting" if self.connection else "searching",
                            "no Arduino found: is the USB cable plugged in?")
                await asyncio.sleep(1.0)
                continue
            self.report("connecting", port)
            try:
                fd = open_raw_serial(port, self.baud)
            except PermissionError:
                self.report("error", f"no permission for {port} (add your user to the dialout group)")
                await asyncio.sleep(3.0)
                continue
            except OSError as exc:
                self.report("reconnecting", f"{port}: {exc.strerror or exc}")
                await asyncio.sleep(self.backoff.next())
                continue
            try:
                await self._stream(fd, port)
            except LinkLost as exc:
                self.report("reconnecting", str(exc))
            finally:
                self._streaming = False
                try:
                    os.close(fd)
                except OSError:
                    pass
            await asyncio.sleep(self.backoff.next())

    async def _stream(self, fd, port):
        loop = asyncio.get_running_loop()
        lost = asyncio.Event()
        reason = [""]
        buffer = bytearray()
        self._begin_connection(port)

        def on_readable():
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                return
            except OSError as exc:
                reason[0] = f"{port}: {exc.strerror or exc} (unplugged?)"
                lost.set()
                loop.remove_reader(fd)
                return
            if not chunk:
                reason[0] = f"{port} closed (unplugged?)"
                lost.set()
                loop.remove_reader(fd)
                return
            buffer.extend(chunk)
            if len(buffer) > 65536:
                del buffer[:-4096]
            arrival_ns = time.time_ns()
            while True:
                end = buffer.find(b"\n")
                if end < 0:
                    break
                line = bytes(buffer[:end]).decode("utf-8", "replace")
                del buffer[:end + 1]
                self._handle_line(line, arrival_ns)

        loop.add_reader(fd, on_readable)
        try:
            await self._supervise(lost, reason)
        finally:
            loop.remove_reader(fd)

    def _handle_line(self, line, arrival_ns):
        parsed = parse_arduino_line(line, timestamp_ns=arrival_ns)
        if parsed is None:
            return
        # Several lines can arrive in one USB read; keep times increasing.
        host_s = max(arrival_ns / 1e9, self._last_host_s + 1e-6)
        self._last_host_s = host_s
        self._deliver(ManikinSample(host_s, parsed.range_mm, parsed.sequence, arrival_ns,
                                    None, None, None, self.connection))


# ---------------------------------------------------------- simulator ---

class SimulatedManikinLink(ManikinLink):
    """
    Fake wireless manikin: 50 Hz samples in BLE-like bursts, through the same
    watchdog as the real links. Loops a scenario of idle time (with one
    accidental bump that must not count as CPR), 30 compressions, and a pause
    for breaths, with a different rate/depth each cycle.

    faults (comma-separated, or env EMS_MANIKIN_SIM_FAULTS):
        drops   lose ~1% of packets and disconnect every ~40 s
        stall   stop sending for 4 s every ~30 s (watchdog must reconnect)
        noise   occasional implausible readings (0 / 255 mm)
    """

    source = "sim"
    RATE_HZ = 50.0
    BASELINE_MM = 92.0
    # (rate cpm, depth mm) per cycle: good, too slow / shallow, too fast / deep
    CYCLES = ((110, 54), (92, 42), (128, 63))

    def __init__(self, on_sample, on_status, faults=None):
        super().__init__(on_sample, on_status)
        if faults is None:
            faults = os.environ.get("EMS_MANIKIN_SIM_FAULTS", "")
        self.faults = {f.strip() for f in str(faults).split(",") if f.strip()}
        self._clock = DeviceClock()
        self._seq = 0
        self._rng = random.Random(11)
        self._t0 = time.monotonic()
        self._boot = time.monotonic()
        # Fault schedule runs on scenario time, across reconnects.
        self._next_drop = self._t0 + 40.0
        self._next_stall = self._t0 + 30.0

    async def run(self):
        while True:
            self.report("reconnecting" if self.connection else "searching", "simulated manikin")
            await asyncio.sleep(0.6)
            self.report("connecting", "SIMULATOR")
            await asyncio.sleep(0.4)
            self._clock.reset()
            self._begin_connection("SIMULATOR")
            lost = asyncio.Event()
            reason = [""]
            producer = asyncio.ensure_future(self._produce(lost, reason))
            try:
                await self._supervise(lost, reason)
            except LinkLost as exc:
                self.report("reconnecting", str(exc))
            finally:
                producer.cancel()
                try:
                    await producer
                except (asyncio.CancelledError, Exception):
                    pass
                self._streaming = False
            await asyncio.sleep(self.backoff.next())

    def depth_at(self, t):
        """Simulated compression depth (mm) at scenario time t."""
        cycle_len = 26.0
        cycle = int(t // cycle_len)
        rate, depth = self.CYCLES[cycle % len(self.CYCLES)]
        local = t - cycle * cycle_len
        if 1.5 <= local < 1.8:  # accidental bump while idle
            return 20.0 * math.sin(math.pi * (local - 1.5) / 0.3)
        start = 4.0
        period = 60.0 / rate
        n = (local - start) / period
        if 0.0 <= n < 30.0:
            phase = n - math.floor(n)
            d = depth * (1.0 + 0.06 * math.sin(n * 1.3))
            return d * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
        return 0.0

    async def _produce(self, lost, reason):
        sent_until = time.monotonic()
        while True:
            await asyncio.sleep(0.04 + self._rng.random() * 0.02)
            now = time.monotonic()
            if "drops" in self.faults and now >= self._next_drop:
                self._next_drop = now + 40.0
                reason[0] = "simulated disconnect"
                lost.set()
                return
            if "stall" in self.faults and now >= self._next_stall:
                self._next_stall = now + 30.0
                await asyncio.sleep(4.0)
                sent_until = time.monotonic()
                continue
            arrival_ns = time.time_ns()
            while sent_until + 1.0 / self.RATE_HZ <= now:
                sent_until += 1.0 / self.RATE_HZ
                self._seq += 1
                if "drops" in self.faults and self._rng.random() < 0.01:
                    continue
                t = sent_until - self._t0
                range_mm = self.BASELINE_MM - self.depth_at(t) + self._rng.gauss(0.0, 0.5)
                if "noise" in self.faults and self._rng.random() < 0.004:
                    range_mm = self._rng.choice((0, 255))
                range_mm = int(round(min(255.0, max(0.0, range_mm))))
                device_ts_ms = int((sent_until - self._boot) * 1000)
                host_s = self._clock.to_host_s(device_ts_ms, arrival_ns / 1e9)
                self.rssi_dbm = -55 + self._rng.randint(-3, 3)
                self.tx_drops = 0
                self._deliver(ManikinSample(host_s, range_mm, self._seq, arrival_ns,
                                            device_ts_ms, self.rssi_dbm, 0, self.connection))


def make_link(source, on_sample, on_status, ble_address=None, serial_port=None, sim_faults=None):
    if source == "ble":
        return BleManikinLink(on_sample, on_status, address=ble_address)
    if source == "serial":
        return SerialManikinLink(on_sample, on_status, port=serial_port)
    if source == "sim":
        return SimulatedManikinLink(on_sample, on_status, faults=sim_faults)
    raise ValueError(f"unknown manikin source {source!r}")
