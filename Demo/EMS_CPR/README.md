# EMS CPR Manikin

CPR rate and depth from a manikin with a VL6180X time-of-flight sensor under
the chest, in CognitiveEMS and on the smart glasses. Two sensor builds work:

- **Wireless manikin** (Bluetooth LE): XIAO nRF52840 firmware and the
  standalone visualizer live in the
  [Wireless-CPR-Manikin](https://github.com/UVA-DSA/Wireless-CPR-Manikin) repo (Farjan Ahmed).
- **Arduino** (USB serial): `arduino/vl6180_cpr_depth/`.

## Using it in CognitiveEMS

1. **Calibrate first** in the manikin's standalone app
   (`Wireless-CPR-Manikin/Python-EMS/visualizer/cpr_data_visualizer.py`),
   with nothing on the chest. Every calibration is saved with a timestamp to
   `~/.config/cpr-manikin/calibrations.jsonl`. **Close that app afterwards**:
   the manikin accepts one Bluetooth connection at a time.
2. In CognitiveEMS, tick **Manikin** under Modalities and pick the
   **Manikin link**: Bluetooth, Arduino (USB) or Simulator.
3. Press **Start**. The manikin connects on its own and reconnects on its own;
   the header pill shows the link (hover it for samples/s, packet loss, RSSI,
   reconnect count). Stop/close always ends the connection within a few seconds.

The CPR Manikin card shows the depth waveform (deeper is lower; green band =
5-6 cm), rate and depth tiles with Red Cross feedback (100-120/min, 5-6 cm),
the compression count, and how old the calibration is. It warns in amber if
there is no calibration (a 92 mm default baseline is used: detection still
works because depth is measured peak to valley, but the waveform may sit
off zero).

### What reaches the smart glasses

Rate and depth go to the glasses only while CPR is really happening:
the link is streaming, at least 3 compressions in a row, rate 40-200/min and
depth 0.5-9 cm. The idle sensor, a single bump, or a stalled link send
nothing; the HUD panel hides ~3 s after the last update. Updates are sent at
2 Hz as `{"type":"cpr","cpr":{"rate":112.0,"depth":5.4,"count":17}}`
(depth in cm, count = compressions in the current set) through
`IO/cpr_engine.py` and the WebRTC data channel.

Rate is the median interval of the current set only; a set ends after a gap
of more than 1.5 s (or 2.5 x the interval), so after the pause for breaths the
rate isn't mixed with the previous set.

### Recorded data

With data collection on for the manikin (`--datacollect 1`, or
`--streams manikin`), each run writes `<session>/manikindata/`:

| File | Content |
|---|---|
| `samples.csv` | every sample: host time, arrival, device time, sequence, range, RSSI, node TX drops, connection number, plausible |
| `compressions.csv` | each detected compression: time, depth, rate, position in set, total |
| `published.csv` | what was sent to the glasses |
| `link_events.csv` | every connection state change with its reason |
| `calibration.json` | the calibration used |

## Bluetooth connection: what is handled

All in `manikin_link.py`, running in its own process (`manikin_process.py`)
so a stuck Bluetooth stack can never freeze the GUI.

| Situation | What happens |
|---|---|
| Manikin off / out of range | keeps scanning; pill "Searching for manikin…" |
| Firmware heartbeat (Wireless-CPR-Manikin @87d0334+) | the node hangs up on an app that doesn't write its keepalive characteristic for 6 s; we write it every 2 s from connect. Older firmware without it still works |
| Connection drops | reconnects to the same address first, retry backoff 0.5 → 5 s, never gives up |
| Connected but no data (link degraded) | "no data" warning after 1 s, forced reconnect after 2.5 s (before the firmware's 4 s supervision timeout) |
| Previous run crashed and BlueZ still holds the connection (the manikin stops advertising) | on start, and after every 3 failed searches, the stale connection is released over D-Bus. Newer firmware also frees itself 6 s after heartbeats stop |
| Bluetooth turned off / no adapter / bluetoothd down | pill "Bluetooth off" with the reason; resumes by itself when it's back |
| A BlueZ call hangs | every call has a timeout; stop escalates to SIGTERM then SIGKILL |

Manikin's blue LED (firmware @87d0334+): **blinking** = advertising, waiting
for a connection; **solid** = an app is connected and streaming. Solid while
CognitiveEMS isn't connected means another app (e.g. the standalone
visualizer) holds the node; it is released 6 s after that app closes.

After reflashing the manikin, recalibrate: @87d0334 changed the range offset
(16 → 9 mm, rest reads ~92 mm) and doubled sensor averaging, so older saved
calibrations are ~7 mm off and overestimate noise. Saving calibrations is only
in the visualizer on Wireless-CPR-Manikin's `calibration-export` branch (not
merged into its `main`), so calibrate with that branch's visualizer.
| GUI crashes or is killed | the manikin process gets SIGTERM from the kernel and disconnects cleanly |

The Arduino link auto-detects the port (`/dev/serial/by-id/*arduino*`, then
`ttyACM*`, `ttyUSB*`), survives unplug/replug, and needs no pyserial.

Overrides (environment variables):

| Variable | Effect |
|---|---|
| `EMS_MANIKIN_SOURCE` | default link: `ble`, `serial` or `sim` |
| `EMS_MANIKIN_ADDRESS` | only connect to this Bluetooth address (several manikins around) |
| `EMS_MANIKIN_PORT` | serial port instead of auto-detect |
| `EMS_MANIKIN_SIM_FAULTS` | simulator faults: `drops`, `stall`, `noise` (comma-separated) |
| `CPR_CALIBRATION_DIR` | calibration store folder |

## Testing without hardware

Pick **Simulator** as the link: 50 Hz samples in Bluetooth-like bursts, looping
idle time (with one accidental bump that must not count), 30 compressions
and a pause, at good / too slow and shallow / too fast and deep settings.
`EMS_MANIKIN_SIM_FAULTS=drops,stall,noise` adds packet loss, disconnects every
40 s, 4 s stalls every 30 s and junk readings, to exercise the reconnect path.

## Files

| File | Owns |
|---|---|
| `manikin_link.py` | BLE, serial and simulated links; reconnect logic; `DeviceClock` |
| `manikin_process.py` | the process: plausibility, tracking, validity gate, GUI messages, glasses feed, recording |
| `cpr_calibration.py` | saved calibrations (identical copy on Wireless-CPR-Manikin's `calibration-export` branch @0ed9c67) |
| `cpr_tracking.py`, `cpr_session.py` | vendored from Wireless-CPR-Manikin `main` @87d0334 (unchanged since 8ca523e) (compression detection, Red Cross feedback); change them there first |
| `cpr_depth_reader.py`, `cpr_data_visualizer.py` | original Arduino tools (below); `parse_arduino_line` is used by the serial link |
| `../GUI/manikin_stream.py`, `../GUI/cpr_widgets.py` | GUI side: process manager, waveform and tiles |

## Standalone Arduino tools

The original Arduino reader and visualizer still work on their own. They need
`pyserial` (and `pyqtgraph` for the visualizer), which CognitiveEMS doesn't.

### Serial Input

The Arduino sketch prints startup/status messages, then emits one reading about
every 20 ms.

Successful range sample:

```text
Range:<range_mm>:Seq:<sequence>
```

Example:

```text
Range:87:Seq:42
```

Sensor error/status samples include a sequence number but no valid range:

```text
No convergence:Seq:43
```

The Python reader normalizes error/status samples with `range_mm = -1`.

### Normalized Data Contract

CSV files and CPR named pipes use newline-terminated UTF-8 CSV text:

```text
timestamp_ns,range_mm,sequence
```

The CSV recording file includes this header:

```text
Timestamp (ns),Range (mm),Sequence
```

The named pipes do not include a header, matching the existing demo stream
pattern where pipe consumers receive only live data rows.

### Named Pipes

The CPR reader defines two pipe paths:

```text
/tmp/emscpr
/tmp/emscprml
```

Use `/tmp/emscpr` for a future GUI/display consumer and `/tmp/emscprml` for a
future processing or ML consumer. Both pipes carry the same normalized CSV line
format.

Unlike the existing SRT receiver, CPR pipe setup currently lives inside this
module so the GUI code does not need to change yet.

### Python Usage

Install the CPR reader and visualizer dependencies in the demo environment if
needed:

```bash
pip install pyserial PyQt5 pyqtgraph
```

`pyserial` is required for the Arduino reader. `PyQt5` and `pyqtgraph` are
required for `cpr_data_visualizer.py`. The main demo environment already lists
PyQt5 and pyqtgraph in the root installation instructions, so this command is
mainly for running the CPR module by itself.

Read from the Arduino, publish CPR samples to `/tmp/emscpr`, and save a CSV
recording:

```python
import time
from multiprocessing import Event

from Demo.EMS_CPR.cpr_depth_reader import ArduinoVL6180Recorder, PIPE_CPR

thread_stop = Event()
recorder = ArduinoVL6180Recorder(
    port="/dev/ttyACM0",
    recording_dir="./recordings",
    thread_stop=thread_stop,
    pipe_paths=(PIPE_CPR,),
    create_pipes=True,
    save_enabled=True,
)

recorder.start_recording()
recorder.start()

try:
    time.sleep(10)
finally:
    recorder.stop_recording()
    recorder.stop()
```

On some systems the Arduino may appear as `/dev/ttyUSB0`. On Windows it may
appear as `COM5` or another `COM` port.

To read/publish live CPR samples without saving a CSV file, set
`save_enabled=False`:

```python
recorder = ArduinoVL6180Recorder(
    port="/dev/ttyACM0",
    recording_dir="./recordings",
    thread_stop=thread_stop,
    pipe_paths=(PIPE_CPR,),
    create_pipes=True,
    save_enabled=False,
)
```

`start_recording()` still starts the live serial read/publish loop. The
`save_enabled` flag only controls whether rows are written to disk.

CSV saving can also be toggled while the recorder process is running:

```python
recorder.set_save_enabled(False)  # keep reading/publishing, stop saving CSV rows
recorder.set_save_enabled(True)   # resume saving rows to the same session CSV
```

### CPR Data Visualizer

`cpr_data_visualizer.py` is a standalone PyQt5/pyqtgraph GUI that reads CPR
samples from `/tmp/emscpr`, plots compression depth over time, and displays:

- estimated CPR rate in compressions/min
- current compression depth in mm
- latest raw sensor range in mm

The compression depth calculation uses this global baseline in
`cpr_data_visualizer.py`:

```python
NORMAL_DISTANCE_BASELINE_MM = 100.0
```

Set this to the normal resting sensor distance when no CPR compression is being
performed. Depth is calculated as:

```text
depth_mm = max(0, NORMAL_DISTANCE_BASELINE_MM - range_mm)
```

You can also override the baseline from the command line:

```bash
python -m Demo.EMS_CPR.cpr_data_visualizer --baseline-mm 92.5
```

Run the visualizer and the Arduino reader in separate terminals. The reader
publishes to `/tmp/emscpr`; the visualizer consumes that same FIFO.

Example reader process:

```python
from multiprocessing import Event

from Demo.EMS_CPR.cpr_depth_reader import ArduinoVL6180Recorder, PIPE_CPR

thread_stop = Event()
recorder = ArduinoVL6180Recorder(
    port="/dev/ttyACM0",
    recording_dir="./recordings",
    thread_stop=thread_stop,
    pipe_paths=(PIPE_CPR,),
    create_pipes=True,
    save_enabled=False,
)
recorder.start_recording()
recorder.start()
```
