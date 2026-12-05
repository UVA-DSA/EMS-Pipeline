"""
End-to-end stall test for Demo/IO/webrtc_server.py.

Spawns the real server with private FIFOs, connects a real aiortc client over
/ws (same signaling as the Android app), streams synthetic 1280x720@30 video +
48 kHz audio, and simulates a slow audio consumer (e.g. whisper_full) that
stops reading the audio FIFO for STALL_SECONDS. Measures inter-arrival gaps of
frames on the video FIFO.

Usage (EMS env):
  python Demo/tests/webrtc_stall_test.py Demo/IO/webrtc_server.py [stall_s] [stall|noreader|reconnect]

Pass: no inter-frame gap > 200 ms, 0 bad frame sizes.
"""
import asyncio
import fractions
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from aiohttp import ClientSession
from aiortc import (
    AudioStreamTrack,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import AudioFrame, VideoFrame

SERVER = sys.argv[1]
STALL_SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
MODE = sys.argv[3] if len(sys.argv) > 3 else "stall"  # stall | noreader | reconnect
RUN_SECONDS = 16.0
STALL_AT = 5.0
PORT = 18891
W, H = 480, 270
FRAME_BYTES = W * H * 3
BAD = [0]


class SyntheticVideo(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.n = 0
        rng = np.random.default_rng(0)
        # Noisy texture so the encoder produces realistic packet sizes.
        self.base = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        self.n += 1
        img = np.roll(self.base, self.n * 8, axis=1)
        frame = VideoFrame.from_ndarray(img, format="bgr24")
        frame.pts, frame.time_base = pts, time_base
        return frame


class SyntheticAudio(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.t = 0
        self.start = None

    async def recv(self):
        if self.start is None:
            self.start = time.time()
        samples = 960  # 20 ms @ 48 kHz
        target = self.start + self.t / 48000
        delay = target - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        tt = (np.arange(samples) + self.t) / 48000
        pcm = (np.sin(2 * np.pi * 440 * tt) * 8000).astype(np.int16)
        frame = AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = 48000
        frame.pts = self.t
        frame.time_base = fractions.Fraction(1, 48000)
        self.t += samples
        return frame


def video_reader(path, arrivals, stop):
    for session in range(2 if MODE == "reconnect" else 1):
      opened_at = time.monotonic()
      if session:
          print("[video-reader] reopening FIFO (simulated Stop/Start)")
      with open(path, "rb", buffering=0) as f:
        while not stop.is_set():
            if MODE == "reconnect" and session == 0 and time.monotonic() - opened_at > 6:
                # close mid-stream, possibly mid-frame: read a partial frame then drop
                f.read(1000)
                break
            hdr = b""
            while len(hdr) < 4:
                c = f.read(4 - len(hdr))
                if not c:
                    return
                hdr += c
            n = int.from_bytes(hdr, "big")
            got = 0
            while got < n:
                c = f.read(n - got)
                if not c:
                    return
                got += len(c)
            if n != FRAME_BYTES:
                print(f"!! bad frame size {n}")
                BAD[0] += 1
            arrivals.append(time.monotonic())
      if MODE == "reconnect" and session == 0:
          time.sleep(1.0)


def audio_reader(path, t0, stats, stop):
    """Reads like whisper: steadily, but stops reading for STALL_SECONDS."""
    stalled = False
    with open(path, "rb", buffering=0) as f:
        while not stop.is_set():
            if MODE == "stall" and not stalled and time.monotonic() - t0[0] > STALL_AT and t0[0] > 0:
                stalled = True
                print(f"[audio-reader] stalling for {STALL_SECONDS}s (simulated whisper_full)")
                time.sleep(STALL_SECONDS)
                print("[audio-reader] resumed")
            c = f.read(3200)
            if not c:
                return
            stats["bytes"] += len(c)


async def run():
    tmp = tempfile.mkdtemp(prefix="webrtc_stall_")
    vpipe, apipe = os.path.join(tmp, "vid"), os.path.join(tmp, "aud")
    os.mkfifo(vpipe)
    os.mkfifo(apipe)

    stop = threading.Event()
    arrivals, astats, t0 = [], {"bytes": 0}, [0.0]
    threading.Thread(target=video_reader, args=(vpipe, arrivals, stop), daemon=True).start()
    if MODE != "noreader":
        threading.Thread(target=audio_reader, args=(apipe, t0, astats, stop), daemon=True).start()

    env = os.environ.copy()
    env.update(
        HOST="127.0.0.1", PORT=str(PORT), DISPLAY_VIDEO="0", PRINT_QR="0",
        PLAY_AUDIO="0", RECORD_AUDIO="0",
        PIPE_VIDEO_PATH=vpipe, PIPE_AUDIO_PATH="", PIPE_AUDIO_ML_PATH=apipe,
        PIPE_VIDEO_WIDTH=str(W), PIPE_VIDEO_HEIGHT=str(H),
        BBOX_ENGINE_PATH=os.path.join(tmp, "bbox.log"),
        FEEDBACK_ENGINE_PATH=os.path.join(tmp, "feedback.log"),
    )
    log = open(os.path.join(tmp, "server.log"), "w")
    srv = subprocess.Popen(
        [sys.executable, "-u", SERVER], cwd=os.path.dirname(os.path.dirname(SERVER)),
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    await asyncio.sleep(2.5)

    pc = RTCPeerConnection()
    pc.addTrack(SyntheticVideo())
    pc.addTrack(SyntheticAudio())
    pc.createDataChannel("detections")
    async with ClientSession() as http:
        async with http.ws_connect(f"http://127.0.0.1:{PORT}/ws") as ws:
            await pc.setLocalDescription(await pc.createOffer())
            await ws.send_json({"type": "offer", "sdp": pc.localDescription.sdp})
            async for msg in ws:
                data = json.loads(msg.data)
                if data.get("type") == "answer":
                    await pc.setRemoteDescription(RTCSessionDescription(sdp=data["sdp"], type="answer"))
                    break
            t0[0] = time.monotonic()
            await asyncio.sleep(RUN_SECONDS)
            await ws.send_json({"type": "bye"})
    await pc.close()
    stop.set()
    t_term = time.monotonic()
    srv.terminate()
    try:
        srv.wait(timeout=5)
        print(f"server exit after SIGTERM: {time.monotonic()-t_term:.2f}s (rc={srv.returncode})")
    except subprocess.TimeoutExpired:
        srv.kill()
    log.close()

    # ---- report ----
    if len(arrivals) < 10:
        print(f"FAIL: only {len(arrivals)} video frames arrived; see {tmp}/server.log")
        return
    gaps = np.diff(arrivals) * 1000
    print(f"video frames on FIFO : {len(arrivals)} in {arrivals[-1]-arrivals[0]:.1f}s "
          f"(~{len(arrivals)/(arrivals[-1]-arrivals[0]):.1f} fps)")
    print(f"inter-frame gap ms   : median={statistics.median(gaps):.1f} "
          f"p99={np.percentile(gaps, 99):.1f} max={gaps.max():.1f}")
    print(f"gaps > 200 ms        : {int((gaps > 200).sum())}")
    print(f"burst gaps < 5 ms    : {int((gaps < 5).sum())}")
    print(f"audio bytes read     : {astats['bytes']} (~{astats['bytes']/32000:.1f}s of 16k mono)")
    print(f"bad frame sizes      : {BAD[0]}")
    print(f"server log           : {tmp}/server.log")


asyncio.run(run())
