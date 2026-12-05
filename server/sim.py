"""Test helpers: synthesize speech (Piper), play it through the speakers (acoustic path through the
real mic), or feed it straight into the server as a fake device.

  python sim.py say "hey listener, remind me to call Sam"      # play through speakers
  python sim.py feed "hello there" [host] [port]               # fake device over TCP
  python sim.py press [1|2]                                    # BOOT short/long press
"""
import pathlib
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

VOICES = pathlib.Path.home() / ".cache" / "piper-voices"
VOICE = {"a": "en_US-lessac-medium", "b": "en_US-amy-medium"}
RATE, FRAME = 16000, 512


def synth(text, voice="a", rate=RATE):
    """text -> int16 mono at `rate` (Piper voices are 22.05 kHz; linear resample is fine for ASR)."""
    with tempfile.TemporaryDirectory() as d:
        out = pathlib.Path(d) / "s.wav"
        subprocess.run(["piper", "-m", str(VOICES / f"{VOICE[voice]}.onnx"), "-f", str(out)],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(str(out)) as w:
            src, sr = np.frombuffer(w.readframes(w.getnframes()), np.int16), w.getframerate()
    if sr == rate:
        return src.copy()
    t = np.arange(int(len(src) * rate / sr)) * sr / rate
    return np.interp(t, np.arange(len(src)), src).astype(np.int16)


def silence(s, rate=RATE):
    return np.zeros(int(s * rate), np.int16)


def write_wav(path, audio, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())


def play(audio, rate=RATE):
    """Blocking playback on the default sink."""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "p.wav"
        write_wav(p, audio, rate)
        subprocess.run(["pw-play", str(p)], check=True)


def feed(audio, host="127.0.0.1", port=8081, realtime=True, button=None):
    """Act as the device: stream `audio` as framed TCP. button: list of (sample_index, kind)."""
    marks = dict(button or [])
    with socket.create_connection((host, port)) as s:
        for i in range(0, len(audio) - FRAME + 1, FRAME):
            for at, kind in list(marks.items()):
                if at <= i:
                    s.sendall(struct.pack("<BHB", 2, 1, kind))
                    del marks[at]
            s.sendall(struct.pack("<BH", 1, FRAME * 2) + audio[i:i + FRAME].tobytes())
            if realtime:
                time.sleep(FRAME / RATE)


def press(kind=1, host="127.0.0.1", port=8081):
    """Simulated BOOT press (1 = short, 2 = long) over its own connection: same path as the device."""
    with socket.create_connection((host, port)) as s:
        s.sendall(struct.pack("<BHB", 2, 1, kind))
        time.sleep(0.3)


if __name__ == "__main__":
    cmd, text = sys.argv[1], (sys.argv[2:3] or [""])[0]
    if cmd == "press":
        press(int(text or 1))
        sys.exit()
    a = np.concatenate([synth(text), silence(1.5)])
    if cmd == "say":
        play(a)
    elif cmd == "feed":
        feed(a, *(sys.argv[3:4] or ["127.0.0.1"]), *(int(x) for x in sys.argv[4:5]))
