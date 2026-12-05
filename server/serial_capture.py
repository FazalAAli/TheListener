#!/usr/bin/env python3
"""Bench test: read frames from the ESP32 over USB serial (firmware env `usb`), save a WAV,
print a level meter each second, and a wiring verdict at the end.

Usage: python serial_capture.py [seconds=10] [port=/dev/ttyUSB0] [out=archive]
"""
import array
import math
import pathlib
import struct
import subprocess
import sys
import time

import ingest


def frames(buf):
    """Yield (type, payload) frames from buf and consume them. Skips bytes that can't start a
    valid frame, so the ESP32 boot log / a mid-frame start resyncs on its own."""
    i = 0
    while len(buf) - i >= 3:
        typ, length = struct.unpack_from("<BH", buf, i)
        # Strict length (firmware SAMPLES=512 -> 1024 bytes) so random bytes rarely pass as a header.
        audio_ok = typ == ingest.T_AUDIO and length == 1024
        button_ok = typ == ingest.T_BUTTON and length == 1 and (len(buf) - i == 3 or buf[i + 3] in (1, 2))
        if not (audio_ok or button_ok):
            i += 1
            continue
        if len(buf) - i - 3 < length:
            break
        yield typ, bytes(buf[i + 3 : i + 3 + length])
        i += 3 + length
    del buf[:i]


def ac_rms(s):
    if not s:
        return 0.0
    dc = sum(s) / len(s)
    return math.sqrt(sum((x - dc) ** 2 for x in s) / len(s))


def verdict(s):
    if not s:
        return "NO AUDIO FRAMES: is the `usb` firmware flashed, and is this the right port?"
    n = len(s)
    zero = sum(1 for x in s if x == 0) / n
    clip = sum(1 for x in s if abs(x) >= 32767) / n
    rms, dc, peak = ac_rms(s), sum(s) / n, max(abs(x) for x in s)
    print(f"\nsamples={n} ({n / ingest.RATE:.1f}s)  ac_rms={rms:.0f}  peak={peak}  dc={dc:.0f}  "
          f"zero={zero:.1%}  clipped={clip:.1%}")
    if zero > 0.99:
        return ("ALL ZEROS: no data from the mic. Check SD->GPIO33, SCK->26, WS->25, VDD->3V3, "
                "and L/R->GND (or try SLOT = I2S_STD_SLOT_RIGHT).")
    if rms < 3:
        return "FLAT: constant value, mic not toggling. Check SCK/WS wiring and solder joints."
    if clip > 0.01:
        return "CLIPPING: too loud. Raise GAIN_SHIFT in main.cpp (e.g. 15 or 16)."
    return "Signal OK. Listen to the WAV; speech should be clearly louder than the quiet seconds."


def main(secs, port, out):
    # min 0 time 10: reads return after 1 s even if the board sends nothing.
    subprocess.run(["stty", "-F", port, "921600", "raw", "-echo", "min", "0", "time", "10"], check=True)
    out.mkdir(parents=True, exist_ok=True)
    rec, buf = ingest.Recorder(out), bytearray()
    everything, second = array.array("h"), array.array("h")
    print(f"recording {secs}s from {port}; talk, stay quiet, press BOOT...", flush=True)
    end = time.time() + secs
    with open(port, "rb", buffering=0) as f:
        while time.time() < end:
            buf += f.read(4096)
            for typ, payload in frames(buf):
                if typ == ingest.T_BUTTON:
                    print("  button", ingest.BUTTONS.get(payload[0], payload[0]), flush=True)
                    continue
                rec.write(payload)
                a = array.array("h", payload)
                everything.extend(a)
                second.extend(a)
                if len(second) >= ingest.RATE:
                    r = ac_rms(second)
                    print(f"  rms {r:6.0f} " + "#" * min(60, int(r / 50)), flush=True)
                    second = array.array("h")
    rec.close()
    if rec.name:
        print("wav:", (out / rec.name).resolve())
    print(verdict(everything))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 10, a[1] if len(a) > 1 else "/dev/ttyUSB0",
         pathlib.Path(a[2] if len(a) > 2 else "archive"))
