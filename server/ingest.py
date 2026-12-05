#!/usr/bin/env python3
"""P0 ingest: ESP32 frames over TCP -> rotating WAV files + button event log.

Usage: python ingest.py [out_dir=archive] [port=8081]
Frame: [type u8][len u16 LE][payload]; type 1 = int16 PCM @16 kHz, type 2 = button.
"""
import asyncio
import datetime
import json
import pathlib
import struct
import sys
import wave

RATE = 16000
ROTATE_SAMPLES = RATE * 300  # 5-minute files
T_AUDIO, T_BUTTON = 1, 2
BUTTONS = {1: "short", 2: "long"}


class Recorder:
    def __init__(self, out):
        self.out, self.wav, self.name, self.n = out, None, None, 0

    def write(self, pcm):
        if self.wav is None or self.n >= ROTATE_SAMPLES:
            self._rotate()
        self.wav.writeframes(pcm)
        self.n += len(pcm) // 2

    def _rotate(self):
        self.close()
        stem = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        self.name, i = stem + ".wav", 1
        while (self.out / self.name).exists():  # never overwrite (fast reconnect / rotate)
            self.name, i = f"{stem}_{i}.wav", i + 1
        self.wav = wave.open(str(self.out / self.name), "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(2)
        self.wav.setframerate(RATE)
        self.n = 0

    def close(self):
        # ponytail: header is only finalized on close; a hard crash leaves the last file's
        # header stale (audio still recoverable). Fine for P0.
        if self.wav:
            self.wav.close()
            self.wav = None


def log_event(out, rec, kind):
    event = {
        "t": datetime.datetime.now().isoformat(timespec="milliseconds"),
        "button": kind,
        "file": rec.name,
        "offset_s": round(rec.n / RATE, 3),
    }
    with open(out / "events.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
    print("event", event, flush=True)


async def handle(reader, writer, out):
    peer = writer.get_extra_info("peername")
    print("connected", peer, flush=True)
    rec = Recorder(out)
    try:
        while True:
            typ, length = struct.unpack("<BH", await reader.readexactly(3))
            payload = await reader.readexactly(length)
            if typ == T_AUDIO:
                rec.write(payload)
            elif typ == T_BUTTON and payload:
                log_event(out, rec, BUTTONS.get(payload[0], payload[0]))
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        rec.close()
        writer.close()
        print("disconnected", peer, flush=True)


async def main(out, port):
    out.mkdir(parents=True, exist_ok=True)
    server = await asyncio.start_server(lambda r, w: handle(r, w, out), "0.0.0.0", port)
    print(f"listening on :{port}, writing to {out.resolve()}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "archive")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8081  # ponytail: borrowed open firewall port (nixos allows 8000/8081)
    asyncio.run(main(out, port))
