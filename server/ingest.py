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
import traceback
import wave

RATE = 16000
ROTATE_SAMPLES = RATE * 300  # 5-minute files
T_AUDIO, T_BUTTON, T_INFO = 1, 2, 3
BUTTONS = {1: "short", 2: "long"}
IDLE_S = 5  # audio arrives every 32 ms; silence this long = dead link (board reset / WiFi drop)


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


def log_event(out, rec, **fields):
    event = {
        "t": datetime.datetime.now().isoformat(timespec="milliseconds"),
        **fields,
        "file": rec.name,
        "offset_s": round(rec.n / RATE, 3),
    }
    with open(out / "events.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
    print("event", event, flush=True)


def safe(fn, *args):
    """Listener bugs must never cost the raw recording or the device connection."""
    try:
        fn(*args)
    except Exception:
        print(f"listener error in {fn.__name__}:\n{traceback.format_exc()}", flush=True)


async def handle(reader, writer, out, listener=None):
    peer = writer.get_extra_info("peername")
    print("connected", peer, flush=True)
    rec = Recorder(out)
    try:
        while True:
            hdr = await asyncio.wait_for(reader.readexactly(3), IDLE_S)
            typ, length = struct.unpack("<BH", hdr)
            payload = await asyncio.wait_for(reader.readexactly(length), IDLE_S)
            if typ == T_AUDIO:
                rec.write(payload)
                if listener:
                    safe(listener.audio, payload, rec.name, rec.n / RATE)
            elif typ == T_BUTTON and payload:
                kind = BUTTONS.get(payload[0], payload[0])
                log_event(out, rec, button=kind)
                if listener:
                    safe(listener.button, kind)
            elif typ == T_INFO:
                log_event(out, rec, info=payload.decode(errors="replace"))
    except TimeoutError:
        print("idle timeout", peer, flush=True)
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        rec.close()
        writer.close()
        print("disconnected", peer, flush=True)


async def main(out, port):
    out.mkdir(parents=True, exist_ok=True)
    import brain  # heavy (loads Whisper); tests import ingest without it

    listener = brain.Listener(log=lambda s: print(s, flush=True))
    server = await asyncio.start_server(lambda r, w: handle(r, w, out, listener), "0.0.0.0", port)
    print(f"listening on :{port}, writing to {out.resolve()}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "archive")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8081  # ponytail: borrowed open firewall port (nixos allows 8000/8081)
    asyncio.run(main(out, port))
