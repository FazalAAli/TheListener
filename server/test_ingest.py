"""Self-check: framing, WAV rotation, button log. Run: python test_ingest.py"""
import asyncio
import contextlib
import io
import json
import pathlib
import struct
import tempfile
import wave

import ingest


def frame(typ, payload):
    return struct.pack("<BH", typ, len(payload)) + payload


async def run(out):
    ingest.ROTATE_SAMPLES = 512  # rotate after one frame
    server = await asyncio.start_server(lambda r, w: ingest.handle(r, w, out), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    _, w = await asyncio.open_connection("127.0.0.1", port)
    audio = frame(ingest.T_AUDIO, b"\x01\x00" * 512)
    w.write(audio + frame(ingest.T_BUTTON, b"\x02") + audio + audio[:5])  # trailing partial frame
    await w.drain()
    w.close()
    await asyncio.sleep(0.2)
    server.close()


with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d)
    asyncio.run(run(out))
    wavs = sorted(out.glob("*.wav"))
    assert len(wavs) == 2, wavs
    for p in wavs:
        with wave.open(str(p)) as f:
            assert f.getnframes() == 512 and f.getframerate() == 16000
    event = json.loads((out / "events.jsonl").read_text())
    assert event["button"] == "long" and event["offset_s"] == 0.032, event


# Idle timeout: a link that goes quiet without FIN (board reset) is closed and its WAV finalized.
async def stale(out):
    ingest.IDLE_S, ingest.ROTATE_SAMPLES = 0.2, 10**9
    server = await asyncio.start_server(lambda r, w: ingest.handle(r, w, out), "127.0.0.1", 0)
    _, w = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
    w.write(frame(ingest.T_INFO, b"reset=POWERON") + frame(ingest.T_AUDIO, b"\x01\x00" * 512))
    await w.drain()
    await asyncio.sleep(0.5)  # socket left open, nothing sent
    server.close()


with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        asyncio.run(stale(out))
    assert "idle timeout" in log.getvalue() and "disconnected" in log.getvalue(), log.getvalue()
    assert json.loads((out / "events.jsonl").read_text())["info"] == "reset=POWERON"

# Serial resync: boot-log noise before a frame, partial frame left in the buffer.
import serial_capture

audio = frame(ingest.T_AUDIO, b"\x01\x00" * 512)
buf = bytearray(b"ets Jun  8 2016 rst:0x1\r\n" + frame(ingest.T_BUTTON, b"\x04") + audio + frame(ingest.T_BUTTON, b"\x01") + audio[:7])
got = list(serial_capture.frames(buf))
assert [t for t, _ in got] == [ingest.T_AUDIO, ingest.T_BUTTON], got
assert bytes(buf) == audio[:7], buf
print("ok")
