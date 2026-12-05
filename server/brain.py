"""Listener pipeline: frames -> VAD -> Whisper -> SQLite transcript (P1)."""
import json
import pathlib
import sqlite3
import threading
import time

import numpy as np

import stt

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Store:
    """SQLite transcript. Thread-safe via one lock (writes are rare: one per utterance)."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY, ts_start REAL, ts_end REAL, text TEXT,
                wav TEXT, offset_s REAL, asr_s REAL, meeting_id INTEGER);
            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY, ts_start REAL, ts_end REAL, wav TEXT,
                title TEXT, note TEXT, status TEXT);
        """)
        self.lock = threading.Lock()

    def q(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def insert(self, sql, args):
        with self.lock:
            return self.db.execute(sql, args).lastrowid


class Listener:
    def __init__(self, data_dir=ROOT / "server" / "data", model="small.en", log=print):
        self.data = pathlib.Path(data_dir)
        self.data.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.store = Store(self.data / "listener.db")
        self.seg = stt.Segmenter(stt.Vad())
        self.asr = stt.Transcriber(self.on_text, model)
        self.asr.start()
        self.carry = np.zeros(0, np.int16)

    # --- called from the asyncio loop -------------------------------------------------------
    def audio(self, pcm, wav, offset_s):
        """pcm: int16 bytes ending at `offset_s` into `wav`."""
        self.carry = np.concatenate([self.carry, np.frombuffer(pcm, np.int16)])
        while len(self.carry) >= stt.FRAME:
            frame, self.carry = self.carry[: stt.FRAME], self.carry[stt.FRAME:]
            utt = self.seg.feed(frame)
            if utt is not None:
                self.utterance(utt, wav, offset_s - len(self.carry) / stt.RATE)

    def utterance(self, utt, wav, end_offset):
        tail = stt.END_SILENCE * stt.FRAME / stt.RATE   # trailing silence included in utt
        dur = len(utt) / stt.RATE
        now = time.time()
        # ponytail: offset_s is relative to the wav at utterance end; an utterance spanning a
        # 5-min rotation gets a negative offset (start lies in the previous file).
        self.asr.submit(utt, {"ts_start": now - dur, "ts_end": now - tail, "wav": wav,
                              "offset_s": round(end_offset - dur, 3)})

    def button(self, kind):
        self.log(f"button {kind}")

    # --- called from the transcriber thread -------------------------------------------------
    def on_text(self, m):
        m["id"] = self.store.insert(
            "INSERT INTO segments (ts_start, ts_end, text, wav, offset_s, asr_s) VALUES (?,?,?,?,?,?)",
            (m["ts_start"], m["ts_end"], m["text"], m["wav"], m["offset_s"], m["asr_s"]))
        self.log("heard " + json.dumps({k: m[k] for k in ("id", "text", "asr_s", "backlog")}))
