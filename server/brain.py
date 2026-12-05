"""Listener pipeline: frames -> VAD -> Whisper -> SQLite transcript (P1) -> wake phrase (P2)."""
import difflib
import json
import pathlib
import re
import sqlite3
import threading
import time

import numpy as np

import actions
import meeting
import stt

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock"   # stand-ins for Gotify / Obsidian / Jama until the real integrations land

WAKE_WORD = "listener"
NOT_WAKE = {"listen", "listens", "listened", "listening", "listeners", "listenable"}
FOLLOW_UP_S = 8  # bare "hey listener" -> the next utterance within this window is the command
_START = re.compile(r"^\s*(?:(?:hey|hi|ok|okay|yo|a)[\s,.!]+)?(\w+)[\s,.!?:;-]*(.*)$", re.I | re.S)
_HEY = re.compile(r"\bhey[\s,.!]+(\w+)[\s,.!?:;-]*(.*)$", re.I | re.S)


def _is_wake(word):
    w = word.lower()
    return w not in NOT_WAKE and difflib.SequenceMatcher(None, w, WAKE_WORD).ratio() >= 0.8


MEETING_START = re.compile(r"\b(start|begin|starting|beginning)\b.*\bmeeting\b", re.I)
MEETING_END = re.compile(r"\b(end|stop|finish|ending|stopping|close)\b.*\bmeeting\b", re.I)
def meeting_intent(cmd, active):
    """'start' | 'end' | None. Whisper small.en often hears "end the meeting" as "and the
    meeting", so a short command (<= 4 words) mentioning the meeting toggles it. Only short
    commands count at all: "remind me to stop by after the meeting" is a task, not a toggle."""
    words = re.findall(r"\w+", cmd.lower())
    if "meeting" not in words or len(words) > 6:
        return None
    if MEETING_END.search(cmd):
        return "end"
    if MEETING_START.search(cmd):
        return "start"
    if len(words) <= 4:
        return "end" if active else "start"
    return None


_BARE = re.compile(r"^\W*(?:hey|hi|ok|okay)\W+(?:listen|listener|listening)\W*$", re.I)


def wake(text):
    """Return the command after the wake phrase ('' if just the phrase), or None if no wake.
    Matches at the start of an utterance ("Hey Listener, ..." / "Listener ...") or after "hey"
    anywhere (no pause between chatter and the wake phrase). Whisper often hears a lone
    "Hey Listener." as "Hey, listen": an utterance that is *only* that counts as a bare wake."""
    if _BARE.match(text):
        return ""
    for m in (_START.match(text), _HEY.search(text)):
        if m and _is_wake(m.group(1)):
            return m.group(2).strip().rstrip(".!?").strip()
    return None


def notify(title, message):
    """Mock Gotify: one JSON line per push."""
    MOCK.mkdir(exist_ok=True)
    with open(MOCK / "notifications.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "title": title,
                            "message": message}) + "\n")


class Store:
    """SQLite transcript. Thread-safe via one lock (writes are rare: one per utterance)."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY, ts_start REAL, ts_end REAL, text TEXT,
                wav TEXT, offset_s REAL, asr_s REAL, meeting_id INTEGER);
            CREATE TABLE IF NOT EXISTS commands (
                id INTEGER PRIMARY KEY, ts REAL, text TEXT, segment_id INTEGER, status TEXT);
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
        self.awaiting_until = 0.0  # set by a bare wake phrase
        self.meetings = meeting.Meetings(self.store, self.data, notify, log)

    # --- called from the asyncio loop -------------------------------------------------------
    def audio(self, pcm, wav, offset_s):
        """pcm: int16 bytes ending at `offset_s` into `wav`."""
        self.meetings.audio(pcm)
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
        if kind == "short":
            self.meetings.toggle("button")
        else:  # long press: mark this moment
            self.store.insert("INSERT INTO commands (ts, text, status) VALUES (?, '[bookmark]', 'done')",
                              (time.time(),))
            self.log("bookmark")
            notify("Bookmark", time.strftime("%H:%M:%S"))

    # --- called from the transcriber thread -------------------------------------------------
    def on_text(self, m):
        self.meetings.heard()
        m["id"] = self.store.insert(
            "INSERT INTO segments (ts_start, ts_end, text, wav, offset_s, asr_s, meeting_id) VALUES (?,?,?,?,?,?,?)",
            (m["ts_start"], m["ts_end"], m["text"], m["wav"], m["offset_s"], m["asr_s"], self.meetings.id))
        self.log("heard " + json.dumps({k: m[k] for k in ("id", "text", "asr_s", "backlog")}))
        cmd = wake(m["text"])
        if cmd is None and m["ts_start"] <= self.awaiting_until:
            cmd = m["text"].strip().rstrip(".!?")
        if cmd == "":
            self.awaiting_until = m["ts_end"] + FOLLOW_UP_S
            self.log("wake phrase, waiting for command")
        elif cmd is not None:
            self.awaiting_until = 0.0
            self.command(cmd, m)

    def command(self, cmd, m):
        cid = self.store.insert("INSERT INTO commands (ts, text, segment_id, status) VALUES (?,?,?,?)",
                                (m["ts_start"], cmd, m["id"], "heard"))
        self.log(f"command #{cid}: {cmd}")
        intent = meeting_intent(cmd, self.meetings.active)
        if intent == "end":
            done = self.meetings.stop("voice")
        elif intent == "start":
            done = self.meetings.start("voice", since=m["ts_end"])
        else:  # LLM latency (~2-5 s) must not stall the transcriber thread
            threading.Thread(target=self.act, args=(cid, cmd, m), daemon=True).start()
            return
        self.store.q("UPDATE commands SET status=? WHERE id=?", ("done" if done else "noop", cid))

    def act(self, cid, cmd, m):
        try:
            ctx = "\n".join(t for (t,) in self.store.q(
                "SELECT text FROM segments WHERE ts_end >= ? AND id < ? ORDER BY id",
                (m["ts_start"] - 300, m["id"])))
            out = actions.route(cmd, ctx)
            status, title, msg = actions.execute(out)
            self.log(f"command #{cid} -> {json.dumps(out)}")
        except Exception as e:
            status, title, msg = "failed", "Listener: command failed", f"{cmd}: {e}"
            self.log(f"command #{cid} failed: {e!r}")
        self.store.q("UPDATE commands SET status=? WHERE id=?", (status, cid))
        notify(title, msg)
