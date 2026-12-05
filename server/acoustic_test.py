"""End-to-end acoustic test: Piper speech -> speakers -> real mic/ESP32 -> server. Checks the DB.
Needs ingest.py running and the device connected.

  python acoustic_test.py wake
"""
import difflib
import pathlib
import sqlite3
import sys
import time

import numpy as np

import sim

DB = pathlib.Path(__file__).resolve().parent / "data" / "listener.db"

WAKE = [  # (voice, line, expected command or None)
    ("a", "Hey Listener, remind me to call Sam at three o clock tomorrow.", "remind me to call Sam at 3 o'clock tomorrow"),
    ("b", "So I think the demo went pretty well overall.", None),
    ("a", "Hey Listener.", None),
    ("a", "Add oat milk to the shopping list.", "Add oat milk to the shopping list"),
    ("b", "Listen, I think we should ship it on Friday.", None),
    ("b", "Okay Listener, note that the launch moved to next Tuesday.", "note that the launch moved to next Tuesday"),
]


MEETING = [
    ("a", "Okay, let's go through the launch plan.", None),
    ("b", "The landing page is almost done, the copy will be finished by Wednesday.", None),
    ("a", "Great. I'll send the pricing deck to finance by Friday.", None),
    ("b", "We also decided to push the webinar to the second week of January.", None),
    ("a", "Sounds good. Priya will book the venue.", None),
    ("b", "Perfect. And can you review the press release?", None),
    ("a", "Sure, I'll review the press release tomorrow morning.", None),
]
MOCK = pathlib.Path(__file__).resolve().parent.parent / "mock"


def rows(sql, since):
    with sqlite3.connect(DB) as db:
        return db.execute(sql, (since,)).fetchall()


def run(script, gap=2.0, settle=12):
    t0 = time.time()
    audio = np.concatenate(sum([[sim.synth(line, v), sim.silence(gap)] for v, line, _ in script],
                               [sim.silence(1.5)]))  # USB speakers clip the first ~0.5 s after idle
    sim.play(audio)
    time.sleep(settle)  # last utterance: VAD tail + Whisper
    return t0


def similar(a, b):
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum() or c == " ").split()
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def check_wake():
    t0 = run(WAKE)
    heard = [r[0] for r in rows("SELECT text FROM segments WHERE ts_end >= ? ORDER BY id", t0)]
    cmds = [r[0] for r in rows("SELECT text FROM commands WHERE ts >= ? ORDER BY id", t0)]
    want = [c for *_, c in WAKE if c]
    print("heard:", *heard, sep="\n  ")
    print("commands:", *cmds, sep="\n  ")
    ok = len(cmds) == len(want) and all(similar(c, w) > 0.8 for c, w in zip(cmds, want))
    print("PASS" if ok else f"FAIL: want {want}")
    return ok


def wait_meeting(t0, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        r = rows("SELECT id, status, title, note FROM meetings WHERE ts_start >= ? ORDER BY id DESC", t0)
        if r and r[0][1] in ("done", "failed"):
            return r[0]
        time.sleep(3)
    r = rows("SELECT id, status, title, note FROM meetings WHERE ts_start >= ? ORDER BY id DESC", t0)
    return r[0] if r else None


def check_meeting(via="voice"):
    """via=voice: "Hey Listener, start/end meeting"; via=button: simulated BOOT taps."""
    jama_before = (MOCK / "jama_inbox.jsonl").read_text().count("\n") if (MOCK / "jama_inbox.jsonl").exists() else 0
    t0 = time.time()
    if via == "button":
        sim.press(1)
        time.sleep(1)
        run(MEETING, gap=1.0, settle=3)
        sim.press(1)
    else:
        run([("a", "Hey Listener, start the meeting.", None)] + MEETING + [("a", "Hey Listener, end the meeting.", None)],
            gap=1.0, settle=6)
    m = wait_meeting(t0)
    print("meeting:", m)
    jama = (MOCK / "jama_inbox.jsonl").read_text().splitlines()[jama_before:] if (MOCK / "jama_inbox.jsonl").exists() else []
    print("jama inbox:", *jama, sep="\n  ")
    ok = bool(m) and m[1] == "done" and pathlib.Path(m[3]).exists() and len(jama) == 1 \
        and any("pricing deck" in j.lower() for j in jama) and any("press release" in j.lower() for j in jama)
    if m and m[3] and pathlib.Path(m[3]).exists():
        print(pathlib.Path(m[3]).read_text().split("## Transcript")[0])
    print("PASS" if ok else "FAIL")
    return ok


ACTIONS = [
    ("b", "Can you send me the Q3 numbers before Monday?", None),
    ("a", "Hey Listener, add that to my inbox.", "inbox"),
    ("a", "Hey Listener, note that the launch moved to next Tuesday.", "note"),
    ("a", "Hey Listener, what day is it today?", "reply"),
]


def check_actions():
    lines = lambda p: p.read_text().splitlines() if p.exists() else []
    jama, notes = MOCK / "jama_inbox.jsonl", MOCK / "notifications.jsonl"
    j0, n0 = len(lines(jama)), len(lines(notes))
    t0 = run(ACTIONS, gap=3.0, settle=20)
    cmds = rows("SELECT text, status FROM commands WHERE ts >= ? ORDER BY id", t0)
    new_jama, pushes = lines(jama)[j0:], lines(notes)[n0:]
    print("commands:", *cmds, sep="\n  ")
    print("jama:", *new_jama, sep="\n  ")
    print("notifications:", *pushes, sep="\n  ")
    ok = (len(cmds) == 3 and all(s == "done" for _, s in cmds) and len(new_jama) == 1
          and "q3" in new_jama[0].lower() and any('"Noted"' in p and "tuesday" in p.lower() for p in pushes)
          and any('"Listener"' in p and "saturday" in p.lower() for p in pushes))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    tests = {"actions": check_actions, "wake": check_wake, "meeting": check_meeting, "meeting-button": lambda: check_meeting("button")}
    sys.exit(0 if tests[sys.argv[1]]() else 1)
