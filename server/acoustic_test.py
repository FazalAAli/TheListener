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


def rows(sql, since):
    with sqlite3.connect(DB) as db:
        return db.execute(sql, (since,)).fetchall()


def run(script, gap=2.0, settle=12):
    t0 = time.time()
    audio = np.concatenate(sum([[sim.synth(line, v), sim.silence(gap)] for v, line, _ in script],
                               [sim.silence(0.5)]))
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


if __name__ == "__main__":
    sys.exit(0 if {"wake": check_wake}[sys.argv[1]]() else 1)
