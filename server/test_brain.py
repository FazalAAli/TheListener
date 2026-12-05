"""Self-check: wake phrase parsing + segmenter logic (no models). Run: python test_brain.py"""
import numpy as np

import brain
import stt

WAKE_CASES = {
    "Hey Listener, remind me to call Sam.": "remind me to call Sam",
    "listener remind me to call Sam at 3 o'clock tomorrow": "remind me to call Sam at 3 o'clock tomorrow",
    "Hey, Lisner. Add milk to the list.": "Add milk to the list",
    "Hey listener.": "",
    "Hey, listen": "",                      # Whisper's usual take on a lone "Hey Listener."
    "Okay, listener, note that the launch moved to next Tuesday.": "note that the launch moved to next Tuesday",
    "So anyway, hey Listener, note that the demo moved to Friday.": "note that the demo moved to Friday",
    "Hey, listen, I think we should ship it.": None,
    "Listen, I think we should ship it.": None,
    "Our listeners really liked the episode.": None,
    "The quarterly numbers look fine.": None,
    "Hey Sam, how are you?": None,
    "I was listening to a podcast.": None,
}
for text, want in WAKE_CASES.items():
    assert brain.wake(text) == want, (text, brain.wake(text), want)

MEETING_CASES = [("start the meeting", False, "start"), ("end the meeting", True, "end"),
                 ("and the meeting", True, "end"), ("the meeting", False, "start"),
                 ("stop meeting", True, "end"), ("note that the meeting moved to Tuesday", True, None),
                 ("remind me to call Sam", True, None),
                 ("remind me to stop by after the meeting", True, None),
                 ("let's start the weekly meeting", False, "start")]
for cmd, active, want in MEETING_CASES:
    assert brain.meeting_intent(cmd, active) == want, (cmd, active, brain.meeting_intent(cmd, active), want)

# Segmenter with a fake VAD: probabilities scripted per frame.
F = np.zeros(stt.FRAME, np.int16)
probs = iter([0.0] * 5 + [0.9] * 20 + [0.0] * stt.END_SILENCE + [0.9] * 3 + [0.0] * stt.END_SILENCE)
seg = stt.Segmenter(lambda f: next(probs))
out = [u for u in (seg.feed(F) for _ in range(5 + 20 + stt.END_SILENCE + 3 + stt.END_SILENCE)) if u is not None]
assert len(out) == 1, len(out)                       # 3-frame blip dropped (< MIN_SPEECH)
assert len(out[0]) == (5 + 20 + stt.END_SILENCE) * stt.FRAME  # pre-roll(5 avail) + speech + tail

# Meeting state machine (finalize stubbed: no models/LLM).
import pathlib
import tempfile
import time
import wave

import meeting

with tempfile.TemporaryDirectory() as d:
    store, pushes = brain.Store(pathlib.Path(d) / "t.db"), []
    meeting.Meetings.finalize = lambda self, mid: pushes.append(("finalized", mid))
    m = meeting.Meetings(store, d, lambda t, msg: pushes.append(t), log=lambda s: None)
    pcm = np.ones(stt.FRAME, np.int16).tobytes()
    m.audio(pcm)                                    # pre-meeting audio, lands in `recent`
    time.sleep(0.05)
    since = time.time()
    m.audio(pcm)
    assert m.start("voice", since=since) and not m.start("button")   # double start = noop
    m.audio(pcm)
    mid = m.id
    meeting.AUTO_END_S = 0                          # silence -> auto end on next frame
    m.last_speech = time.time() - 1
    m.audio(pcm)
    time.sleep(0.2)
    assert not m.active and ("finalized", mid) in pushes, pushes
    with wave.open(store.q("SELECT wav FROM meetings WHERE id=?", (mid,))[0][0]) as w:
        assert w.getnframes() == 3 * stt.FRAME, w.getnframes()   # 1 backfilled + 2 live frames
    assert store.q("SELECT status FROM meetings WHERE id=?", (mid,))[0][0] == "processing"
print("ok")
