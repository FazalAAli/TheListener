"""P1: Silero VAD segmentation + faster-whisper transcription of the 16 kHz int16 frame stream.

faster-whisper ships Silero VAD (onnx), so no torch/RealtimeSTT. The VAD runs per 512-sample
frame (the device's frame size) with its LSTM state carried, i.e. true streaming.
"""
import collections
import os
import queue
import threading
import time
import traceback

import numpy as np

RATE, FRAME = 16000, 512
SPEECH_P, SILENCE_P = 0.5, 0.35   # hysteresis: in between counts as neither
PREROLL = 16                      # frames (~0.5 s) kept from before onset; 320 ms clipped "Hey"
END_SILENCE = 22                  # frames (~700 ms) of silence end an utterance
MIN_SPEECH = 8                    # frames (~250 ms) of speech, else dropped (clicks, typing)
MAX_FRAMES = 28 * RATE // FRAME   # force-cut under Whisper's 30 s window


class Vad:
    """Streaming Silero: frame (512 int16) -> speech probability."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def __call__(self, frame):
        x = frame.astype(np.float32) / 32768
        inp = np.concatenate([self.ctx, x])[None, :]
        out, self.h, self.c = self.session.run(None, {"input": inp, "h": self.h, "c": self.c})
        self.ctx = x[-64:]
        return float(np.ravel(out)[0])


class Segmenter:
    """Feed 512-sample int16 frames; returns a finished utterance (int16 array) or None.

    `vad` is any callable frame -> probability, so the logic is testable without models.
    """

    def __init__(self, vad):
        self.vad = vad
        self.pre = collections.deque(maxlen=PREROLL)
        self.buf = None

    @property
    def active(self):
        return self.buf is not None

    def feed(self, frame):
        p = self.vad(frame)
        if self.buf is None:
            self.pre.append(frame)
            if p >= SPEECH_P:
                self.buf, self.speech, self.silence = list(self.pre), 1, 0
                self.pre.clear()
            return None
        self.buf.append(frame)
        if p >= SPEECH_P:
            self.speech, self.silence = self.speech + 1, 0
        elif p < SILENCE_P:
            self.silence += 1
        if self.silence < END_SILENCE and len(self.buf) < MAX_FRAMES:
            return None
        audio, keep = np.concatenate(self.buf), self.speech >= MIN_SPEECH
        self.buf = None
        return audio if keep else None


class Transcriber(threading.Thread):
    """Single worker: (audio, meta) jobs -> on_text(text, meta). Whisper is CPU-heavy, so it runs
    off the asyncio loop. ponytail: one queue, no backpressure; add a cap if it ever falls behind."""

    def __init__(self, on_text, model="small.en", hotwords=None):
        super().__init__(daemon=True)
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, device="cpu", compute_type="int8",
                                  cpu_threads=max(1, (os.cpu_count() or 2) // 2))
        self.on_text, self.hotwords, self.q = on_text, hotwords, queue.Queue()

    def submit(self, audio, meta):
        self.q.put((audio, meta))

    def run(self):
        while True:  # never let one bad utterance kill transcription for good
            audio, meta = self.q.get()
            try:
                t = time.time()
                meta["text"] = transcribe(self.model, audio, hotwords=self.hotwords)
                meta["asr_s"] = round(time.time() - t, 2)
                meta["backlog"] = self.q.qsize()
                if meta["text"]:
                    self.on_text(meta)
            except Exception:
                print("transcriber error:\n" + traceback.format_exc(), flush=True)


def transcribe(model, audio, **kw):
    """int16 array -> text. Drops Whisper's classic silence hallucinations ("Thank you.") using
    its own no-speech heuristic."""
    segs, _ = model.transcribe(audio.astype(np.float32) / 32768, language="en", beam_size=5,
                               vad_filter=False, condition_on_previous_text=False, **kw)
    keep = [s.text.strip() for s in segs if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
    return " ".join(keep).strip()
