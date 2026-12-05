"""P3: meeting mode. Start/stop (BOOT tap or "Hey Listener, start/end meeting"), record the meeting
to its own WAV, then: re-transcribe with large-v3-turbo -> LLM summary (OpenRouter) ->
Obsidian note + Jama inbox items for my action items. Obsidian/Jama/Gotify are mocked as files.
"""
import collections
import datetime
import json
import os
import pathlib
import re
import threading
import time
import traceback
import urllib.request
import wave

import numpy as np

import stt

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock"
VAULT = MOCK / "vault" / "Meetings"           # real: <vault>/Meetings
JAMA = MOCK / "jama_inbox.jsonl"              # real: POST /app.v1.InboxService/CreateInboxItems
MODELS = ["anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5"]
AUTO_END_S = 600                              # no speech this long -> meeting ends itself
FINAL_ASR = "large-v3-turbo"

PROMPT = """You turn a raw meeting transcript into notes. The transcript comes from a single desk
microphone belonging to the OWNER, with no speaker labels; it may contain ASR errors and the
owner's voice-assistant commands ("Hey Listener, ...") which you must ignore.

Return ONLY a JSON object:
{"title": "<3-8 word title>",
 "summary": ["<bullet>", ...],
 "decisions": ["<decision>", ...],
 "action_items": [{"owner": "me" | "<name>" | "unassigned", "text": "<imperative task>", "due": "<due date phrase or null>"}]}

owner = "me" when the item is for the OWNER: first-person commitments ("I'll", "I will", "let me",
"I need to") or things explicitly asked of the person being addressed as "you" by name-less
requests aimed at the owner. There are no speaker labels, so you cannot tell who said an "I'll ...":
EVERY first-person commitment is owner "me", never "unassigned" (false positives are fine; the
owner triages them). Items clearly taken by a named person get that name. Keep "text"
short and self-contained (someone reading it in a todo list without context must understand it).
Use empty lists when there is nothing."""


def _key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY not set (env or .env)")


def llm_json(system, user, models=MODELS, tries=3):
    """OpenRouter chat -> parsed JSON object. Retries with backoff, then falls back a model."""
    last = None
    for model in models:
        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({"model": model, "temperature": 0.2, "messages": [
                        {"role": "system", "content": system}, {"role": "user", "content": user}]}).encode(),
                    headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json",
                             "X-Title": "TheListener"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    content = json.load(r)["choices"][0]["message"]["content"]
                return json.loads(re.search(r"\{.*\}", content, re.S).group(0)), model
            except Exception as e:  # network, HTTP, bad JSON: all retryable
                last = e
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM failed on all models: {last!r}")


def jama_inbox(texts):
    """Mock of Connect-RPC CreateInboxItems: each line is exactly the request body."""
    MOCK.mkdir(exist_ok=True)
    with open(JAMA, "a") as f:
        f.write(json.dumps({"texts": texts}) + "\n")


def _slug(s):
    return re.sub(r"[^\w\- ]", "", s).strip()[:60] or "Meeting"


class Meetings:
    def __init__(self, store, data_dir, notify, log=print):
        self.store, self.notify, self.log = store, notify, log
        self.dir = pathlib.Path(data_dir) / "meetings"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.id = self.wav = None
        self.last_speech = 0.0
        # Last ~10 s of audio: a voice "start meeting" is recognized ~2.5 s after it's said, so the
        # meeting backfills from the end of the command instead of losing the first words.
        self.recent = collections.deque(maxlen=10 * stt.RATE // stt.FRAME)
        self._turbo = None
        self._turbo_lock = threading.Lock()
        self._asr_lock = threading.Lock()   # one heavy re-transcription at a time
        # Crash recovery: anything left recording/processing gets finished now.
        for (mid,) in store.q("SELECT id FROM meetings WHERE status IN ('recording','processing')"):
            self.log(f"recovering meeting #{mid}")
            store.q("UPDATE meetings SET status='processing', ts_end=COALESCE(ts_end, ?) WHERE id=?",
                    (time.time(), mid))
            threading.Thread(target=self.finalize, args=(mid,), daemon=True).start()

    @property
    def active(self):
        return self.id is not None

    def start(self, source, since=None):
        """since: wall-clock time to backfill from (voice commands); None = from now."""
        with self.lock:
            if self.active:
                return False
            now = time.time()
            self.id = self.store.insert(
                "INSERT INTO meetings (ts_start, status) VALUES (?, 'recording')", (now,))
            path = self.dir / f"{self.id}.wav"
            self.wav = wave.open(str(path), "wb")
            self.wav.setnchannels(1), self.wav.setsampwidth(2), self.wav.setframerate(stt.RATE)
            if since is not None:
                self.wav.writeframes(b"".join(pcm for ts, pcm in self.recent if ts >= since))
            self.store.q("UPDATE meetings SET wav=? WHERE id=?", (str(path), self.id))
            self.last_speech = now
        self.log(f"meeting #{self.id} started ({source})")
        self.notify("Meeting started", f"#{self.id} via {source}")
        return True

    def stop(self, source):
        with self.lock:
            if not self.active:
                return False
            mid, self.id = self.id, None
            self.wav.close()
            self.wav = None
            self.store.q("UPDATE meetings SET ts_end=?, status='processing' WHERE id=?", (time.time(), mid))
        self.log(f"meeting #{mid} ended ({source}), processing")
        self.notify("Meeting ended", f"#{mid} via {source}; writing notes")
        threading.Thread(target=self.finalize, args=(mid,), daemon=True).start()
        return True

    def toggle(self, source):
        return self.stop(source) if self.active else self.start(source)

    def audio(self, pcm):
        """Every frame (asyncio thread). Records while active; ends forgotten meetings."""
        with self.lock:
            self.recent.append((time.time(), pcm))
            if self.wav:
                self.wav.writeframes(pcm)
        if self.active and time.time() - self.last_speech > AUTO_END_S:
            self.stop("auto: silence")

    def heard(self):
        self.last_speech = time.time()

    # --- processing (own thread per meeting) ---------------------------------------------------
    def turbo(self):
        with self._turbo_lock:
            if self._turbo is None:
                from faster_whisper import WhisperModel
                self._turbo = WhisperModel(FINAL_ASR, device="cpu", compute_type="int8",
                                           cpu_threads=max(1, (os.cpu_count() or 2) // 2))
            return self._turbo

    def finalize(self, mid):
        try:
            self._finalize(mid)
        except Exception:
            self.log(f"meeting #{mid} processing failed:\n{traceback.format_exc()}")
            self.store.q("UPDATE meetings SET status='failed' WHERE id=?", (mid,))
            self.notify("Meeting notes FAILED", f"#{mid}: see server log; audio kept")

    def _finalize(self, mid):
        (ts_start, ts_end, path), = self.store.q("SELECT ts_start, ts_end, wav FROM meetings WHERE id=?", (mid,))
        t = time.time()
        with wave.open(path) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        lines = []
        if len(audio) > stt.RATE:
            with self._asr_lock:
                segs, _ = self.turbo().transcribe(audio.astype(np.float32) / 32768, language="en",
                                                  beam_size=5, vad_filter=True)
                lines = [f"[{int(s.start // 60):02d}:{int(s.start % 60):02d}] {s.text.strip()}" for s in segs]
        asr_s = time.time() - t
        self.log(f"meeting #{mid}: {len(audio) / stt.RATE:.0f}s audio re-transcribed in {asr_s:.0f}s")
        transcript = "\n".join(lines)
        start = datetime.datetime.fromtimestamp(ts_start)
        if not transcript.strip():
            notes, model = {"title": "Empty meeting", "summary": [], "decisions": [], "action_items": []}, None
        else:
            try:
                notes, model = llm_json(PROMPT, transcript)
            except Exception as e:  # keep the transcript even if the LLM is down
                self.log(f"meeting #{mid}: {e}")
                notes, model = {"title": "Meeting (summary failed)", "summary": [f"LLM error: {e}"],
                                "decisions": [], "action_items": []}, None
        title = _slug(notes.get("title") or "Meeting")
        note = self.write_note(mid, start, ts_end - ts_start, title, notes, transcript, model)
        mine = [a for a in notes.get("action_items", []) if str(a.get("owner", "")).lower() == "me"]
        if mine:
            jama_inbox([self._item_text(a, title) for a in mine])
        self.store.q("UPDATE meetings SET title=?, note=?, status='done' WHERE id=?", (title, str(note), mid))
        self.log(f"meeting #{mid} done: {title!r}, {len(mine)} inbox items, note {note.name}")
        self.notify("Meeting notes ready", f"{title}: {len(mine)} action item(s) sent to inbox")

    @staticmethod
    def _item_text(a, title):
        due = f" (due {a['due']})" if a.get("due") else ""
        return f"{a['text']}{due} [from meeting: {title}]"

    def write_note(self, mid, start, dur_s, title, notes, transcript, model):
        VAULT.mkdir(parents=True, exist_ok=True)
        path = VAULT / f"{start:%Y-%m-%d %H%M} {title}.md"
        items = notes.get("action_items", [])
        is_me = lambda a: str(a.get("owner", "")).lower() == "me"
        fmt_item = lambda a: (f"- [ ] {a['text']}" + (f" — due {a['due']}" if a.get("due") else "")
                              + ("" if is_me(a) else f" ({a.get('owner')})"))
        section = lambda name, lines: [f"## {name}", *(lines or ["- (none)"]), ""]
        body = [
            "---", f"date: {start:%Y-%m-%d}", f"time: {start:%H:%M}", f"duration_min: {round(dur_s / 60)}",
            "tags: [meeting, listener]", f"listener_meeting_id: {mid}", f"summary_model: {model}", "---", "",
            f"# {title}", "",
            *section("Summary", [f"- {b}" for b in notes.get("summary", [])]),
            *section("Decisions", [f"- {d}" for d in notes.get("decisions", [])]),
            *section("My action items", [fmt_item(a) for a in items if is_me(a)]),
            *section("Other action items", [fmt_item(a) for a in items if not is_me(a)]),
            "## Transcript", "", "<details><summary>Full transcript (auto, may contain errors)</summary>", "",
            transcript or "(empty)", "", "</details>", "",
        ]
        path.write_text("\n".join(body))
        return path
