"""P4: non-meeting "Hey Listener, ..." commands -> one LLM call picks an action -> run it.
Actions: inbox (Jama), note (Obsidian daily note), reply (answer as a notification).
"""
import datetime
import json

import meeting

DAILY = meeting.MOCK / "vault" / "Daily"   # real: <vault>/Daily

PROMPT = """You are the desk assistant "Listener". The OWNER spoke a voice command (transcribed by
ASR, may contain errors). Recent room transcript is given for context ("that", "what she said").
Current time: {now}.

Pick exactly one action and return ONLY a JSON object:
- {{"action": "inbox", "texts": ["<task>", ...]}}  tasks/reminders/todos/"add X to the list".
  Each text is a short, self-contained imperative a todo list reader understands without context.
  Keep due dates/times in the text with absolute dates ("Call Sam (due Sat Dec 6, 3 PM)").
- {{"action": "note", "text": "<note>"}}  "note that ...", "remember ...", "write down ...":
  a cleaned-up, self-contained statement of the fact.
- {{"action": "reply", "text": "<answer>"}}  questions or anything else; answer briefly
  (it is shown as a phone notification). If the command is unintelligible, say so."""


def route(cmd, context, llm=meeting.llm_json, now=None):
    now = now or datetime.datetime.now()
    user = f"Recent transcript:\n{context or '(none)'}\n\nCommand: {cmd}"
    out, _ = llm(PROMPT.format(now=f"{now:%A %Y-%m-%d %H:%M}"), user)
    return out


def execute(out, now=None):
    """Run the routed action -> (status, notification title, message)."""
    now = now or datetime.datetime.now()
    act = out.get("action")
    if act == "inbox" and out.get("texts"):
        texts = [str(t) for t in out["texts"]]
        meeting.jama_inbox(texts)
        return "done", "Added to inbox", "\n".join(texts)
    if act == "note" and out.get("text"):
        DAILY.mkdir(parents=True, exist_ok=True)
        path = DAILY / f"{now:%Y-%m-%d}.md"
        with open(path, "a") as f:
            f.write(f"- {now:%H:%M} {out['text']} #listener\n")
        return "done", "Noted", out["text"]
    if act == "reply" and out.get("text"):
        return "done", "Listener", out["text"]
    return "failed", "Listener: didn't get that", json.dumps(out)[:200]


if __name__ == "__main__":  # self-check, no network
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        meeting.MOCK, meeting.JAMA, DAILY = pathlib.Path(d), pathlib.Path(d) / "j.jsonl", pathlib.Path(d) / "Daily"
        now = datetime.datetime(2026, 12, 5, 9, 30)
        seen = {}
        fake = lambda sys, user: (seen.update(sys=sys, user=user) or {"action": "inbox", "texts": ["Call Sam"]}, "m")
        assert route("remind me to call Sam", "a: hi", fake, now) == {"action": "inbox", "texts": ["Call Sam"]}
        assert "Saturday 2026-12-05 09:30" in seen["sys"]
        assert "Command: remind me to call Sam" in seen["user"]
        assert execute({"action": "inbox", "texts": ["Call Sam"]}, now)[0] == "done"
        assert json.loads(meeting.JAMA.read_text()) == {"texts": ["Call Sam"]}
        assert execute({"action": "note", "text": "Launch moved"}, now)[0] == "done"
        assert (DAILY / "2026-12-05.md").read_text() == "- 09:30 Launch moved #listener\n"
        assert execute({"action": "reply", "text": "42"}, now) == ("done", "Listener", "42")
        assert execute({"action": "inbox", "texts": []}, now)[0] == "failed"
        assert execute({}, now)[0] == "failed"
    print("ok")
