import hashlib
import itertools
import json
import queue
import sqlite3
import threading
import time

import httpx

import config
import prompts

SYSTEM = prompts.PRESETS.get(config.JANITOR_PROMPT, prompts.PRESETS["balanced"])
if config.JANITOR_PROMPT != "autonomous":
    SYSTEM += ("\nA request for general information that does not depend on earlier "
               "messages, such as 'what is X' or 'tell me about X', is standalone_fact.")
if config.AGGRESSIVENESS >= 8:
    SYSTEM += "\nThe user wants the smallest possible prompt. Drop anything not clearly needed."
elif config.AGGRESSIVENESS <= 3:
    SYSTEM += "\nThe user wants maximum recall. Keep anything that might be referred to later."

SHORT = 40              # messages this short are judged together with the question before them
PERSIST = config.PERSIST_VERDICTS
KEEP_DAYS = 7           # persisted verdicts older than this are deleted on startup

_ASKING = ("?", "want me to", "should i", "would you like", "shall i", "do you want",
           "let me know", "i can ", "i could ", "if you'd like", "if you like",
           "feel free to", "happy to", "ready when you", "want to proceed")

_verdicts = {}          # key -> (label, confidence)   (RAM)
_pending = set()        # keys waiting in the queue
_queue = queue.Queue()
_lock = threading.Lock()
_active = {}            # requests currently running: id -> start time
_ids = itertools.count()
STALE = 600             # ignore requests that look stuck for 10 minutes


def context_for(prev_assistant, text):
    """Short replies depend on what was asked before them. Long messages stand alone."""
    tail = prev_assistant.strip()[-400:]
    if len(text.strip()) <= SHORT and any(p in tail.lower() for p in _ASKING):
        return tail[-200:]
    return ""


def _key(prev_assistant, text):
    raw = f"{config.JANITOR_MODEL}|{SYSTEM}|{context_for(prev_assistant, text)}|{text.strip()}"
    return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()


# ---------- EXPERIMENTAL optional storage (off by default) ----------

def _db():
    db = sqlite3.connect(config.DB_FILE)
    db.execute("CREATE TABLE IF NOT EXISTS verdicts2 "
               "(key TEXT PRIMARY KEY, label TEXT, conf INTEGER, ts REAL)")
    return db


def _startup_storage():
    try:
        db = sqlite3.connect(config.DB_FILE)
        if not PERSIST:
            # default: remove anything an earlier version left on disk
            had = db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                             "AND name IN ('verdicts', 'verdicts2')").fetchall()
            db.execute("DROP TABLE IF EXISTS verdicts")
            db.execute("DROP TABLE IF EXISTS verdicts2")
            db.commit()
            db.close()
            if had:
                print("   removed saved judgments from proxy.db (persistence is off)")
            return
        db.close()
        db = _db()
        db.execute("DROP TABLE IF EXISTS verdicts")       # old format
        db.execute("DELETE FROM verdicts2 WHERE ts < ?", (time.time() - KEEP_DAYS * 86400,))
        db.commit()
        for key, label, conf in db.execute("SELECT key, label, conf FROM verdicts2"):
            _verdicts[key] = (label, conf)
        db.close()
        print(f"   EXPERIMENTAL: loaded {len(_verdicts)} saved judgments (kept {KEEP_DAYS} days)")
    except Exception as e:
        print(f"   storage setup problem: {e!r}")


def _store(key, label, conf):
    if not PERSIST:
        return
    try:
        db = _db()
        db.execute("INSERT OR REPLACE INTO verdicts2 (key, label, conf, ts) VALUES (?, ?, ?, ?)",
                   (key, label, conf, time.time()))
        db.commit()
        db.close()
    except Exception as e:
        print(f"   could not save verdict: {e!r}")


# ---------- the model call ----------

def classify_now(prev_assistant, text, next_assistant):
    """Calls the judge model. Returns (label, confidence) or None on error."""
    ctx = context_for(prev_assistant, text)
    prompt = (f"Previous assistant message: {ctx[:300]}\n"
              f"Message to judge: {text[:400]}\n"
              f"Assistant's reply to it: {next_assistant[:200]}")
    try:
        r = httpx.post(config.BACKEND + "/api/chat", json={
            "model": config.JANITOR_MODEL, "stream": False, "format": "json",
            "keep_alive": "30m",
            "options": {"num_gpu": 0, "temperature": 0, "num_predict": 40},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}]}, timeout=120)
        out = json.loads(r.json()["message"]["content"])
        return str(out.get("label", "other")).lower(), min(int(out.get("confidence", 0)), 10)
    except Exception as e:
        print(f"   judge ERROR (will retry later): {e!r}")
        return None


# ---------- background worker ----------

def begin():
    """Call when a chat request starts. Returns a token for end()."""
    token = next(_ids)
    _active[token] = time.time()
    return token


def end(token):
    _active.pop(token, None)


def _busy():
    now = time.time()
    return any(now - t < STALE for t in list(_active.values()))


def submit(prev_assistant, text, next_assistant):
    """Queue a message for judging if it has no verdict yet. Never blocks."""
    if config.JANITOR_MODE != "smart" or not text.strip():
        return
    if not next_assistant.strip():
        return                      # no reply yet: wait until the full pair exists
    key = _key(prev_assistant, text)
    with _lock:
        if key in _verdicts or key in _pending:
            return
        _pending.add(key)
    _queue.put((key, prev_assistant, text, next_assistant))


def _worker():
    while True:
        key, prev, text, nxt = _queue.get()
        while _busy():              # wait until the user and Dolphin are idle
            time.sleep(0.3)
        result = classify_now(prev, text, nxt)
        with _lock:
            _pending.discard(key)
        if result is None:
            time.sleep(5)           # back off, the message is re-queued on a later request
            continue
        _verdicts[key] = result
        _store(key, *result)
        print(f"   judge: {result[0]} {result[1]}/10 <- {text[:40]}")


if config.JANITOR_MODE == "smart":
    _startup_storage()
    threading.Thread(target=_worker, daemon=True).start()


# ---------- used by the trimming code (never calls the model) ----------

def droppable(prev_assistant, text, next_assistant, kind):
    """kind is 'acknowledgment' or 'standalone_fact'. No verdict yet means keep."""
    if kind == "acknowledgment" and len(text.strip()) > 40:
        return False
    verdict = _verdicts.get(_key(prev_assistant, text))
    if verdict is None:
        return False
    label, conf = verdict
    need = max(4, 9 - config.AGGRESSIVENESS // 2)   # aggressiveness 1 -> 9, 5 -> 7, 10 -> 4
    if conf < need:
        return False
    if label == "drop":     # the 'autonomous' preset answers drop/keep
        return kind == "standalone_fact" or len(text.strip()) <= 40
    return label == kind


if __name__ == "__main__":
    tests = [("", "ok thanks", ""),
             ("Want me to continue?", "yes", "Continuing."),
             ("Paris is the capital of France.", "yes", "Anything else?"),
             ("I can also write a summary.", "go ahead", "Here it is."),
             ("", "talk like a pirate", "Aye aye."),
             ("", "boring", "Sorry to hear that."),
             ("", "what is the capital of France", "Paris.")]
    for p, t, n in tests:
        print(classify_now(p, t, n), "<-", repr(p[:30]), "|", t)