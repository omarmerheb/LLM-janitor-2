import re

import httpx

import config
from qa_filter import INSTRUCTION_WORDS

MODEL = config.JANITOR_MODEL
URL = config.BACKEND + "/api/chat"

SYSTEM = ("You classify chat messages. Reply with exactly one word: YES or NO. "
          "YES means the message is only an acknowledgment or filler with no question, "
          "request, or new information. NO means it contains a question, request, or information.")

EXAMPLES = [
    ("ok", "YES"),
    ("thanks a lot", "YES"),
    ("what is the capital of France?", "NO"),
    ("make it shorter", "NO"),
    ("got it, makes sense", "YES"),
    ("are you sure?", "NO"),
    ("What is 5+5?", "NO"),
    ("cool", "YES"),
    ("alright then", "YES"),
    ("lol that's funny", "YES"),
    ("good evening", "YES"),
    ("hmm ok", "YES"),
    ("yes", "NO"),
    ("exactly what I wanted", "NO"),
]

# If the assistant's last message contains one of these, the user's reply is an answer
ASKING = ("?", "want me to", "should i", "would you like", "shall i", "do you want",
          "let me know", "i can ", "i could ", "if you'd like", "if you like",
          "feel free to", "happy to", "ready when you", "want to proceed")


def asked_something(prev_assistant):
    return any(p in prev_assistant.lower()[-400:] for p in ASKING)


def ask_model(text):
    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": text})
    r = httpx.post(
        URL,
        json={
            "model": MODEL,
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_gpu": 0, "temperature": 0, "num_predict": 3},
            "messages": messages,
        },
        timeout=120,
    )
    return r.json()["message"]["content"].strip().upper().startswith("YES")


def why(text, prev_assistant=""):
    """Returns (is_throwaway, reason)."""
    t = text.strip()
    if prev_assistant and asked_something(prev_assistant):
        return False, "answering the assistant's question"
    if "?" in t:
        return False, "question mark"
    if len(t) > 40:
        return False, "too long"
    if any(ch.isdigit() for ch in t):
        return False, "has digit"
    words = re.findall(r"[a-z']+", t.lower())
    hit = [w for w in words if w in INSTRUCTION_WORDS]
    if hit:
        return False, f"instruction word: {hit}"
    return ask_model(t), "asked model"


def is_throwaway(text, prev_assistant=""):
    return why(text, prev_assistant)[0]


if __name__ == "__main__":
    for t in ["ok got it", "thanks!", "What is 3+3?", "give shorter answers", "perfect"]:
        print(f"{is_throwaway(t)!s:6} <- {t}")