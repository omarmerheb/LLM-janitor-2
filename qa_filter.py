import re

import httpx

import config
import smart_judge

AGGRESSIVENESS = config.AGGRESSIVENESS


def est_tokens(text):
    return len(text) // 4 + 4   # rough: 4 characters per token


def settings(a):
    # Fraction of the context window the history may fill.
    # a=1 -> 80%, a=5 -> 64%, a=10 -> 44%
    frac = 0.8 - (a - 1) * 0.04
    return {
        "min_age": max(2, 10 - a),     # user turns that must pass after a pair
        "max_len": 40 + a * 8,         # longest question considered
        "use_model": 3 <= a <= 7,      # tiny model's veto, rules mode only
        "budget": int(config.NUM_CTX * frac),
        "recent": 14 - a,              # how many later user messages can keep a topic alive
    }


UNSAFE_WORDS = {"my", "our", "this", "that", "those", "these", "above",
                "below", "earlier", "previous", "code", "file", "it"}
UNSAFE_WORDS |= {"mistake", "wrong", "false", "actually", "isnt", "isn't", "meant"}

INSTRUCTION_WORDS = {"shorter", "longer", "brief", "briefly", "concise", "simpler",
                     "answers", "reply", "respond", "always", "never", "stop",
                     "please", "only", "just", "instead", "without", "not",
                     "dont", "didnt", "don't", "didn't", "format", "language",
                     "tone", "formal", "casual", "remember", "call"}
INSTRUCTION_WORDS |= {"yes", "no", "sure", "exactly", "right", "correct", "yep",
                      "nope", "go", "continue", "proceed", "yeah", "agreed"}

STOPWORDS = {"what", "this", "that", "with", "from", "have", "about", "which",
             "there", "their", "would", "could", "should", "your", "does",
             "tell", "when", "where", "who", "why", "how", "give", "make",
             "suggest", "recommend", "explain", "write", "show", "list",
             "name", "tip", "good", "some", "more", "like", "need", "want",
             "capital",
             # everyday words that are not topics
             "just", "easy", "done", "whats", "what's", "looking", "features",
             "impressed", "enter", "best", "thing", "things", "something",
             "anything", "nothing", "really", "very", "much", "many", "most",
             "also", "even", "still", "than", "then", "them", "they", "these",
             "those", "been", "being", "were", "will", "into", "over", "only",
             "other", "another", "same", "such", "does", "doing", "using",
             "used", "use", "know", "think", "thought", "mean", "means", "meant",
             "said", "says", "going", "want", "wanted", "wants", "kind", "sort",
             "maybe", "probably", "actually", "basically", "pretty", "quite",
             "able", "help", "helps", "work", "works", "working", "make",
             "makes", "made", "take", "takes", "come", "comes", "case", "ways",
             "different", "similar", "simple", "hard", "difficult", "etc",
             "nah", "okay", "yeah", "well", "right", "wrong", "sure", "nice",
             "cool", "great", "thanks", "thank", "please", "sorry", "ever",
             "always", "never", "again", "before", "after", "while", "since",
             "because", "though", "although", "however", "whether", "either",
             "mainly", "visually", "currently", "likely", "means", "meaning"}

SYSTEM = ("You judge a single question. Reply with one word: YES or NO. "
          "YES means the question is general knowledge that can be understood "
          "and answered with no earlier conversation. NO means it depends on "
          "earlier messages, the user's own work, or is a request to create or edit something.")

EXAMPLES = [
    ("What is the capital of France?", "YES"),
    ("How many legs does a spider have?", "YES"),
    ("And Germany?", "NO"),
    ("Make it shorter", "NO"),
    ("Why did you say that?", "NO"),
    ("Write a poem about cats", "NO"),
    ("Give shorter answers", "NO"),
    ("Reply in French from now on", "NO"),
]


def ask_model(question):
    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})
    r = httpx.post(
        config.BACKEND + "/api/chat",
        json={"model": config.JANITOR_MODEL, "stream": False, "keep_alive": "30m",
              "options": {"num_gpu": 0, "temperature": 0, "num_predict": 3},
              "messages": messages},
        timeout=120,
    )
    return r.json()["message"]["content"].strip().upper().startswith("YES")


def keywords(text):
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def meaningful_overlap(shared):
    """Two shared topic words, or one long one, keeps a pair alive."""
    return len(shared) >= 2 or any(len(w) >= 7 for w in shared)


def has_code_or_file(text):
    return "`" in text or bool(re.search(r"\w+\.(py|js|txt|md|json|csv|html)\b", text.lower()))


def looks_unsafe(question):
    if has_code_or_file(question):
        return True
    return any(w in UNSAFE_WORDS or w in INSTRUCTION_WORDS
               for w in re.findall(r"[a-z']+", question.lower()))


def find_droppable(messages, aggressiveness=AGGRESSIVENESS):
    """Returns (list of user-message indexes whose pair can be dropped, log lines)."""
    s = settings(aggressiveness)
    smart = config.JANITOR_MODE == "smart"
    mode = "smart" if smart else "rules"
    total = sum(est_tokens(m["content"]) for m in messages)
    if total <= s["budget"]:
        return [], [f"UNDER BUDGET: ~{total}/{s['budget']} tokens, nothing dropped"]

    drops, saved = [], 0
    log = [f"OVER BUDGET: ~{total}/{s['budget']} tokens ({mode} mode)"]
    for i in range(len(messages) - 1):
        if total - saved <= s["budget"]:
            log.append("BUDGET REACHED: stopped dropping")
            break
        u, a = messages[i], messages[i + 1]
        if u["role"] != "user" or a["role"] != "assistant":
            continue
        q = u["content"]
        later_users = [m["content"] for m in messages[i + 2:] if m["role"] == "user"]

        if len(later_users) < s["min_age"]:
            log.append(f"KEEP  (too recent: {len(later_users)}/{s['min_age']} turns) <- {q[:60]}")
            continue
        if len(q) > s["max_len"] * 4:
            log.append(f"KEEP  (too long) <- {q[:50]}")
            continue
        if has_code_or_file(q):
            log.append(f"KEEP  (code or file) <- {q[:60]}")
            continue
        if not smart and looks_unsafe(q):
            log.append(f"KEEP  (refers to user context) <- {q[:60]}")
            continue
        topic = keywords(q)
        if len(a["content"]) < 100:
            topic |= keywords(a["content"])
        later_words = set()
        for t in later_users[:s["recent"]]:     # only the messages right after the pair
            later_words |= keywords(t)
        shared = topic & later_words
        if meaningful_overlap(shared):
            log.append(f"KEEP  (topic mentioned again: {sorted(shared)}) <- {q[:60]}")
            continue
        if smart:
            prev = messages[i - 1]["content"] if i > 0 and messages[i - 1]["role"] == "assistant" else ""
            if not smart_judge.droppable(prev, q, a["content"], "standalone_fact"):
                log.append(f"KEEP  (model judged it worth keeping) <- {q[:60]}")
                continue
        elif s["use_model"] and not ask_model(q):
            log.append(f"KEEP  (model says not standalone) <- {q[:60]}")
            continue
        drops.append(i)
        saved += est_tokens(u["content"]) + est_tokens(a["content"])
        log.append(f"DROP  <- {q[:60]}")
    return drops, log