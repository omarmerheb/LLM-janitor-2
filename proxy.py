import hmac
import json
import sqlite3
import time
import uuid
from functools import lru_cache

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

import config
import janitor
import qa_filter
import smart_judge
from qa_filter import find_droppable

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

MAX_BODY = 5 * 1024 * 1024
ROLES = {"system", "user", "assistant", "tool"}
TIMEOUT = httpx.Timeout(900.0, connect=10.0)   # slow cards can take minutes to read a prompt

WORD_LIST = {"ok", "okay", "thanks", "thank you", "got it", "ok got it", "cool", "nice",
             "hi", "hello", "hey", "bye", "bye bye", "goodbye", "see you", "ok thanks",
             "ok thank you", "thanks!", "thx"}

META = ("did i ask", "what did i", "i asked", "i ever", "first thing", "first inquiry",
        "first question", "earlier", "we talked", "i said", "you said", "remind me",
        "what was my", "before")

NOTE = {"role": "system",
        "content": "Note: some earlier messages were removed to save space. "
                   "If asked about earlier parts of the conversation that you "
                   "cannot see, say you don't remember instead of guessing."}

# Remember the small model's answers so a message is only judged once (rules mode)
janitor.ask_model = lru_cache(maxsize=2000)(janitor.ask_model)
qa_filter.ask_model = lru_cache(maxsize=2000)(qa_filter.ask_model)


# ---------- database ----------

def init_db():
    db = sqlite3.connect(config.DB_FILE)
    db.execute("""CREATE TABLE IF NOT EXISTS dropped (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        time TEXT,
        role TEXT,
        content TEXT,
        reason TEXT,
        UNIQUE(role, content))""")
    db.commit()
    db.close()


def save_dropped(dropped):
    if not dropped:
        return
    try:
        init_db()   # recreates the table if the file was deleted
        db = sqlite3.connect(config.DB_FILE)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        db.executemany(
            "INSERT OR IGNORE INTO dropped (time, role, content, reason) VALUES (?, ?, ?, ?)",
            [(now, role, content, reason) for role, content, reason in dropped],
        )
        db.commit()
        db.close()
    except Exception as e:
        print(f"  could not save dropped messages: {e}")


# ---------- trimming ----------

def is_ack(text, prev_assistant="", orig_prev=""):
    """prev_assistant: last kept reply (for the 'was it a question' check).
    orig_prev: the message right before this one in the original chat (for verdict lookup)."""
    if prev_assistant and any(p in prev_assistant.lower()[-200:] for p in janitor.ASKING):
        return False
    if text.strip().lower().rstrip(".!") in WORD_LIST:
        return True
    if config.JANITOR_MODE == "smart":
        if qa_filter.has_code_or_file(text):
            return False
        return smart_judge.droppable(orig_prev, text, "", "acknowledgment")   # lookup only
    return janitor.is_throwaway(text, prev_assistant)


def clean(messages):
    dropped = []

    # Pass 1: acknowledgments, plus the assistant reply right after each
    kept = []
    skip_next_assistant = False
    prev_assistant = ""
    last = len(messages) - 1
    for i, m in enumerate(messages):
        orig_prev = messages[i - 1]["content"] if i > 0 and messages[i - 1]["role"] == "assistant" else ""
        if m["role"] == "user" and i != last and is_ack(m["content"], prev_assistant, orig_prev):
            dropped.append((m["role"], m["content"], "acknowledgment"))
            skip_next_assistant = True
            continue
        if skip_next_assistant and m["role"] == "assistant":
            dropped.append((m["role"], m["content"], "reply to acknowledgment"))
            skip_next_assistant = False
            continue
        skip_next_assistant = False
        if m["role"] == "assistant":
            prev_assistant = m["content"]
        kept.append(m)

    # Pass 2: old standalone Q&A pairs (skipped if the user asks about the chat itself)
    last_text = messages[-1]["content"].lower()
    if any(p in last_text for p in META):
        drops, qa_log = [], ["SKIP Q&A drop: question is about the conversation itself"]
    else:
        drops, qa_log = find_droppable(kept)
    drop_idx = set()
    for i in drops:
        drop_idx.update({i, i + 1})
    final = []
    for i, m in enumerate(kept):
        if i in drop_idx:
            dropped.append((m["role"], m["content"], "standalone Q&A"))
        else:
            final.append(m)

    return final, dropped, qa_log


def queue_for_judging(messages):
    """Smart mode: hand every unjudged user message that has a reply to the background worker."""
    if config.JANITOR_MODE != "smart":
        return
    for i, m in enumerate(messages):
        if m["role"] != "user" or len(m["content"]) > 600 or qa_filter.has_code_or_file(m["content"]):
            continue
        prev = messages[i - 1]["content"] if i > 0 and messages[i - 1]["role"] == "assistant" else ""
        nxt = messages[i + 1]["content"] if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant" else ""
        smart_judge.submit(prev, m["content"], nxt)   # skipped inside if there is no reply yet


async def trim(original):
    """Looks up existing verdicts, trims, and queues new messages for background judging."""
    start = time.time()
    chars_before = sum(len(m["content"]) for m in original)
    try:
        final, dropped, qa_log = await run_in_threadpool(clean, original)
    except Exception as e:   # fail-safe: never block the chat because the janitor broke
        print(f"  janitor failed, sending original messages: {e}")
        final, dropped, qa_log = original, [], []
    try:
        queue_for_judging(original)
    except Exception as e:
        print(f"  could not queue messages for judging: {e!r}")
    save_dropped(dropped)
    if any(reason == "standalone Q&A" for _, _, reason in dropped):
        final = [NOTE] + final
    cleaning_ms = int((time.time() - start) * 1000)

    chars_after = sum(len(m["content"]) for m in final)
    pct = 100 - int(100 * chars_after / max(chars_before, 1))
    print(f"\nmessages: {len(original)} -> {len(final)} | chars: {chars_before} -> "
          f"{chars_after} (-{pct}%) | cleaning {cleaning_ms} ms")
    for role, content, reason in dropped:
        print(f"  dropped [{reason}] {role}: {content[:60]}")
    for line in qa_log:
        print("  ", line)
    return final


# ---------- helpers ----------

def check_key(request):
    if config.API_KEY:
        sent = request.headers.get("authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {config.API_KEY}".encode()):
            raise HTTPException(status_code=401, detail="unauthorized")


def valid_messages(msgs):
    return (isinstance(msgs, list) and len(msgs) > 0 and
            all(isinstance(m, dict) and m.get("role") in ROLES and
                isinstance(m.get("content"), str) for m in msgs))


async def read_body(request):
    check_key(request)
    try:
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            raise HTTPException(status_code=413, detail="request too large")
    except ValueError:
        raise HTTPException(status_code=400, detail="bad content-length")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid JSON")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    if config.MAIN_MODEL:
        body.setdefault("model", config.MAIN_MODEL)
    if not body.get("model"):
        raise HTTPException(status_code=400, detail="no model given")
    return body


def apply_options(options):
    options.setdefault("num_ctx", config.NUM_CTX)
    if config.NUM_GPU is not None:
        options.setdefault("num_gpu", config.NUM_GPU)


def as_json(r):
    try:
        return r.json()
    except Exception:
        return {"error": r.text[:300]}


async def backend_call(method, path, **kw):
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            return await client.request(method, config.BACKEND + path, **kw)
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="backend unreachable")


async def open_stream(path, body):
    client = httpx.AsyncClient(timeout=TIMEOUT)
    try:
        r = await client.send(
            client.build_request("POST", config.BACKEND + path, json=body), stream=True)
    except httpx.HTTPError:
        await client.aclose()
        raise HTTPException(status_code=502, detail="backend unreachable")
    return client, r


async def close_stream(client, r):
    await r.aclose()
    await client.aclose()


async def backend_error(client, r):
    raw = await r.aread()
    await close_stream(client, r)
    try:
        content = json.loads(raw)
    except Exception:
        content = {"error": raw.decode(errors="replace")[:300]}
    return JSONResponse(content=content, status_code=r.status_code)


async def forward_raw(path, body):
    """Sends the request to Ollama untouched (used for tools and images)."""
    if body.get("stream"):
        client, r = await open_stream(path, body)
        if r.status_code != 200:
            return await backend_error(client, r)

        async def gen():
            try:
                async for chunk in r.aiter_raw():
                    yield chunk
            except httpx.HTTPError as e:
                print(f"   stream broke: {e!r}")
            finally:
                await close_stream(client, r)
        return StreamingResponse(gen(), media_type="text/event-stream")
    r = await backend_call("POST", path, json=body)
    return JSONResponse(content=as_json(r), status_code=r.status_code)


@app.exception_handler(Exception)
async def crash(request, exc):
    print(f"  unexpected error: {exc!r}")
    return JSONResponse({"error": "internal error, see the proxy log"}, status_code=500)


init_db()


# ---------- Ollama-style endpoints ----------

@app.get("/api/tags")
async def tags(request: Request):
    check_key(request)
    r = await backend_call("GET", "/api/tags")
    return JSONResponse(content=as_json(r), status_code=r.status_code)


@app.get("/api/version")
async def version(request: Request):
    check_key(request)
    r = await backend_call("GET", "/api/version")
    return JSONResponse(content=as_json(r), status_code=r.status_code)


@app.post("/api/chat")
async def chat(request: Request):
    body = await read_body(request)
    if not valid_messages(body.get("messages")):
        raise HTTPException(status_code=400, detail="invalid messages")

    token = smart_judge.begin()      # the background judge waits while this request runs
    handoff = False
    try:
        body["messages"] = await trim(body["messages"])
        if not isinstance(body.get("options"), dict):
            body["options"] = {}
        apply_options(body["options"])
        want_stream = body.get("stream", True) is not False   # Ollama streams by default
        body["stream"] = want_stream

        t = time.time()
        if not want_stream:
            r = await backend_call("POST", "/api/chat", json=body)
            print(f"   backend took {int((time.time() - t) * 1000)} ms")
            return JSONResponse(content=as_json(r), status_code=r.status_code)

        client, r = await open_stream("/api/chat", body)
        if r.status_code != 200:
            return await backend_error(client, r)
        print(f"   backend started replying after {int((time.time() - t) * 1000)} ms")

        async def gen():
            try:
                async for line in r.aiter_lines():
                    if line:
                        yield line + "\n"
            except httpx.HTTPError as e:
                print(f"   stream broke: {e!r}")
            finally:
                await close_stream(client, r)
                smart_judge.end(token)

        handoff = True
        return StreamingResponse(gen(), media_type="application/x-ndjson")
    finally:
        if not handoff:
            smart_judge.end(token)


# ---------- OpenAI-style endpoints ----------

def openai_options(body):
    o = {}
    for key in ("temperature", "top_p", "seed", "frequency_penalty", "presence_penalty"):
        if body.get(key) is not None:
            o[key] = body[key]
    limit = body.get("max_tokens") or body.get("max_completion_tokens")
    if limit:
        o["num_predict"] = limit
    stop = body.get("stop")
    if stop:
        o["stop"] = [stop] if isinstance(stop, str) else stop
    return o


def finish_reason(j):
    return "length" if j.get("done_reason") == "length" else "stop"


def usage_of(j):
    p, c = j.get("prompt_eval_count", 0), j.get("eval_count", 0)
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


@app.get("/v1/models")
async def v1_models(request: Request):
    check_key(request)
    r = await backend_call("GET", "/api/tags")
    models = as_json(r).get("models", []) if r.status_code == 200 else []
    return {"object": "list",
            "data": [{"id": m["name"], "object": "model", "created": 0, "owned_by": "ollama"}
                     for m in models]}


@app.post("/v1/chat/completions")
async def openai_chat(request: Request):
    body = await read_body(request)
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise HTTPException(status_code=400, detail="invalid messages")
    if not all(isinstance(m, dict) and m.get("role") in ROLES for m in msgs):
        raise HTTPException(status_code=400, detail="invalid message role")

    simple = all(isinstance(m.get("content"), str) for m in msgs)
    if body.get("tools") or body.get("functions") or not simple:
        print("\n(tools or non-text content: forwarding to Ollama untrimmed)")
        return await forward_raw("/v1/chat/completions", body)

    token = smart_judge.begin()
    handoff = False
    try:
        final = await trim([{"role": m["role"], "content": m["content"]} for m in msgs])
        want_stream = bool(body.get("stream"))
        options = openai_options(body)
        apply_options(options)
        ollama_body = {"model": body["model"], "messages": final,
                       "stream": want_stream, "options": options}
        cid, created, model = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time()), body["model"]

        t = time.time()
        if not want_stream:
            r = await backend_call("POST", "/api/chat", json=ollama_body)
            print(f"   backend took {int((time.time() - t) * 1000)} ms")
            j = as_json(r)
            if r.status_code != 200:
                return JSONResponse(content=j, status_code=r.status_code)
            return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant",
                                             "content": j.get("message", {}).get("content", "")},
                                 "finish_reason": finish_reason(j)}],
                    "usage": usage_of(j)}

        client, r = await open_stream("/api/chat", ollama_body)
        if r.status_code != 200:
            return await backend_error(client, r)
        print(f"   backend started replying after {int((time.time() - t) * 1000)} ms")

        def chunk(delta, finish=None, usage=None):
            c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                c["usage"] = usage
            return f"data: {json.dumps(c)}\n\n"

        async def gen():
            first = True
            try:
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    if "error" in j:
                        yield f"data: {json.dumps({'error': {'message': str(j['error'])}})}\n\n"
                        break
                    text = j.get("message", {}).get("content", "")
                    delta = {}
                    if first:
                        delta["role"] = "assistant"
                        first = False
                    if text:
                        delta["content"] = text
                    if j.get("done"):
                        yield chunk(delta, finish_reason(j), usage_of(j))
                    elif delta:
                        yield chunk(delta)
            except httpx.HTTPError as e:
                print(f"   stream broke: {e!r}")
            finally:
                await close_stream(client, r)
                smart_judge.end(token)
            yield "data: [DONE]\n\n"

        handoff = True
        return StreamingResponse(gen(), media_type="text/event-stream")
    finally:
        if not handoff:
            smart_judge.end(token)