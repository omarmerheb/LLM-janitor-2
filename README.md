# LLM Janitor

A local proxy between your chat app and Ollama. It trims filler ("ok thanks", "hi")
and, optionally, old standalone questions from the history before your main model sees it.
A small model on the CPU helps decide what counts as filler. Dropped messages are
saved locally, not deleted from existence.

**Status: experimental, hobby project, one developer, tested on one laptop.**
Read "What to expect" before using it.

## Quick start

    pip install -r requirements.txt
    python run.py

First run asks a few questions and saves them to `settings.json`
(re-run with `python run.py --setup`). Then point your chat app at
`http://127.0.0.1:11435` (Ollama style) or `http://127.0.0.1:11435/v1` (OpenAI style)
instead of Ollama's own port. Tested with Chatbox. Streaming is supported.

## What to expect (honest numbers)

- On a **synthetic** chat of 24 near-identical questions, it cut the prompt by 59% and
  roughly halved request time on a 4 GB GTX 1050 Ti with an 8B model.
- On **"realistic"** chats (connected topics, long assistant replies) the safe settings
  saved about **1%** of tokens. (my personal conversation style contains almost no filler), and most of the
  tokens are in the assistant's replies, which this tool does not shrink.
- Aggressiveness 10 in rules mode saved about 16% on the same chats but **dropped
  important messages** (answers to questions the assistant asked mid-reply, messages
  referring back with "its", messages with typos). Do not use high aggressiveness if you
  need the model to remember everything.
- Trimming alone does not reduce VRAM. It only lets you safely run a smaller context window.
- Smart mode (3B+ judge) is safe in tests but almost never drops old questions, because
  the judge rarely labels questions as standalone. It also adds CPU load.

**It helps most when** your model partly runs on the CPU, your chats are long and full
of small talk or one-off questions, and your GPU is small.
**It helps little or can hurt when** your whole model fits on the GPU, chats are short,
your CPU is weak, or you need perfect recall.

## Settings

| Setting | Meaning |
|---|---|
| Janitor model | Small model that judges messages. Runs on the CPU. Default `qwen2.5:0.5b`. |
| Janitor mode | `rules` (default, for tiny models) or `smart` (experimental, 3B+). |
| Prompt preset | Smart mode only: `strict`, `balanced`, `autonomous`. |
| VRAM | Picks the context window (4 GB gives 4096 tokens). |
| Aggressiveness 1-10 | How full the window may get before trimming, and how readily old turns go. Default 5. |
| GPU layers | Advanced. Layers of your main model on the GPU. Auto by default. |
| Remember judgments | Experimental, off by default. See below. |

## Safety rules that always apply

The newest message is never dropped. Replies to a question the assistant just asked,
messages containing code or file names, and instruction-like messages are kept.
If the janitor fails, your original chat is forwarded untouched. If something was removed,
the model is told some earlier messages are missing so it doesn't invent them.

## Privacy and security

- By default the proxy listens on this computer only. If you enable sharing, a random
  API key is generated and required. The key travels unencrypted, so use only on a
  network you trust, and allow private networks only in the Windows firewall prompt.
- **Dropped messages are stored as plain text in `proxy.db`.** Delete the file or run
  `python prune_db.py 0` to clear it.
- Experimental persistence stores judgments as hashes. Short messages can be recovered
  by guessing, so it is not anonymous. Off by default.
- Smart mode puts your messages inside the judge's prompt, so a crafted message could
  try to influence its own label. The worst case is the sender's own messages being kept
  or dropped; code-level rules still protect the newest message.

## Known limitations

- A question asked in the middle of a long reply is not recognised, so a short answer
  to it can be treated as filler at high aggressiveness.
- Reference words like "its" and typo-heavy messages can slip past the keyword rules.
- Cleaning in rules mode runs before the reply starts. Smart mode judges in the
  background, so trimming lags by about one turn.
- Quality was tested on about 10 scripted cases and a few real chats. No claim of
  "no quality loss" is made.
- Tools and image requests are forwarded untrimmed.
- The janitor model stays in RAM for 30 minutes after your last message.
- Only tested on Windows with Ollama.

## Roadmap (ideas for anyone who wants to fork)

- Shorten old assistant replies instead of deleting whole pairs (most tokens live there)
- Restore dropped messages when the topic returns
- Dry-run mode ("what would you have dropped?")
- Mid-reply question detection, reference-word detection
- Better judge prompts, measured with `tools/sweep.py`
- Configurable keep-alive and automatic pruning of `proxy.db`

## Tools

Scripts in `tools/` import the main files. Copy one into the main folder to run it.
`sweep.py` compares settings and judge models offline, `realchat.py` replays one scripted
chat under different settings, `quality_test.py` checks recall, `test_errors.py` and
`test_stream.py` check the proxy. Some use the model name `dolphin3`; edit it to yours.

## License

MIT
