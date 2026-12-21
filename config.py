import json
from pathlib import Path

SETTINGS_FILE = Path(__file__).parent / "settings.json"

DEFAULTS = {
    "backend": "http://localhost:11434",
    "host": "127.0.0.1",
    "port": 11435,
    "api_key": None,
    "janitor_model": "qwen2.5:0.5b",
    "janitor_mode": "rules",       # "rules" for tiny models, "smart" for 3B and bigger
    "janitor_prompt": "balanced",  # strict / balanced / autonomous (smart mode only)
    "persist_verdicts": False,     # EXPERIMENTAL: save judgments to disk between sessions
    "main_model": None,            # None = the client chooses the model
    "vram_gb": 4,
    "num_gpu": None,               # None = let Ollama decide
    "aggressiveness": 5,           # 1 = cautious, 10 = aggressive
    "db_file": "proxy.db",
}


def load():
    s = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            print("settings.json is broken. Using defaults. Run: python run.py --setup")
    return s


def save(s):
    SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def window_for_vram(gb):
    for limit, ctx in ((2, 2048), (4, 4096), (6, 6144), (8, 8192), (12, 12288)):
        if gb <= limit:
            return ctx
    return 16384


_s = load()
BACKEND = _s["backend"].rstrip("/")
HOST = _s["host"]
PORT = int(_s["port"])
API_KEY = _s["api_key"] or None
JANITOR_MODEL = _s["janitor_model"]
JANITOR_MODE = _s["janitor_mode"]
JANITOR_PROMPT = _s["janitor_prompt"]
PERSIST_VERDICTS = bool(_s["persist_verdicts"])
MAIN_MODEL = _s["main_model"]
VRAM_GB = _s["vram_gb"]
NUM_GPU = _s["num_gpu"]
AGGRESSIVENESS = max(1, min(10, int(_s["aggressiveness"])))
DB_FILE = str(Path(__file__).parent / _s["db_file"])
NUM_CTX = int(_s.get("num_ctx") or window_for_vram(VRAM_GB))