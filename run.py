import importlib
import secrets
import socket
import subprocess
import sys
import time

import httpx
import uvicorn

import config


def ollama_models():
    try:
        r = httpx.get(config.BACKEND + "/api/tags", timeout=3).json()
        return [m["name"] for m in r.get("models", [])]
    except Exception:
        return None


def ensure_ollama():
    if ollama_models() is not None:
        return
    print("Ollama isn't running. Trying to start it...")
    try:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        sys.exit("Ollama is not installed. Get it from https://ollama.com and try again.")
    for _ in range(20):
        time.sleep(0.5)
        if ollama_models() is not None:
            return
    sys.exit("Couldn't start Ollama. Open the Ollama app and run this again.")


def ask(prompt, default):
    text = input(f"{prompt} [{default}]: ").strip()
    return text or str(default)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "your-computer-ip"


def wizard():
    cur = config.load()
    print("\n=== First-time setup (re-run any time with: python run.py --setup) ===\n")

    models = ollama_models() or []
    if models:
        print("Models installed in Ollama:", ", ".join(models))
    cur["janitor_model"] = ask(
        "Small model that judges messages (runs on CPU; bigger = smarter but slower)",
        cur["janitor_model"])

    print("\nJanitor mode: 'rules' = for tiny models (0.5B-1.5B), uses keyword rules for safety")
    print("              'smart' = for 3B+ models, the model judges with context")
    mode = ask("Janitor mode (rules/smart)", cur.get("janitor_mode", "rules")).lower()
    cur["janitor_mode"] = mode if mode in ("rules", "smart") else "rules"

    if cur["janitor_mode"] == "smart":
        print("\nPrompt preset: strict (about 1.5B-3B) | balanced (3B-7B) | autonomous (7B+)")
        p = ask("Prompt preset", cur.get("janitor_prompt", "balanced")).lower()
        cur["janitor_prompt"] = p if p in ("strict", "balanced", "autonomous") else "balanced"

        print("\nEXPERIMENTAL: remember the janitor's judgments between sessions?")
        print("  Upside:   after a restart, old messages are already judged, so trimming")
        print("            starts one turn sooner(faster).")
        print("  Downsides: - judgments are stored in proxy.db as hashes. Short messages")
        print("               can be recovered by guessing, so it is not truly anonymous.")
        print("             - a wrong judgment keeps applying for up to 7 days.")
        print("             - results depend on your chat history, so runs are harder to")
        print("               reproduce.")
        print("             - the file grows over time (entries expire after 7 days).")
        print("  Default is no: judgments live in memory only and vanish when you stop.")
        persist = ask("Remember judgments between sessions? (y/n)",
                      "y" if cur.get("persist_verdicts") else "n").lower()
        cur["persist_verdicts"] = persist.startswith("y")

    cur["vram_gb"] = float(ask("\nHow much VRAM does your graphics card have, in GB (0 if none)",
                               cur["vram_gb"]))
    print(f"  -> context window will be {config.window_for_vram(cur['vram_gb'])} tokens")

    print("\nAggressiveness: 1 = trims only when the chat is nearly full, keeps almost everything")
    print("                10 = trims early and hard, smallest prompts, may forget more")
    cur["aggressiveness"] = int(ask("Aggressiveness (1-10)", cur["aggressiveness"]))

    gpu = ask("GPU layers for your main model (advanced; press Enter for automatic)", "auto")
    cur["num_gpu"] = None if gpu.lower() == "auto" else int(gpu)

    main = ask("Force one main model for every request? (press Enter to let your app choose)",
               "app chooses")
    cur["main_model"] = None if main == "app chooses" else main

    share = ask("Let other devices on your network use this? (y/n)", "n").lower()
    if share.startswith("y"):
        cur["host"] = "0.0.0.0"
        cur["api_key"] = cur["api_key"] or secrets.token_urlsafe(24)
        print("\n  Sharing is ON. Your clients must send this header with every request:")
        print(f"    Authorization: Bearer {cur['api_key']}")
        print(f"  Address for other devices: http://{lan_ip()}:{cur['port']}")
        print("  When Windows asks about the firewall, allow PRIVATE networks only.\n")
    else:
        cur["host"] = "127.0.0.1"
        cur["api_key"] = None

    config.save(cur)
    print("Saved to settings.json\n")


def main():
    ensure_ollama()
    if "--setup" in sys.argv or not config.SETTINGS_FILE.exists():
        wizard()
        importlib.reload(config)

    if config.HOST not in ("127.0.0.1", "localhost") and not config.API_KEY:
        sys.exit("Sharing is on but there is no api_key in settings.json. "
                 "Run: python run.py --setup")

    if not any(n.split(":")[0] == config.JANITOR_MODEL.split(":")[0] and
               (":" not in config.JANITOR_MODEL or n == config.JANITOR_MODEL)
               for n in (ollama_models() or [])):
        print(f"Downloading {config.JANITOR_MODEL} (one time)...")
        subprocess.run(["ollama", "pull", config.JANITOR_MODEL], check=True)

    from proxy import app   # imported here so it sees the final settings

    print(f"\nLLM Janitor running on http://{config.HOST}:{config.PORT}  ->  {config.BACKEND}")
    print(f"  window {config.NUM_CTX} tokens | aggressiveness {config.AGGRESSIVENESS} | "
          f"GPU layers {config.NUM_GPU or 'auto'}")
    print(f"  janitor {config.JANITOR_MODEL} | mode {config.JANITOR_MODE}"
          + (f" | preset {config.JANITOR_PROMPT}" if config.JANITOR_MODE == "smart" else "")
          + (" | EXPERIMENTAL: saving judgments" if config.PERSIST_VERDICTS
             and config.JANITOR_MODE == "smart" else ""))
    print(f"  access: {'password required' if config.API_KEY else 'this computer only'}")
    print("  Point your chat app at this address instead of Ollama's. Ctrl+C to stop.\n")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()