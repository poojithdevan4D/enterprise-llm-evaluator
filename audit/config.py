"""
Central configuration.

The API key is read from the OPENROUTER_API_KEY environment variable.
It is NOT stored in source, so the repository can be shared safely.
"""
import os
import re

import openai
import requests

BASE_URL = "https://openrouter.ai/api/v1"

# The model used to *generate* the test set (a larger, more capable model).
META_LLM = "qwen/qwen-2.5-72b-instruct"

# Curated catalog of open-weight candidate models, evaluated via OpenRouter.
#   key      : short handle for selecting on the command line (--models qwen7,llama70)
#   id       : the OpenRouter model id
#   params_b : parameter count in billions; tco.py uses it to size local hardware
# Names are honest: these are full-precision cloud evaluations of open-weight models,
# used as a stand-in for the same weights you would self-host locally.
# You are not limited to this list - pass any OpenRouter id via --models (CLI) or the
# "custom model ids" box (web UI). Use `python -m audit.run --list-models` to discover ids.
CANDIDATE_MODELS = [
    {"key": "qwen7",   "id": "qwen/qwen-2.5-7b-instruct",         "name": "Qwen 2.5 7B",     "params_b": 7},
    {"key": "qwen72",  "id": "qwen/qwen-2.5-72b-instruct",        "name": "Qwen 2.5 72B",    "params_b": 72},
    {"key": "llama8",  "id": "meta-llama/llama-3.1-8b-instruct",  "name": "Llama 3.1 8B",    "params_b": 8},
    {"key": "llama70", "id": "meta-llama/llama-3.1-70b-instruct", "name": "Llama 3.1 70B",   "params_b": 70},
    {"key": "llama33", "id": "meta-llama/llama-3.3-70b-instruct", "name": "Llama 3.3 70B",   "params_b": 70},
    {"key": "nemo",    "id": "mistralai/mistral-nemo",            "name": "Mistral Nemo 12B", "params_b": 12},
    {"key": "gemma12", "id": "google/gemma-3-12b-it",             "name": "Gemma 3 12B",     "params_b": 12},
    {"key": "gemma27", "id": "google/gemma-3-27b-it",             "name": "Gemma 3 27B",     "params_b": 27},
]

_CATALOG_BY_KEY = {m["key"]: m for m in CANDIDATE_MODELS}
_CATALOG_BY_ID = {m["id"]: m for m in CANDIDATE_MODELS}


def size_str(params_b):
    """Human-readable model size, e.g. 70 -> '70B'. None -> 'size n/a'."""
    return f"{params_b}B" if params_b else "size n/a"


def model_label(name, params_b):
    """A model reference that always shows name AND size, e.g. 'Llama 3.1 70B (70B)'."""
    return f"{name} ({size_str(params_b)})"


def params_from_id(model_id):
    """Best-effort guess of a model's size in billions from its id/name, e.g.
    'meta-llama/llama-3.3-70b-instruct' -> 70. Returns None if no size is found
    (tco.py then falls back to the smallest hardware tier)."""
    # Match a number immediately followed by 'b' (the size token), not version numbers.
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*b\b", model_id.lower())
    return int(round(float(matches[-1]))) if matches else None


def resolve_models(selection):
    """
    Turn a selection (list of strings) into a list of model dicts.
      - a catalog key  ('llama70')                 -> that catalog entry
      - a catalog id   ('qwen/qwen-2.5-7b-instruct') -> that catalog entry
      - any other OpenRouter id (contains '/')     -> custom entry, size inferred from the id
    Unknown tokens are skipped with a warning. An empty/None selection returns the
    full catalog (the "test everything" default).
    """
    if not selection:
        return list(CANDIDATE_MODELS)

    resolved = []
    seen_ids = set()
    for raw in selection:
        token = raw.strip()
        if not token:
            continue
        if token in _CATALOG_BY_KEY:
            model = _CATALOG_BY_KEY[token]
        elif token in _CATALOG_BY_ID:
            model = _CATALOG_BY_ID[token]
        elif "/" in token:  # looks like a raw OpenRouter id we don't have catalogued
            model = {"key": token, "id": token, "name": token,
                     "params_b": params_from_id(token)}
        else:
            print(f"  [warn] unknown model '{token}' - not a catalog key and not an id; skipping.")
            continue
        if model["id"] not in seen_ids:
            resolved.append(model)
            seen_ids.add(model["id"])
    return resolved or list(CANDIDATE_MODELS)


def list_available(limit=None):
    """Fetch open-weight instruct models from OpenRouter for discovery. Returns a list
    of {id, name} dicts. Used by `--list-models`."""
    resp = requests.get(
        f"{BASE_URL}/models",
        headers={"Authorization": f"Bearer {get_api_key()}"},
        timeout=15,
    )
    resp.raise_for_status()
    models = []
    for m in resp.json().get("data", []):
        mid = m.get("id", "")
        # Heuristic: open-weight instruct/chat models from the usual families.
        if any(mid.startswith(v) for v in (
            "meta-llama/", "qwen/", "mistralai/", "google/gemma",
            "microsoft/phi", "deepseek/", "nousresearch/", "cohere/",
        )) and ("instruct" in mid or "-it" in mid or "chat" in mid):
            models.append({"id": mid, "name": m.get("name", mid)})
    models.sort(key=lambda x: x["id"])
    return models[:limit] if limit else models


KEY_SOURCE = "unset"  # becomes "environment" or the .env path once a key is found
_PLACEHOLDERS = {"", "sk-or-...", "sk-or-your-key-here", "sk-or-your-key", "your-key-here", "replace_me"}


def _clean_value(v):
    """Trim whitespace and one layer of surrounding quotes from a .env value."""
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("\"", "'"):
        v = v[1:-1].strip()
    return v


def _load_dotenv():
    """Zero-dependency .env loader. If OPENROUTER_API_KEY is not already in the environment,
    read it from a .env (or .env.txt) file in the current folder or the project root - so the
    key can be set once in a file. Tolerant of a UTF-8 BOM, surrounding quotes, and a pasted
    'export '/'$env:' prefix. Only .env/.env.txt are read, never .env.example."""
    global KEY_SOURCE
    if os.environ.get("OPENROUTER_API_KEY"):
        KEY_SOURCE = "environment"
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checked = []
    for base in (os.getcwd(), root):
        for fname in (".env", ".env.txt"):  # .env.txt catches Windows' hidden-extension trap
            path = os.path.normpath(os.path.join(base, fname))
            if path in checked or not os.path.isfile(path):
                continue
            checked.append(path)
            try:
                with open(path, encoding="utf-8-sig") as f:  # utf-8-sig silently drops a BOM
                    for line in f:
                        s = line.strip()
                        if not s or s.startswith("#") or "=" not in s:
                            continue
                        lhs, value = s.split("=", 1)
                        if "OPENROUTER_API_KEY" not in lhs:  # tolerate export/$env: prefixes
                            continue
                        value = _clean_value(value)
                        if value and value.lower() not in _PLACEHOLDERS:
                            os.environ["OPENROUTER_API_KEY"] = value
                            KEY_SOURCE = path
                            print(f"[config] Loaded OPENROUTER_API_KEY from {path}")
                            return
            except OSError:
                pass


_load_dotenv()


def get_api_key():
    """Return the OpenRouter API key, or raise a clear, actionable error."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set.\n"
            "  Easiest: create a file named .env in the project folder with one line:\n"
            "           OPENROUTER_API_KEY=sk-or-...   (then restart)\n"
            "  Or set it in this terminal:  $env:OPENROUTER_API_KEY = 'sk-or-...'\n"
            "Get a key at https://openrouter.ai/keys"
        )
    return key


def get_client():
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    return openai.OpenAI(api_key=get_api_key(), base_url=BASE_URL)
