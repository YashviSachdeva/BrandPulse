"""Tiny JSON disk cache.

Why: scraping and LLM calls are slow and Groq's free tier has daily limits.
Caching means a re-run (or a live demo) loads instantly and costs zero API calls.
"""
import hashlib
import json
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


def _path(namespace: str, key: str) -> Path:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    return CACHE_DIR / namespace / f"{digest}.json"


def load(namespace: str, key: str):
    path = _path(namespace, key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save(namespace: str, key: str, data) -> None:
    path = _path(namespace, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=str, ensure_ascii=False), encoding="utf-8")
