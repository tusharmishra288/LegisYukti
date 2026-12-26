"""
In-process caches for the request path (README › Evaluation). Exact-match only: a cached
value is reused only for byte-identical input, so a hit returns what the call would have
returned anyway (temperature 0), just without the API call, Qdrant search or rerank.

What is cached
- Small-model replies (router intent, follow-up check, multi-query rewrites, HyDE passage,
  chat persona): `SmallModelCache`, attached to the small model only.
- Retrieval results per (search text, Act filter): `retrieval_cache`. The index only changes
  with a re-index, and a re-index ships a new collection name, so the key includes it.

What is NOT cached, on purpose
- The big model (tool dispatch and the legal answer): the answer is what users judge and
  regenerate, and it costs the most to get wrong.
- Anything by similarity ("semantic cache"): two similar questions can need different law.

Safety valves
- Memory only, per process: a redeploy or a Space-variable change restarts the process and
  empties every cache, so a prompt / model / config change can never serve a stale entry.
- Entries expire after CACHE_TTL_S (default 1 hour) and the oldest go first past the size cap.
- `bypass()`: a Regenerate click skips the caches (it still refreshes them).
- APP_CACHE=off disables everything. The eval sets it, so latency, LLM-call and concurrency
  numbers measure the uncached path (eval/__init__.py).

Eval only: EVAL_SMALL_CACHE=<file> keeps the small model's replies on disk across runs
(`DiskLLMCache`). gemma's HyDE passage repeats itself only ~1 time in 4 at temperature 0, on
any host and with a fixed seed (README › Evaluation), so without this every run retrieves
different references and an e2e comparison mixes the change being tested with retrieval
noise. With it, two runs share the same passages and rewrites unless their prompts change
(the key is the exact prompt, so an edited HyDE / rewrite prompt gets fresh texts).
"""
from __future__ import annotations

import contextvars
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Optional, Sequence

from langchain_core.caches import BaseCache
from langchain_core.outputs import Generation

ENABLED = os.getenv("APP_CACHE", "on").strip().lower() not in ("off", "0", "false", "no")
TTL_S = float(os.getenv("CACHE_TTL_S", "3600"))
_BYPASS = contextvars.ContextVar("cache_bypass", default=False)
STATS = {"small_hits": 0, "small_misses": 0, "retrieval_hits": 0, "retrieval_misses": 0}


@contextmanager
def bypass():
    """Within this block (and threads started with its context) caches are read-skipped."""
    token = _BYPASS.set(True)
    try:
        yield
    finally:
        _BYPASS.reset(token)


def active() -> bool:
    return ENABLED and not _BYPASS.get()


class TTLCache:
    """Thread-safe LRU with a time-to-live. Streamlit serves sessions on threads."""

    def __init__(self, maxsize: int, ttl_s: float = TTL_S):
        self.maxsize, self.ttl_s = maxsize, ttl_s
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stamp, value = item
            if time.monotonic() - stamp > self.ttl_s:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key, value) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class SmallModelCache(BaseCache):
    """LangChain cache for the small model: key = exact prompt + model settings."""

    def __init__(self, maxsize: int = 2048):
        self._store = TTLCache(maxsize)

    def lookup(self, prompt: str, llm_string: str) -> Optional[Sequence[Generation]]:
        if not active():
            return None
        hit = self._store.get((prompt, llm_string))
        STATS["small_hits" if hit is not None else "small_misses"] += 1
        return hit

    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        # Never keep an empty or cut-off reply: the next call should get a fresh chance.
        if not ENABLED or not return_val:
            return
        text = getattr(return_val[0], "text", "") or ""
        info = getattr(return_val[0], "generation_info", None) or {}
        if not text.strip() or info.get("finish_reason") == "length":
            return
        self._store.set((prompt, llm_string), return_val)

    def clear(self, **kwargs: Any) -> None:
        self._store.clear()


class RetrievalCache:
    """Formatted references per (collection, search text, Act filter, retrieval settings)."""

    def __init__(self, maxsize: int = 512):
        self._store = TTLCache(maxsize)

    @staticmethod
    def key(query: str, law_filter, settings: tuple) -> tuple:
        flt = tuple(sorted(law_filter)) if isinstance(law_filter, (list, tuple)) else law_filter
        return (os.getenv("QDRANT_COLLECTION", ""), query.strip(), flt, settings)

    def get(self, key):
        if not active():
            return None
        hit = self._store.get(key)
        STATS["retrieval_hits" if hit is not None else "retrieval_misses"] += 1
        return hit

    def set(self, key, value: str) -> None:
        if ENABLED and value and value.strip():     # never cache an empty result
            self._store.set(key, value)


class DiskLLMCache(BaseCache):
    """Eval only: the small model's replies in SQLite, kept across runs (see module docstring)."""

    def __init__(self, path: str):
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (prompt TEXT, llm TEXT, val TEXT, "
                        "at TEXT, PRIMARY KEY (prompt, llm))")
        self.lock = threading.Lock()

    def lookup(self, prompt: str, llm_string: str) -> Optional[Sequence[Generation]]:
        if _BYPASS.get():
            return None
        with self.lock:
            row = self.db.execute("SELECT val FROM replies WHERE prompt = ? AND llm = ?",
                                  (prompt, llm_string)).fetchone()
        STATS["small_hits" if row else "small_misses"] += 1
        if not row:
            return None
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration
        return [ChatGeneration(message=AIMessage(content=row[0]))]     # the reply text is all callers use

    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        if not return_val:
            return
        text = getattr(return_val[0], "text", "") or ""
        info = getattr(return_val[0], "generation_info", None) or {}
        if not text.strip() or info.get("finish_reason") == "length":
            return
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?, datetime('now'))",
                            (prompt, llm_string, text))
            self.db.commit()

    def clear(self, **kwargs: Any) -> None:
        with self.lock:
            self.db.execute("DELETE FROM replies")
            self.db.commit()


_EVAL_SMALL = (os.getenv("EVAL_SMALL_CACHE") or "").strip()
small_model_cache = (SmallModelCache() if ENABLED
                     else DiskLLMCache(_EVAL_SMALL) if _EVAL_SMALL and _EVAL_SMALL.lower() != "off" else None)
retrieval_cache = RetrievalCache()
