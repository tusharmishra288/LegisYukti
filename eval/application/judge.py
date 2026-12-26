"""
The LLM judge for DeepEval metrics, built from MODEL_JUDGE ("provider:model").

Rules (Stage 2/3): a different model family from MODEL_BIG, and only trusted for
gating once calibrate_judge.py shows Cohen's kappa >= 0.6 against labels.yaml.
One judge for every metric (gpt-5.4, README › Evaluation): consistent scores, one model to
calibrate. A cheaper second judge was considered and dropped: gpt-5.4-mini was lenient
in calibration (passed 7 of 23 labelled failures).
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading

from deepeval.models import DeepEvalBaseLLM

from eval.common.llm import make_chat
from eval.common.paths import ROOT
from eval.common.pipeline import retry_transient

# Judge cache (README › Evaluation): a verdict is stored per exact (judge model, full prompt).
# The prompt holds the rubric, question, answer, expected output and statute text, so a hit only
# happens for a byte-identical case: an unchanged answer is not paid for (or re-rolled) twice.
# The generation section is deterministic, so a run that changes only retrieval or e2e skips
# about 190 of 435 judge calls. Set EVAL_JUDGE_CACHE=off for a noise run or a calibration that
# must re-ask the judge. Only clean replies are stored (JSON that fits the schema).
CACHE_ON = os.getenv("EVAL_JUDGE_CACHE", "on").strip().lower() not in ("off", "0", "false", "no")
CACHE_FILE = ROOT / "eval" / ".cache" / "judge.sqlite"
STATS = {"hits": 0, "misses": 0}


class _VerdictCache:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS verdicts (k TEXT PRIMARY KEY, text TEXT, at TEXT)")
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            row = self.db.execute("SELECT text FROM verdicts WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key, text):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO verdicts VALUES (?, ?, datetime('now'))", (key, text))
            self.db.commit()


class Judge(DeepEvalBaseLLM):
    def __init__(self, spec: str | None = None):
        self.spec = spec or os.getenv("MODEL_JUDGE")
        if not self.spec:
            raise SystemExit("Set MODEL_JUDGE, e.g. MODEL_JUDGE=openrouter:openai/gpt-5.4")
        self.chat = make_chat(self.spec, max_tokens=2048)
        self.cache = _VerdictCache(CACHE_FILE) if CACHE_ON else None
        super().__init__(model=self.spec)

    def load_model(self):
        return self.chat

    def generate(self, prompt: str, schema=None):
        """Plain completion; the JSON DeepEval asks for is taken from the text and checked
        against its schema (if it doesn't fit, the text is returned for DeepEval to parse).

        Not `with_structured_output`: with it, gpt-5.4 filled the form before reasoning, so
        the "reason" was a stub ("Need score JSON based on...") and the score swung between
        calls (1/10 then 9/10 on the same answer). Plain JSON gave the same score every time
        with a real reason (README › Evaluation)."""
        key = hashlib.sha256(f"{self.spec}\n{schema.__name__ if schema else ''}\n{prompt}".encode()).hexdigest()
        text = self.cache.get(key) if self.cache else None
        STATS["hits" if text is not None else "misses"] += 1
        hit = text is not None
        if not hit:
            text = retry_transient(self.chat.invoke, prompt).content   # 429s / blips: wait, don't lose the score
        if schema is None:
            if not hit and self.cache and text and text.strip():
                self.cache.put(key, text)
            return text
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return text
        try:
            parsed = schema.model_validate_json(m.group(0))
        except Exception:
            return m.group(0)
        if not hit and self.cache:
            self.cache.put(key, text)
        return parsed

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return self.spec


_judge = None


def judge() -> Judge:
    global _judge
    _judge = _judge or Judge()
    return _judge
