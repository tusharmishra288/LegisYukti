"""
Stage 2 tasks. Each runs ONE real app node (or the app's retriever) with a candidate
model swapped in, on identical inputs, so only the model varies.

The app's nodes read module-level `llm` (answers), `dispatch_llm` (tool call) and
`fast_llm` (small tasks) from src.agent; main.py sets them once per candidate with
use_models() and runs the cases (in threads where safe). Every task returns latency and
token usage, and cost() prices the tokens at the candidate's OpenRouter list price.

BIG  : answer     generate_response_node on the frozen retrieved context (core_gpt-oss.json)
       tool_call  chat_node dispatcher -> exactly one valid retrieve_legal_context call
SMALL: intent     router_node LEGAL/CHAT          (gold: category)
       followup   router_node follow-up detection (gold: depends_on + new-topic negatives)
       rewrite    the app's retriever WITH the candidate's query rewriting; hit = an
                  expected section reaches the answer prompt (vs. the question alone)
       score      evaluate_response_node: must rate a clean answer above the same answer
                  with one section number replaced by a non-existent one (pairwise)
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from contextlib import contextmanager
from functools import lru_cache

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage

import src.agent as agent
from eval.common import legal as L
from eval.common.llm import make_chat
from eval.common.pipeline import is_transient
from src.config import BIG_MAX_TOKENS, SMALL_MAX_TOKENS

_CACHE: dict = {}


def model(spec: str, max_tokens=800, default_effort=None):
    key = (spec, max_tokens, default_effort)
    if key not in _CACHE:
        _CACHE[key] = make_chat(spec, max_tokens=max_tokens, default_effort=default_effort)
    return _CACHE[key]


@contextmanager
def use_models(big: str | None = None, small: str | None = None):
    """Swap the app's models (same budgets/effort defaults as src/config.py)."""
    old = agent.llm, agent.fast_llm, agent.dispatch_llm
    if big:
        agent.llm = model(big, BIG_MAX_TOKENS)
        agent.dispatch_llm = model(big, 1024, default_effort="low")
    if small:
        agent.fast_llm = model(small, SMALL_MAX_TOKENS, default_effort="low")
    try:
        yield
    finally:
        agent.llm, agent.fast_llm, agent.dispatch_llm = old


@lru_cache(maxsize=1)
def _prices() -> dict[str, tuple[float, float]]:
    req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": "legisyukti-eval"})
    data = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return {m["id"]: (float(m["pricing"].get("prompt") or 0), float(m["pricing"].get("completion") or 0)) for m in data}


def cost(spec: str, tokens_in: int, tokens_out: int) -> float | None:
    """USD at OpenRouter's list price for the spec's model (None if unknown)."""
    slug = spec.partition(":")[2].partition("@")[0]
    try:
        p_in, p_out = _prices()[slug]
    except Exception:
        return None
    return tokens_in * p_in + tokens_out * p_out


def _retryable(err: str | None) -> bool:
    return bool(err) and (is_transient(err) or bool(re.search(r"\b429\b|rate.?limit", err, re.I)))


def timed(spec, fn, *a, attempts: int = 4, **k):
    """Run fn; return (result, error, seconds, tokens_in, tokens_out, cost_usd).
    Network blips / 429s are retried (latency = the successful attempt)."""
    for i in range(attempts):
        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            try:
                out, err = fn(*a, **k), None
            except Exception as e:
                out, err = None, f"{type(e).__name__}: {str(e)[:200]}"
        dt = time.perf_counter() - t0
        if not _retryable(err) or i == attempts - 1:
            break
        time.sleep(5 * (i + 1))
    t_in = sum(u.get("input_tokens", 0) for u in cb.usage_metadata.values())
    t_out = sum(u.get("output_tokens", 0) for u in cb.usage_metadata.values())
    return out, err, dt, t_in, t_out, cost(spec, t_in, t_out)


def _meta(spec, err, dt, t_in, t_out, usd):
    return {"error": err, "latency_s": round(dt, 2), "tokens_in": t_in, "tokens_out": t_out, "cost_usd": usd}


def _messages(case, frozen, by_id):
    msgs = [HumanMessage(content=case["question"])]
    if case.get("depends_on") and case["depends_on"] in frozen:
        parent = by_id[case["depends_on"]]
        msgs = [HumanMessage(content=parent["question"]),
                AIMessage(content=frozen[case["depends_on"]]["answer"]), *msgs]
    return msgs


# ------------------------------------------------------------------ BIG ---
def big_answer(spec, case, frozen, by_id):
    ctx = frozen[case["id"]]["context"]
    state = {"messages": _messages(case, frozen, by_id), "context": [ctx],
             "intent": "LEGAL", "is_followup": bool(case.get("depends_on"))}
    out, *m = timed(spec, agent.generate_response_node, state)
    return {"answer": out["messages"][-1].content if out else "", "context": ctx, **_meta(spec, *m)}


def big_tool_call(spec, case):
    out, *m = timed(spec, agent.chat_node, {"messages": [HumanMessage(content=case["question"])]})
    calls = getattr(out["messages"][0], "tool_calls", []) if out else []
    valid = (len(calls) == 1 and calls[0]["name"] == "retrieve_legal_context"
             and isinstance(calls[0]["args"].get("query"), str) and len(calls[0]["args"]["query"]) > 3)
    return {"valid": valid, "n_calls": len(calls), **_meta(spec, *m)}


# ---------------------------------------------------------------- SMALL ---
def small_intent(spec, case, frozen, by_id):
    out, *m = timed(spec, agent.router_node, {"messages": _messages(case, frozen, by_id)})
    return {"intent": out and out["intent"], "is_followup": out and out["is_followup"], **_meta(spec, *m)}


def small_followup_negative(spec, case, prev_case, frozen):
    """A NEW question after an unrelated answer must not be called a follow-up."""
    msgs = [HumanMessage(content=prev_case["question"]),
            AIMessage(content=frozen[prev_case["id"]]["answer"]), HumanMessage(content=case["question"])]
    out, *m = timed(spec, agent.router_node, {"messages": msgs})
    return {"is_followup": out and out["is_followup"], **_meta(spec, *m)}


def _filter(law_filter):
    f = law_filter if isinstance(law_filter, list) else ([law_filter] if law_filter else [])
    return None if not f or len(f) > 2 else (f if len(f) > 1 else f[0])


def _retrieve(case, law_filter, rewrite_llm=None):
    """A callable running the app's retrieval + reference selection, with (rewrite_llm)
    or without query rewriting, under the filter the app chose in the gpt-oss core run."""
    from src.engine import get_retriever

    def run():
        docs = get_retriever(rewrite_llm, law_name_filter=_filter(law_filter),
                             multi_query=rewrite_llm is not None).invoke(case["question"])
        return "\n\n".join(agent.select_references(docs))
    return run


def small_rewrite(spec, case, law_filter):
    m_llm = model(spec, SMALL_MAX_TOKENS, default_effort="low")
    ctx, *m = timed(spec, _retrieve(case, law_filter, m_llm))
    return {"hit": L.expected_hit(case, L.context_refs(ctx or "")), **_meta(spec, *m)}


def plain_hit(case, law_filter) -> bool | None:
    ctx = _retrieve(case, law_filter)()
    return L.expected_hit(case, L.context_refs(ctx))


def plant_error(answer: str, index: dict) -> tuple[str, str] | None:
    """Replace the first cited in-corpus section with a number that doesn't exist in that Act."""
    for act, sec in L.extract_citations(answer):
        if act in index and sec.isdigit():
            fake = str(int(sec) + 700)
            new = re.sub(rf"(?<![0-9A-Z]){re.escape(sec)}(?![0-9A-Z])", fake, answer, count=1)
            if new != answer and fake not in index[act]:
                return new, fake
    return None


def small_score(spec, answer, context):
    out, *m = timed(spec, agent.evaluate_response_node,
                    {"messages": [AIMessage(content=answer)], "context": [context], "intent": "LEGAL"})
    return {"score": out and out.get("evaluation_score"), **_meta(spec, *m)}
