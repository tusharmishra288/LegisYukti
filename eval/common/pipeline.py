"""
LegisYuktiPipeline: the real LangGraph app, built ONCE per eval run and shared by
every check (so one results file provably measures one pipeline).

    p = LegisYuktiPipeline()                 # optional ablation="scorer_off" | "auditor_flag_only"
    r = p.invoke("question", thread_id="eval-x")
    r -> {question, answer, draft, context, intent, is_followup, law_filter,
          scorer_score, retried, used_fallback, auditor_rewrote, latency_s, llm_calls,
          llm_errors, degraded, rate_limit_wait_s, truncated, error}

Uses an in-memory checkpointer, so eval runs never touch real workspaces in Neon.

Rate limits. The app swallows LLM errors on purpose (the auditor passes the draft
through, the scorer returns 8) so a visitor still gets an answer. In an eval run
that would silently score a degraded pipeline, so every LLM error is caught with a
callback, even ones a node swallowed:
  * per-minute limit (TPM/RPM)  -> wait the time the provider asks for, re-run the case
  * per-day limit (TPD/RPD)     -> raise DailyLimit (the runner saves and you --resume)
  * network blip (DNS, reset, timeout, 502-504) -> short wait, re-run the case
  * any other swallowed error   -> the row is marked degraded
A re-run restarts from the thread's state before the failed attempt, so a retry
never sees the failed turn in its history.
"""
from __future__ import annotations

import re
import time
import uuid

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

MAX_WAIT_S = 15 * 60          # a "per-day" wait shorter than this is just waited out


class DailyLimit(Exception):
    def __init__(self, wait_s: float | None, message: str):
        self.wait_s = wait_s
        super().__init__(message)


class _LLMErrors(BaseCallbackHandler):
    """Records every LLM error, including the ones a node catches and hides, and every
    reply cut off at max_tokens (a reasoning model can spend the whole budget thinking
    and return an empty or truncated answer)."""
    def __init__(self):
        self.errors: list[str] = []
        self.truncated: list[str] = []

    def on_llm_error(self, error, **kwargs):
        self.errors.append(f"{type(error).__name__}: {error}")

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations or []:
            for g in gens:
                msg = getattr(g, "message", None)
                meta = {**(g.generation_info or {}), **(getattr(msg, "response_metadata", None) or {})}
                if meta.get("finish_reason") == "length":
                    self.truncated.append(meta.get("model_name") or meta.get("model") or "?")


def _is_rate_limit(msg: str) -> bool:
    # "too.?many.?requests" also matches OpenRouter's TooManyRequestsResponseError (one word),
    # which the old "too many requests" missed: a 429 was recorded as an error, not waited out.
    return bool(re.search(r"RateLimit|\b429\b|rate.?limit|too.?many.?requests", msg, re.I))


def _wait_seconds(msg: str) -> float | None:
    """'Please try again in 1h2m3.5s' / '7m12s' / '2.3s' / '450ms' -> seconds."""
    m = re.search(r"try again in\s+((?:[\d.]+h)?(?:[\d.]+m(?!s))?(?:[\d.]+s)?(?:[\d.]+ms)?)", msg)
    if not m or not m.group(1):
        return None
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)):
        total += float(val) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


TRANSIENT = re.compile(r"nodename nor servname|Name or service not known|Temporary failure in name resolution|"
                       r"ConnectError|ConnectTimeout|ReadTimeout|Connection reset|RemoteProtocolError|"
                       r"ResponseHandlingException|Server disconnected|\b50[234]\b|Timeout|timed out", re.I)


def is_transient(msg: str) -> bool:
    """Network blips (DNS, resets, timeouts, 502-504): worth a short wait and a retry."""
    return bool(TRANSIENT.search(msg or ""))


def retry_transient(fn, *args, attempts: int = 6, **kwargs):
    """Call fn, retrying network blips and per-minute rate limits (429) with a growing wait
    (shared by the eval scripts). A daily limit is not retried."""
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            limited = _is_rate_limit(msg) and not _is_daily(msg)
            if i == attempts - 1 or not (is_transient(msg) or limited):
                raise
            wait = (_wait_seconds(msg) or 15 * (i + 1)) if limited else 5 * (i + 1)
            print(f"   {'rate limited' if limited else 'network error'} ({type(exc).__name__}), "
                  f"retrying in {wait:.0f}s ({i + 1}/{attempts - 1})", flush=True)
            time.sleep(wait)


def _is_daily(msg: str) -> bool:
    return bool(re.search(r"per day|\bTPD\b|\bRPD\b|daily", msg, re.I))


class LegisYuktiPipeline:
    def __init__(self, ablation: str | None = None, max_wait_s: float = MAX_WAIT_S):
        import src.agent as agent
        from langgraph.checkpoint.memory import MemorySaver

        self.ablation = ablation
        self.max_wait_s = max_wait_s
        if ablation == "scorer_off":        # score but never loop back (SCORER_MODE=score)
            agent.SCORER_MODE = "score"
        elif ablation == "scorer_retry":    # the old behaviour, for A/B
            agent.SCORER_MODE = "retry"
        elif ablation == "auditor_flag_only":  # auditor judges, never rewrites (AUDITOR_MODE=flag)
            agent.AUDITOR_MODE = "flag"
        elif ablation == "auditor_rewrite":    # the old behaviour, for A/B
            agent.AUDITOR_MODE = "rewrite"
        elif ablation:
            raise ValueError(f"unknown ablation {ablation!r}")
        self.saver = MemorySaver()
        self.graph = agent.create_graph(self.saver)

    def invoke(self, question: str, thread_id: str | None = None, retries: int = 6) -> dict:
        from src.streaming import final_answer_from_messages, iter_answer
        from src.telemetry import finish_trace, get_callbacks, start_trace

        thread_id = thread_id or f"eval-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        before = self.graph.get_state(config)            # state to restart from on a retry
        has_history = bool(before.values)
        error, trace, other_errors, waited, truncated = None, None, [], 0.0, []

        for attempt in range(retries):
            if attempt:                                   # drop the failed attempt
                if not has_history:
                    self.saver.delete_thread(thread_id)
            run_config = before.config if (attempt and has_history) else config
            catcher = _LLMErrors()
            trace = start_trace(question)
            t0 = time.perf_counter()
            error = None
            try:
                for _ in iter_answer(self.graph.stream(
                        {"messages": [HumanMessage(content=question)]},
                        config={**run_config, "callbacks": get_callbacks() + [catcher]},
                        stream_mode="messages")):
                    pass
            except Exception as exc:                      # recorded, never raised
                error = f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - t0
            trace = finish_trace(trace)

            limits = [e for e in catcher.errors + ([error] if error else []) if _is_rate_limit(e)]
            other_errors = [e for e in catcher.errors if not _is_rate_limit(e)]
            truncated = catcher.truncated
            blips = [e for e in other_errors + ([error] if error else []) if is_transient(e)]
            if not limits and blips and attempt < retries - 1:     # network blip: short wait, re-run
                wait = 10 * (attempt + 1)
                print(f"   network error, re-running in {wait}s (attempt {attempt + 1}/{retries})", flush=True)
                time.sleep(wait)
                waited += wait
                continue
            if not limits:
                break
            msg = limits[-1]
            wait = _wait_seconds(msg)
            if _is_daily(msg) and (wait is None or wait > self.max_wait_s):
                if not has_history:
                    self.saver.delete_thread(thread_id)
                raise DailyLimit(wait, msg)
            if attempt == retries - 1:
                error = error or f"RateLimit (still limited after {retries} attempts): {msg[:200]}"
                break
            wait = (wait if wait is not None else 20 * (attempt + 1)) + 2
            print(f"   rate limited, waiting {wait:.0f}s (attempt {attempt + 1}/{retries})", flush=True)
            time.sleep(wait)
            waited += wait

        state = self.graph.get_state(config).values or {}
        msgs = state.get("messages", [])
        answer = final_answer_from_messages(msgs)
        ai = [m.content for m in msgs if isinstance(m, AIMessage) and (m.content or "").strip()]
        draft = next((a for a in reversed(ai[:-1]) if "Disclaimer" in a), answer)
        t = trace.as_dict() if trace else {}
        return {
            "question": question,
            "answer": answer,
            "draft": draft,
            "context": "\n\n".join(state.get("context", []) or []),
            "intent": state.get("intent"),
            "is_followup": state.get("is_followup"),
            "law_filter": state.get("law_filter"),
            "scorer_score": state.get("evaluation_score"),
            "retried": (state.get("retry_count") or 0) > 0,
            "used_fallback": any(s.get("name") == "retrieval:fallback-global" for s in t.get("spans", [])),
            "auditor_rewrote": bool(draft) and draft.strip() != answer.strip(),
            "latency_s": round(latency, 2),
            "llm_calls": t.get("llm_call_count"),
            "llm_errors": other_errors,
            "degraded": bool(other_errors) or bool(error and _is_rate_limit(error)),
            "rate_limit_wait_s": round(waited),
            "truncated": truncated,              # model names of replies cut off at max_tokens
            "error": error,
        }


def thread_for(case: dict, tag: str) -> str:
    """Follow-ups share their parent's thread so the conversation carries over."""
    return f"eval-{case.get('depends_on') or case['id']}-{tag}"
