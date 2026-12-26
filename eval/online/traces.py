"""Reading production traces from LangSmith (shared by online_score and capture_failures)."""
from __future__ import annotations

import datetime as dt
import os

from langsmith import Client

PROJECT = os.getenv("LANGSMITH_PROJECT", "legisyukti-prod")
client = Client()


def _content(m):
    if isinstance(m, dict):
        return m.get("content") or (m.get("kwargs") or {}).get("content") or ""
    return getattr(m, "content", "") or ""


def _type(m):
    """'human' / 'ai' / 'tool' for plain dicts, LangChain-serialised dicts and message objects."""
    if isinstance(m, dict):
        if "kwargs" in m:                                    # {"lc":1,"type":"constructor","id":[...,"AIMessage"],"kwargs":{...}}
            return (m["kwargs"].get("type") or (m.get("id") or [""])[-1]).lower()
        return (m.get("type") or m.get("role") or "").lower()
    return type(m).__name__.lower()


def recent_runs(hours: float):
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    return list(client.list_runs(project_name=PROJECT, is_root=True, start_time=since))


def unpack(run) -> dict:
    """Question, delivered answer and retrieved context from a LangGraph root run."""
    ins = (run.inputs or {}).get("messages") or []
    outs = (run.outputs or {}).get("messages") or []
    question = next((_content(m) for m in reversed(ins) if "human" in _type(m)), "")
    answer = next((_content(m) for m in reversed(outs) if "ai" in _type(m) and _content(m).strip()), "")
    ctx = (run.outputs or {}).get("context") or []
    latency = (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else None
    return {"id": str(run.id), "question": question, "answer": answer,
            "context": "\n\n".join(ctx) if isinstance(ctx, list) else str(ctx),
            "intent": (run.outputs or {}).get("intent"), "error": run.error, "latency_s": latency,
            "start": run.start_time}


def feedback_map(run_ids) -> dict[str, dict[str, float]]:
    out: dict[str, dict] = {}
    ids = list(run_ids)
    for i in range(0, len(ids), 50):
        for f in client.list_feedback(run_ids=ids[i:i + 50]):
            out.setdefault(str(f.run_id), {})[f.key] = f.score if f.score is not None else f.value
    return out


def run_url(run) -> str:
    try:
        return client.get_run_url(run=run, project_name=PROJECT)
    except Exception:
        return f"langsmith run {run.id}"
