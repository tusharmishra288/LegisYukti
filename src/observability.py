"""
Production tracing and feedback (LangSmith), off unless LEGISYUKTI_TRACING=true.

Why not LANGSMITH_TRACING? That turns on LangChain's global tracer, which uploads
raw text. Here a tracer is attached explicitly, with a client-side anonymizer, so
emails, phone numbers, Aadhaar- and PAN-shaped numbers never leave the app.

Env: LEGISYUKTI_TRACING=true, LANGSMITH_API_KEY, LANGSMITH_PROJECT (default legisyukti-prod)
"""
from __future__ import annotations

import os
import re
import uuid
from functools import lru_cache

from loguru import logger

TRACING = os.getenv("LEGISYUKTI_TRACING", "false").lower() in ("1", "true", "yes")
PROJECT = os.getenv("LANGSMITH_PROJECT", "legisyukti-prod")

PII_RULES = [
    {"pattern": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "replace": "<email>"},
    {"pattern": re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "replace": "<phone>"},
    {"pattern": re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "replace": "<aadhaar>"},
    {"pattern": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "replace": "<pan>"},
]


def redact(text: str) -> str:
    for rule in PII_RULES:
        text = rule["pattern"].sub(rule["replace"], text or "")
    return text


@lru_cache(maxsize=1)
def client():
    from langsmith import Client
    from langsmith.anonymizer import create_anonymizer
    return Client(anonymizer=create_anonymizer(PII_RULES))


def tracer(opted_out: bool = False):
    """A LangSmith tracer for one request, or None when tracing is off / the visitor opted out."""
    if not TRACING or opted_out:
        return None
    try:
        from langchain_core.tracers import LangChainTracer
        return LangChainTracer(project_name=PROJECT, client=client())
    except Exception as e:                                  # tracing must never break the app
        logger.warning(f"Tracing disabled: {e}")
        return None


def run_metadata() -> dict:
    return {"app_version": os.getenv("APP_VERSION", "dev"),
            "model_big": os.getenv("MODEL_BIG", "default"), "model_small": os.getenv("MODEL_SMALL", "default"),
            "collection": os.getenv("QDRANT_COLLECTION") or "indian_legal_library_v3"}


def new_run_id() -> uuid.UUID:
    return uuid.uuid4()


@lru_cache(maxsize=1)
def _session_id():
    """The tracing project's id. LangSmith calls a project a "session"."""
    try:
        return client().read_project(project_name=PROJECT).id
    except Exception:
        return None


def feedback(run_id, key: str, score=None, value=None, comment: str | None = None) -> None:
    """Attach feedback to a traced run. Silent no-op when tracing is off.

    As LangSmith's SDK documents: trace_id = the root run's id (the app passes the graph's
    run_id, which is the root) and session_id = the project's id. Without session_id the SDK
    warns that run-only feedback will stop working; project_id must NOT be used with run_id
    (rejected). Each fallback still records the feedback on older SDKs."""
    if not TRACING or not run_id:
        return
    kwargs = dict(score=score, value=value, comment=redact(comment) if comment else None)
    sid = _session_id()
    attempts = ([dict(trace_id=run_id, session_id=sid)] if sid else []) + [dict(trace_id=run_id), {}]
    error = None
    for extra in attempts:
        try:
            client().create_feedback(run_id, key, **extra, **kwargs)
            return
        except Exception as e:
            error = e
    logger.warning(f"Feedback '{key}' not sent: {error}")
