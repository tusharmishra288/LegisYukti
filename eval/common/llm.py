"""
Chat-model factory for eval code: "openrouter:<slug>[@effort]".

Same format and behaviour as src.config.make_chat, deliberately duplicated: importing
src.config pulls in torch, which the scheduled online jobs (GitHub Actions) shouldn't
have to install just to call a judge model.
"""
import os
import re

from dotenv import load_dotenv

from .paths import ROOT

load_dotenv(ROOT / ".env")


REASONING_MODELS = re.compile(r"gpt-oss|qwen3|deepseek-r1|magistral|reasoning", re.I)


def make_chat(spec: str, max_tokens: int = 800, temperature: float = 0, default_effort: str | None = None,
              providers: list[str] | None = None):
    """Build a chat model from "provider:model[@effort]". Shared by the app and eval/ code.

    effort (low | medium | high) caps a reasoning model's hidden thinking, which counts
    against max_tokens: gpt-oss-20b at the provider default spent all 1024 tokens
    thinking and returned an EMPTY answer (finish_reason=length); at "low" it uses ~50.
    An explicit "@effort" in the spec wins; otherwise default_effort applies, and only
    to reasoning models (REASONING_MODELS), since others reject the parameter.
    """
    provider, _, model = spec.partition(":")
    effort = None
    if "@" in model:
        model, _, effort = model.partition("@")
    elif default_effort and REASONING_MODELS.search(model):
        effort = default_effort
    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter
        extra = {"reasoning": {"effort": effort}} if effort else {}
        # providers= pins exactly these hosts (no fallback), e.g. for a determinism check;
        # otherwise OPENROUTER_PROVIDERS sets a preferred order with fallback.
        pinned = providers is not None
        providers = providers if pinned else [p.strip() for p in (os.getenv("OPENROUTER_PROVIDERS") or "").split(",") if p.strip()]
        quants = [q.strip() for q in (os.getenv("OPENROUTER_QUANTIZATIONS") or "bf16,fp8,unknown").split(",") if q.strip()]
        route = {}
        if providers:
            route.update(order=providers, allow_fallbacks=not pinned)
        if quants:
            route["quantizations"] = quants
        if route:
            extra["openrouter_provider"] = route
        # Request timeout: the SDK default is none, so a hung request waited forever (an eval run
        # stalled for an hour, 1 Dec 2026). A timeout raises, and the callers' retries take over.
        timeout_ms = int(float(os.getenv("OPENROUTER_TIMEOUT_S", "120")) * 1000)
        return ChatOpenRouter(model=model, temperature=temperature, max_tokens=max_tokens,
                              openrouter_api_key=os.getenv("OPENROUTER_API_KEY"), max_retries=2,
                              timeout=timeout_ms, **extra)
    raise ValueError(f"Unknown model provider in {spec!r} (use openrouter:<slug>)")
