"""
Configuration module for the Agentic RAG Framework System.

Centralizes all system configuration including:
- Directory structure and paths
- Hardware detection and model selection
- API authentication and service endpoints
- LLM model configurations optimized for legal reasoning
"""

import os
import re
import torch
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

# --- Directory Structure ---
# Project root and core directories for legal document processing
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DOCS_DIR = PROJECT_ROOT / "docs"  # Source legal PDFs
SCRATCH_DIR = PROJECT_ROOT / "scratch"  # Intermediate processing files
CACHE_DIR = PROJECT_ROOT / "model_cache"  # Model weights and embeddings
LOG_DIR = PROJECT_ROOT / "logs"  # Application logs

# Ensure all required directories exist
for d in [DOCS_DIR, SCRATCH_DIR, CACHE_DIR, LOG_DIR]:
    d.mkdir(exist_ok=True)

# Load environment variables from project root
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# --- Model Caching Configuration ---
# Redirect model caches to project directory for portability
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["FASTEMBED_CACHE_PATH"] = str(CACHE_DIR / "fastembed")

# --- Hardware Detection ---
# Order of preference: an explicit DEVICE_TYPE override, then CUDA (Linux/Windows
# with an NVIDIA card), then MPS (Apple Silicon), then CPU.
#
# DEVICE_TYPE was already being set in docker-compose.yml but nothing ever read
# it; it is now the supported override. An override naming an unavailable backend
# warns and falls back rather than crashing, so a .env copied between machines
# does not break the app.
def _detect_device() -> str:
    requested = (os.getenv("DEVICE_TYPE") or "").strip().lower()

    def available(name: str) -> bool:
        if name == "cuda":
            return torch.cuda.is_available()
        if name == "mps":
            # Apple Silicon GPU. getattr guards torch builds without the backend.
            mps = getattr(torch.backends, "mps", None)
            return bool(mps and mps.is_available() and mps.is_built())
        return name == "cpu"

    if requested:
        if requested in ("cuda", "mps", "cpu") and available(requested):
            return requested
        logger.warning(
            f"⚠️ DEVICE_TYPE={requested!r} requested but unavailable on this machine - auto-detecting."
        )
    for candidate in ("cuda", "mps"):
        if available(candidate):
            return candidate
    return "cpu"


DEVICE = _detect_device()

# --- Model Selection ---
# High-quality embedding model for legal text semantic search
EMBED_MODEL_ID = "intfloat/e5-small-v2"

# Two model tiers (selected in eval Stage 2):
#   MODEL_BIG   - complex tasks: tool-calling dispatch, legal answer synthesis
#   MODEL_SMALL - simple tasks: intent/follow-up routing, query expansion, chat replies
# Stage 2 (README › Evaluation): gemini-2.5-flash-lite + gemma-3-12b, chosen as the cheapest
# models statistically tied with the best on the goldens. No automatic fallback: if a model
# is down for long, switch it in Space settings (tested replacements: big
# openrouter:openai/gpt-5.4-nano, small openrouter:openai/gpt-oss-20b@low).
# Format "openrouter:<slug>[@effort]", e.g. "openrouter:openai/gpt-oss-120b". Every model runs
# on OpenRouter (pay-as-you-go; Groq was dropped: its free tier allowed ~33 questions/day and
# its paid tier was closed to sign-ups). Overridable from .env / HF Space settings.
MODEL_BIG = (os.getenv("MODEL_BIG") or "").strip() or "openrouter:google/gemini-2.5-flash-lite"
MODEL_SMALL = (os.getenv("MODEL_SMALL") or "").strip() or "openrouter:google/gemma-3-12b-it"
# Optional: pin OpenRouter's upstream providers, e.g. "deepinfra,novita" (same model can be
# served at different quantisation/speed by different hosts; pinning reduces variance).
OPENROUTER_PROVIDERS = [p.strip() for p in (os.getenv("OPENROUTER_PROVIDERS") or "").split(",") if p.strip()]
# Optional: only hosts serving these precisions, e.g. "bf16,fp8,unknown". By default
# OpenRouter routes by price, and the cheapest gpt-oss hosts serve it at fp4/int4.
# Default = the evaluated setting, so a missing Space variable can't silently route to 4-bit hosts.
OPENROUTER_QUANTIZATIONS = [q.strip() for q in (os.getenv("OPENROUTER_QUANTIZATIONS") or "bf16,fp8,unknown").split(",") if q.strip()]

# Fallback message when no relevant legal context is found
NO_CONTEXT_MSG = "I could not find any legally verified references for this specific query."

# --- API Authentication ---
# Required API keys for external services
HF_TOKEN = os.getenv("HF_TOKEN")  # For gated HuggingFace models
QDRANT_URL = os.getenv("QDRANT_URL")  # Vector database endpoint
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")  # Vector database authentication
# Collection name is configurable so a re-index can be built and validated in a new
# collection, then switched to (blue/green) without touching the live one.
QDRANT_COLLECTION = (os.getenv("QDRANT_COLLECTION") or "").strip() or "indian_legal_library_v3"   # the evaluated index
DB_URI = os.getenv("POSTGRES_URI")  # Conversation persistence database

# Authentication validation with helpful error messages: only for providers in use
_providers = {m.partition(":")[0] for m in (MODEL_BIG, MODEL_SMALL)}
if "openrouter" in _providers and not os.getenv("OPENROUTER_API_KEY"):
    logger.critical("❌ OPENROUTER_API_KEY is missing from .env (an openrouter: model is configured)!")
if not HF_TOKEN:
    logger.warning("⚠️ HF_TOKEN not found. Gated models may be inaccessible.")
else:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    logger.success("🔑 HuggingFace Token authenticated.")

logger.info(f"🖥️  Hardware Acceleration: {DEVICE.upper()} detected.")
if DEVICE == "mps":
    # FlashRank runs on ONNX Runtime (CPU only), so reranking does not benefit.
    logger.info("🍎 Apple Silicon GPU in use for embeddings. Note: FlashRank reranking stays on CPU.")

# --- LLM Model Configurations ---
REASONING_MODELS = re.compile(r"gpt-oss|qwen3|deepseek-r1|magistral|reasoning", re.I)


def make_chat(spec: str, max_tokens: int = 800, temperature: float = 0, default_effort: str | None = None,
              cache=None):
    """Build a chat model from "provider:model[@effort]". Shared by the app and eval/ code.

    effort (low | medium | high) caps a reasoning model's hidden thinking, which counts
    against max_tokens: gpt-oss-20b at the provider default spent all 1024 tokens
    thinking and returned an EMPTY answer (finish_reason=length); at "low" it uses ~50.
    An explicit "@effort" in the spec wins; otherwise default_effort applies, and only
    to reasoning models (REASONING_MODELS), since others reject the parameter.
    """
    provider, _, model = spec.partition(":")
    cached = {"cache": cache} if cache is not None else {}   # LangChain exact-match cache (src/cache.py)
    effort = None
    if "@" in model:
        model, _, effort = model.partition("@")
    elif default_effort and REASONING_MODELS.search(model):
        effort = default_effort
    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter   # installed only if an OpenRouter model is used
        extra = {"reasoning": {"effort": effort}} if effort else {}
        route = {}
        if OPENROUTER_PROVIDERS:
            route.update(order=OPENROUTER_PROVIDERS, allow_fallbacks=True)
        if OPENROUTER_QUANTIZATIONS:
            route["quantizations"] = OPENROUTER_QUANTIZATIONS
        if route:
            extra["openrouter_provider"] = route
        # Request timeout: the SDK default is none, so a hung request waited forever (an eval run
        # stalled for an hour, 1 Dec 2026). A timeout raises, and the callers' retries take over.
        timeout_ms = int(float(os.getenv("OPENROUTER_TIMEOUT_S", "120")) * 1000)
        return ChatOpenRouter(model=model, temperature=temperature, max_tokens=max_tokens,
                              openrouter_api_key=os.getenv("OPENROUTER_API_KEY"), max_retries=2,
                              timeout=timeout_ms, **extra, **cached)
    raise ValueError(f"Unknown model provider in {spec!r} (use openrouter:<slug>)")


# Reply budgets. gpt-oss models spend part of max_tokens on hidden reasoning: at 800,
# 99 of 103 answer syntheses were cut off mid-answer (eval core-v3, finish_reason=length);
# at 2048, 7 of 286 still were (reply p50 1311, p90 1705 tokens). Unused budget is free.
BIG_MAX_TOKENS = int(os.getenv("MODEL_BIG_MAX_TOKENS", "3072"))
SMALL_MAX_TOKENS = int(os.getenv("MODEL_SMALL_MAX_TOKENS", "1536"))   # 1024 still cut off ~1 in 400 calls

# Bigger model: legal answer synthesis (temperature 0 for consistency)
llm = make_chat(MODEL_BIG, max_tokens=BIG_MAX_TOKENS)

# Bigger model for tool-calling dispatch, with reasoning capped: choosing one tool call
# needs ~200 tokens (p50 195), but at the default effort 8 of 292 dispatches reasoned until
# the 2048 cap and returned no tool call. "@effort" in MODEL_BIG overrides this default.
dispatch_llm = make_chat(MODEL_BIG, max_tokens=1024, default_effort="low")

# Smaller model: routing, query expansion, auditing, scoring
# Simple tasks need little thinking: "low" unless MODEL_SMALL says "@medium" etc.
# Exact-match reply cache (src/cache.py): the same router / rewrite / HyDE prompt is not
# paid for twice. Off in eval runs (APP_CACHE=off) so they measure the uncached path.
from .cache import small_model_cache
fast_llm = make_chat(MODEL_SMALL, max_tokens=SMALL_MAX_TOKENS, default_effort="low", cache=small_model_cache)
