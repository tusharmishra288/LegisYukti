"""LegisYukti evaluation pipeline (see README › Evaluation pipeline)."""
import os

# deepeval sends anonymous usage telemetry on import; eval runs shouldn't phone home.
# (deepeval 2.9.3's sentry telemetry also crashed on import with sentry-sdk 3; the eval
# group now pins deepeval 4.3.x.) Must be set before deepeval is first imported.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

# The app's exact-match caches (src/cache.py) stay off in eval runs: the concurrency test asks
# the same first questions as e2e, and cache hits would make latency and LLM-call numbers look
# better than the uncached path users get on a new question. (The judge has its own cache.)
os.environ.setdefault("APP_CACHE", "off")

# Eval runs keep the small model's replies (HyDE passage, rewrites, router) on disk across runs,
# so two runs retrieve from the same texts and a comparison measures the change, not gemma's
# run-to-run wording (README › Evaluation). EVAL_SMALL_CACHE=off for a fully fresh run.
os.environ.setdefault("EVAL_SMALL_CACHE", os.path.join(os.path.dirname(__file__), ".cache", "small_model.sqlite"))
