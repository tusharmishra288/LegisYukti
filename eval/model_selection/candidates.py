"""
Stage 2 candidates - one competition per model class, 5 per class (4 challengers +
the current model as the control). Shortlisted 2026-11-28; rationale in README › Evaluation

How the shortlist was built
  1. One quality leaderboard: Vectara Hallucination Leaderboard (HHEM-2.3, grounded
     summarisation; updated 2026-11-24) - https://github.com/vectara/hallucination-leaderboard
     It measures the failure that matters most here: adding facts that are not in the
     provided text (our retrieved statutes). Ranked by hallucination rate.
  2. Hard gates (OpenRouter catalog, 2026-11-28):
       - served on OpenRouter (the app's only provider)
       - BIG: tool calling (chat_node dispatches retrieve_legal_context); context >= 32K
       - answer rate >= 95 % on the leaderboard (models that refuse to summarise are out)
       - price ceiling: BIG <= $1.50 / M output tokens, SMALL <= $0.50 / M output tokens
       - GA, not preview / experimental
  3. Diversity: at most one model per vendor family per class, so the comparison is not
     five near-duplicates; the current model is kept as the control.
  4. Latency is NOT taken from a leaderboard: it depends on the host OpenRouter routes
     to, so it is measured end to end in our own runs (p50/p95 per candidate).
  5. Host precision: OPENROUTER_QUANTIZATIONS=bf16,fp8,unknown, in eval and production -
     open-weight models on full/8-bit hosts only (price routing would pick fp4/int4 hosts
     to save ~$0.0001/question); closed models pass as "unknown". Smoke test passed for
     all 10 candidates with it on (2026-11-28).

Estimated cost per question uses the gpt-oss core run's token counts (BIG ~2.6K in / ~1.4K out incl.
reasoning, ~0.8K for non-reasoning models; SMALL ~2.1K in / ~0.35K out) at OpenRouter list
prices - an estimate to rank cost, the runs record actual tokens.

Spec format = src.config.make_chat: "openrouter:<slug>[@effort]". Slugs change - verify:
    python -m eval.model_selection.first_test --find gemma-3
"""

BIG = [  # complex tasks: tool-calling dispatch + legal answer synthesis
    #  name                    spec                                         HHEM halluc.  $/M in-out    est. $/question
    ("gpt-oss-120b (stage 1)", "openrouter:openai/gpt-oss-120b"),          # 14.2 %      0.05-0.25     ~0.0005  control
    ("gpt-5.4-nano",           "openrouter:openai/gpt-5.4-nano"),          #  3.1 %      0.20-1.25     ~0.0023  lowest hallucination served
    ("gemini-2.5-flash-lite",  "openrouter:google/gemini-2.5-flash-lite"), #  3.3 %      0.10-0.40     ~0.0006  1M ctx, fast
    ("llama-3.3-70b",          "openrouter:meta-llama/llama-3.3-70b-instruct"),  # 4.1 %  0.10-0.32*   ~0.0005  non-reasoning, open weights
    ("deepseek-v4.1-flash",    "openrouter:deepseek/deepseek-v4.1-flash"), #  4.2 %      0.05-0.57     ~0.0009  open weights, reasoning
]   # * cheapest fp8 host (DeepInfra); OpenRouter's catalog list price is higher

SMALL = [  # simple tasks: intent, follow-up detection, query rewriting, score badge
    ("gpt-oss-20b (stage 1)",  "openrouter:openai/gpt-oss-20b"),           # not listed  0.03-0.13     ~0.0001  control
    ("gemma-3-12b",            "openrouter:google/gemma-3-12b-it"),        #  4.4 %      0.05-0.15     ~0.0002  non-reasoning
    ("mistral-small-2501",     "openrouter:mistralai/mistral-small-24b-instruct-2501"),  # 5.1 %  0.05-0.08  ~0.0001  cheapest
    ("qwen3-14b",              "openrouter:qwen/qwen3-14b"),               #  5.4 %      0.12-0.24     ~0.0003  reasoning (effort)
    ("nova-micro",             "openrouter:amazon/nova-micro-v1"),         #  5.5 %      0.035-0.14    ~0.0001  non-reasoning, fast
]

JUDGES = [  # Stage 3 judge: must be a different family from the chosen BIG model
    ("gemini-2.5-flash-lite",  "openrouter:google/gemini-2.5-flash-lite"), # if BIG is not Google
    ("gpt-5.4-mini",           "openrouter:openai/gpt-5.4-mini"),          # if BIG is Google; $0.75/$4.50 per M - judge only
    ("gpt-5.4",                "openrouter:openai/gpt-5.4"),               # added after run 1 (mini kappa 0.58 < 0.6); $2.50/$15 per M, eval only
]

# Stage 2 outcome (README › Evaluation): the app default now, and the control for any re-run.
CURRENT = {"big": BIG[2][1], "small": SMALL[1][1]}     # gemini-2.5-flash-lite + gemma-3-12b
FALLBACK = {"big": BIG[1][1], "small": SMALL[0][1] + "@low"}  # other vendor, for outages (Stage 4)
JUDGE = JUDGES[2][1]   # gpt-5.4: statute kappa 0.90 [0.74, 1.0], completeness 0.68; mini 0.65 (README › Evaluation)
