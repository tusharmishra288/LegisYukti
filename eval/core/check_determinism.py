"""
Is the small model's per-question text repeatable? (README › Evaluation.)

Since HyDE, two identical e2e runs agree on only ~24 of 76 answers: gemma writes the HyDE
passage and the 2 search rewrites afresh on every run, and at temperature 0 they still vary,
so the references (and then the answers) vary. This asks for each text twice per question,
first with OpenRouter's default routing, then pinned to each host that serves the model, and
counts identical pairs. A host that repeats itself can be pinned (OPENROUTER_PROVIDERS);
if none does, the eval caches these texts instead (item 13 option b).

    uv run python -m eval.core.check_determinism                 # 20 dev questions
    uv run python -m eval.core.check_determinism --n 10 --providers deepinfra novita
-> eval/results/determinism_small.json. About 80 small-model calls per routing tried.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

from eval.common import goldens as G
from eval.common.llm import make_chat
from eval.common.paths import RESULTS
from eval.common.pipeline import retry_transient


def hosts(slug: str) -> list[dict]:
    """Hosts serving the model, from OpenRouter's public endpoints API."""
    req = urllib.request.Request(f"https://openrouter.ai/api/v1/models/{slug}/endpoints",
                                 headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)["data"]
    return [{"name": e.get("provider_name"), "tag": e.get("tag"), "quantization": e.get("quantization"),
             "seed": "seed" in (e.get("supported_parameters") or [])} for e in data.get("endpoints", [])]


def texts(chat, question: str) -> tuple[str, str]:
    from src.prompts import get_hyde_prompt, mqr_prompt     # the app's own prompts, unchanged
    hyde = retry_transient(chat.invoke, get_hyde_prompt().format(question=question)).content.strip()
    rewrites = retry_transient(chat.invoke, mqr_prompt().format(question=question)).content.strip()
    return hyde, rewrites


def trial(label: str, chat, questions: list[str]) -> dict:
    same_h = same_r = errors = 0
    t0 = time.time()
    examples = []
    for q in questions:
        try:
            (h1, r1), (h2, r2) = texts(chat, q), texts(chat, q)
        except Exception as exc:                      # a host that refuses the request
            errors += 1
            examples.append({"question": q[:80], "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        same_h += h1 == h2
        same_r += r1 == r2
        if (h1 != h2 or r1 != r2) and len(examples) < 3:
            examples.append({"question": q[:80], "hyde_same": h1 == h2, "rewrites_same": r1 == r2,
                             "rewrites": [r1, r2]})
    done = len(questions) - errors
    out = {"routing": label, "questions": done, "errors": errors,
           "hyde_identical": same_h, "rewrites_identical": same_r,
           "both_rate": round(min(same_h, same_r) / done, 3) if done else None,
           "seconds": round(time.time() - t0, 1), "examples": examples}
    print(f"{label:28s} HyDE {same_h}/{done}  rewrites {same_r}/{done}  errors {errors}  ({out['seconds']} s)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="dev questions to use")
    ap.add_argument("--providers", nargs="*", help="hosts to pin (default: every host serving the model)")
    ap.add_argument("--seed", type=int, help="also send a fixed sampling seed (hosts that support it)")
    a = ap.parse_args()
    spec = os.getenv("MODEL_SMALL", "openrouter:google/gemma-3-12b-it")
    slug = spec.partition(":")[2].partition("@")[0]
    questions = [c["question"] for c in G.cases("dev") if G.is_legal(c) and not c.get("depends_on")][: a.n]
    found = hosts(slug)
    print(f"{slug}: {len(found)} hosts: " + ", ".join(f"{h['name']} ({h['quantization']})" for h in found))
    names = a.providers if a.providers is not None else list(dict.fromkeys(h["name"] for h in found))
    seeded = (lambda chat: chat.bind(seed=a.seed)) if a.seed is not None else (lambda chat: chat)
    tag = f" + seed {a.seed}" if a.seed is not None else ""
    trials = [trial("default routing" + tag, seeded(make_chat(spec, max_tokens=1536)), questions)]
    for name in names:
        trials.append(trial(f"pinned: {name}{tag}", seeded(make_chat(spec, max_tokens=1536, providers=[name])), questions))
    out = RESULTS / ("determinism_small.json" if a.seed is None else "determinism_small_seed.json")
    out.write_text(json.dumps({"model": spec, "hosts": found, "trials": trials}, indent=2, ensure_ascii=False))
    print(f"wrote {out.relative_to(RESULTS.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
