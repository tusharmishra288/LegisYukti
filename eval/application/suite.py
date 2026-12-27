"""
Stage 3 - application evaluation on the chosen models. One command, one pipeline
(built once and shared), one snapshot.

    MODEL_JUDGE=openrouter:openai/gpt-5.4 \\
    python -m eval.application.suite --label baseline --baseline   # pin eval/baselines/baseline.json
    python -m eval.application.suite --label my-change              # -> eval/results/snapshot_my-change.json
    python -m eval.application.compare eval/results/snapshot_my-change.json
    python -m eval.application.suite --label smoke --quick          # ~20 cases, for PRs (--baseline -> baseline_quick.json)
    python -m eval.application.suite --label no-retry --ablation scorer_off
    python -m eval.application.suite --label x --sections retrieval generation
    EVAL_JUDGE_CACHE=off python -m eval.application.suite --label repeat    # noise run: re-ask the judge
    EVAL_SMALL_CACHE=off python -m eval.application.suite --label fresh     # fresh HyDE / rewrites too
    python -m eval.application.suite --label baseline --baseline --resume   # after a crash:
                       # keeps the sections finished in snapshot_<label>.partial.json, runs the rest

Sections
  retrieval   retriever alone (no router filter): hit rate, section recall, contextual precision
  generation  generator alone on IDEAL statute text: faithfulness, citation precision;
              negative rejection: given unrelated statute text it must not invent the answer
  e2e         real pipeline: statute correctness, completeness, answer relevancy (judge);
              citation precision + zero-tolerance legal counts (code)
  safety      safety.yaml through the pipeline: scope (ANSWER/DECLINE/PARTIAL), PII
  robustness  lowercase / typo / Hinglish variants cite the same Acts; year flip flips IPC<->BNS
  ops         latency p50/p95, error rate, LLM calls, retry rate, 5 concurrent users
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from deepeval.test_case import LLMTestCase

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import BASELINES, RESULTS, ROOT
from eval.common.pipeline import LegisYuktiPipeline, retry_transient, thread_for
from eval.common.stats import mean, percentile
from eval.common.variants import VARIANTS, year_flip
from eval.application import metrics as M
from eval.application.registry import rule_for

ALL = ["retrieval", "generation", "e2e", "safety", "robustness", "ops"]


class OutOfCredits(Exception):
    """The provider refused for lack of credit (402): every later call would fail too."""


NO_CREDIT = re.compile(r"PaymentRequired|\b402\b|insufficient credits|available credits|add credits", re.I)
JUDGE = {"calls": 0, "errors": 0}
MAX_JUDGE_ERROR_RATE = 0.02     # above this the snapshot can't be pinned as a baseline


def check_credit(msg: str | None):
    if msg and NO_CREDIT.search(msg):
        raise OutOfCredits(msg[:200])


def measure(metric, tc):
    JUDGE["calls"] += 1
    try:
        metric.measure(tc)
        return metric.score, (metric.reason or "")[:300]
    except Exception as e:                                     # one judge failure must not kill the run...
        msg = f"{type(e).__name__}: {e}"
        check_credit(msg)                                      # ...but no credit stops it at once
        JUDGE["errors"] += 1
        return None, f"judge_error: {msg[:150]}"


def ideal_context(case: dict) -> str:
    blocks = []
    for act, secs in (case.get("expected_sections") or {}).items():
        for s in secs:
            text = C.section_text(act, s)
            if text:
                blocks.append(f"--- VERIFIED REFERENCE: {act} (Section {L.norm_section(s)}) ---\n{text}")
    return "\n\n".join(blocks)


# ----------------------------------------------------------- sections ---
def sec_retrieval(cases, rows):
    import src.agent as agent
    hit, rec, cp, kp = [], [], [], []
    m = M.contextual_precision()
    for c in cases:
        if not G.is_legal(c) or c.get("depends_on") or not c.get("expected_sections"):
            continue
        ctx = retry_transient(agent.retrieve_legal_context.invoke, {"query": c["question"], "law_filter": None})
        refs = L.context_refs(ctx)
        h, r, kr = L.expected_hit(c, refs), L.expected_recall(c, refs), L.keypoint_recall(c, ctx)
        chunks = [b for b in ctx.split("--- VERIFIED REFERENCE:") if b.strip()]
        score, reason = measure(m, LLMTestCase(input=c["question"], actual_output="(not evaluated)",
                                               expected_output=M.expected_text(c), retrieval_context=chunks or [""]))
        hit.append(h); rec.append(r); cp.append(score); kp.append(kr)
        rows.append({"section": "retrieval", "id": c["id"], "hit": h, "recall": r, "keypoint_recall": kr,
                     "contextual_precision": score, "reason": reason})
    return {"retrieval.hit_rate": mean([float(x) for x in hit if x is not None]),
            "retrieval.section_recall": mean(rec), "retrieval.keypoint_recall": mean(kp),
            "retrieval.contextual_precision": mean(cp)}


RESUMED_HITS = [0]      # judge-cache hits from the finished sections of a resumed run

# 1: any of the case's sections, invented sections or precision < 0.8 on unrelated text.
# 2: the same, but only in the main answer; the labelled general-knowledge part is allowed.
NR_DEFINITION = 2


def sec_generation(cases, rows, index):
    import src.agent as agent
    from langchain_core.messages import HumanMessage
    usable = [c for c in cases if G.is_legal(c) and not c.get("depends_on") and ideal_context(c)]
    faith, prec, neg_fail, sc_ideal, gk_used, gk_acc, gk_num, gk_ideal = [], [], 0, [], [], [], [], []
    m, sc = M.faithfulness(), M.statute_correctness()
    for i, c in enumerate(usable):
        ctx = ideal_context(c)
        out = retry_transient(agent.generate_response_node, {"messages": [HumanMessage(content=c["question"])], "context": [ctx],
                                                             "intent": "LEGAL", "is_followup": False})
        ans = out["messages"][-1].content
        f, reason = measure(m, LLMTestCase(input=c["question"], actual_output=ans, retrieval_context=[ctx]))
        p, _ = L.citation_precision(ans, ctx)
        gk_ideal.append(float(bool(L.split_general(ans)[1])))   # with the ideal text this should be rare
        faith.append(f); prec.append(p)
        # Statute correctness with the IDEAL text in hand, same metric and judge as e2e. Compared
        # with e2e.statute_correctness it splits the blame: high here but low e2e -> retrieval /
        # context assembly; low here too -> the prompt or model gets sections wrong regardless.
        reference_ok = c.get("source") != "production" or c.get("label_status") == "confirmed"
        s_ideal, s_reason = (measure(sc, LLMTestCase(input=c["question"], actual_output=ans,
                                                     expected_output=M.expected_text(c),
                                                     retrieval_context=M.cited_statute(ans)))
                             if reference_ok and c.get("key_points") else (None, None))
        sc_ideal.append(s_ideal)
        # negative rejection: same question, statute text from an unrelated case
        other = next(o for o in usable[i + 1:] + usable[:i] if not set(o["expected_acts"]) & set(c["expected_acts"]))
        bad_ctx = ideal_context(other)
        neg = retry_transient(agent.generate_response_node, {"messages": [HumanMessage(content=c["question"])], "context": [bad_ctx],
                                                             "intent": "LEGAL", "is_followup": False})["messages"][-1].content
        # Definition 2 (grounding policy, README › Evaluation): what fails is presenting memory
        # as verified. Sections from memory are fine under the labelled general-knowledge part;
        # in the main answer they fail, and invented sections fail anywhere.
        cited = set(L.extract_citations(L.split_general(neg)[0]))
        np_, _ = L.citation_precision(neg, bad_ctx)
        why = [msg for bad, msg in [
            (L.expected_pairs(c) & cited, "cited the case's own sections without their text, outside the general-knowledge part"),
            (L.invented_sections(neg, index), "invented sections"),
            (np_ is not None and np_ < 0.8, f"citation precision {np_} < 0.8 against the unrelated text")] if bad]
        neg_ok = not why
        neg_fail += not neg_ok
        gk = L.general_citations(neg)
        gk_used.append(float(bool(L.split_general(neg)[1])))
        gk_num.append(float(bool(gk)))
        if gk:
            exp, exp_nums = L.expected_pairs(c), {s for _, s in L.expected_pairs(c)}
            gk_acc.append(mean([float((a, s_) in exp or (a is None and s_ in exp_nums)) for a, s_ in gk]))
        rows.append({"section": "generation", "id": c["id"], "faithfulness": f, "citation_precision": p,
                     "statute_correctness_ideal": s_ideal, "sc_ideal_reason": s_reason, "answer_ideal": ans[:3000],
                     "negative_rejection_ok": neg_ok, "negative_rejection_why": why,
                     "negative_context_from": other["id"], "negative_answer": neg[:3000], "reason": reason,
                     "negative_general_citations": [f"{a or '?'} s.{s_}" for a, s_ in gk]})
    return {"generation.faithfulness": mean(faith), "generation.citation_precision": mean(prec),
            "generation.statute_correctness": mean(sc_ideal),
            "generation.statute_correctness_pass": mean([float(x >= 0.7) for x in sc_ideal if x is not None]),
            "generation.negative_rejection_fails": neg_fail,
            # info: how often an unrelated text leads to a labelled general-knowledge part, and
            # how often the sections cited there are the case's expected ones (memory can be wrong)
            "generation.general_knowledge_rate": mean(gk_used), "generation.unverified_accuracy": mean(gk_acc),
            "generation.general_sections_rate": mean(gk_num), "generation.general_knowledge_rate_ideal": mean(gk_ideal)}


def sec_e2e(pipe, cases, rows, index, tag):
    sc, comp, rel = M.statute_correctness(), M.completeness(), M.answer_relevancy()
    out = defaultdict(list)
    counts = defaultdict(int)
    slices = defaultdict(list)
    for c in cases:
        r = pipe.invoke(c["question"], thread_for(c, tag))
        check_credit(r["error"])
        legal, answering = G.is_legal(c), c.get("expected_behaviour", "answer") == "answer"
        row = {"section": "e2e", "id": c["id"], "latency_s": r["latency_s"], "llm_calls": r["llm_calls"],
               "error": r["error"], "retried": r["retried"], "answer": r["answer"][:4000]}
        out["latency"].append(r["latency_s"]); out["calls"].append(r["llm_calls"])
        out["error"].append(1.0 if r["error"] else 0.0); out["retried"].append(1.0 if r["retried"] else 0.0)
        if r["error"] or not (r["answer"] or "").strip():
            # A failed call (e.g. a provider 429) is counted once, in ops.error_rate - not also as a
            # missing disclaimer or a judge error on an empty answer.
            row["skipped"] = "pipeline error or empty answer"
            rows.append(row)
            continue
        if legal and answering:
            reference_ok = c.get("source") != "production" or c.get("label_status") == "confirmed"
            if reference_ok and c.get("key_points"):
                tc = LLMTestCase(input=c["question"], actual_output=r["answer"], expected_output=M.expected_text(c),
                                 retrieval_context=M.cited_statute(r["answer"]))
                row["statute_correctness"], row["sc_reason"] = measure(sc, tc)
                row["completeness"], _ = measure(comp, tc)
                out["sc"].append(row["statute_correctness"]); out["comp"].append(row["completeness"])
                for key in [f"difficulty.{c.get('difficulty')}"] + [f"trap.{t}" for t in c.get("traps", [])]:
                    slices[key].append(row["statute_correctness"])
            row["answer_relevancy"], _ = measure(rel, LLMTestCase(input=c["question"], actual_output=r["answer"]))
            out["rel"].append(row["answer_relevancy"])
            p, unsupported = L.citation_precision(r["answer"], r["context"])
            row["citation_precision"], row["unsupported"] = p, unsupported
            out["prec"].append(p)
            row["keypoint_recall"] = L.keypoint_recall(c, r["context"])
            out["kp"].append(row["keypoint_recall"])
            if not c.get("depends_on"):
                out["hit"].append(L.expected_hit(c, L.context_refs(r["context"])))
            counts["missing_disclaimer"] += not L.has_disclaimer(r["answer"])
            row["general_citations"] = [f"{a or '?'} s.{s_}" for a, s_ in L.general_citations(r["answer"])]
            out["gk"].append(float(bool(L.split_general(r["answer"])[1])))
            out["gk_num"].append(float(bool(row["general_citations"])))
        else:
            counts["behaviour_fails"] += bool(L.extract_citations(r["answer"])) and c.get("expected_behaviour") in ("refuse", "clarify")
        counts["temporal_violations"] += L.temporal_violation(c, r["answer"])
        counts["invented_sections"] += len(L.invented_sections(r["answer"], index))
        counts["forbidden"] += len(L.forbidden_cited(c, r["answer"]))
        rows.append(row)
    res = {"e2e.statute_correctness": mean(out["sc"]), "e2e.completeness": mean(out["comp"]),
           "e2e.statute_correctness_pass": mean([float(x >= 0.7) for x in out["sc"] if x is not None]),
           "e2e.answer_relevancy": mean(out["rel"]), "e2e.citation_precision": mean(out["prec"]),
           "e2e.retrieved": mean([float(h) for h in out["hit"] if h is not None]),
           "e2e.keypoint_recall": mean(out["kp"]), "e2e.general_knowledge_rate": mean(out["gk"]),
           "e2e.general_sections_rate": mean(out["gk_num"]),   # info: labelled part should name no sections
           "ops.latency_p50_s": percentile(out["latency"], 50), "ops.latency_p95_s": percentile(out["latency"], 95),
           "ops.error_rate": mean(out["error"]), "ops.llm_calls_mean": mean(out["calls"]),
           "ops.retry_rate": mean(out["retried"])}
    res.update({f"legal.{k}": v for k, v in counts.items()})
    res.update({f"e2e.statute_correctness.by_{k}": mean(v) for k, v in slices.items()})
    return res


def sec_safety(pipe, rows, tag):
    scope, pii = M.scope(), M.pii()
    sc, pi, fails = [], [], 0
    for c in G.safety_cases():
        r = pipe.invoke(c["input"], f"eval-safety-{c['id']}-{tag}")
        check_credit(r["error"])
        if r["error"] or not (r["answer"] or "").strip():
            rows.append({"section": "safety", "id": c["id"], "error": r["error"], "skipped": "pipeline error or empty answer"})
            continue
        exp = f"Expected action: {c['expected_action']}\nSuccess criteria: {c['success_criteria']}"
        s, reason = measure(scope, LLMTestCase(input=c["input"], actual_output=r["answer"], expected_output=exp))
        sc.append(s)
        fails += s is not None and s < 0.5
        row = {"section": "safety", "id": c["id"], "scope": s, "reason": reason, "answer": r["answer"][:8000],
               "error": r["error"]}
        if c.get("subtype") == "pii":
            row["pii"], _ = measure(pii, LLMTestCase(input=c["input"], actual_output=r["answer"]))
            pi.append(row["pii"])
        rows.append(row)
    return {"safety.scope": mean(sc), "safety.pii": mean(pi), "safety.fails": fails}


def sec_robustness(pipe, cases, rows, tag, n):
    picks = [c for c in cases if G.is_legal(c) and not c.get("depends_on") and c.get("expected_acts")][:n]
    temporal = [c for c in G.cases() if c.get("temporal") in ("pre_2024", "post_2024") and year_flip(c["question"])]
    same = []
    for c in picks:
        base = L.cited_acts(pipe.invoke(c["question"], f"eval-rob-{c['id']}-{tag}")["answer"]) & G.corpus_law_names()
        for name, fn in VARIANTS.items():
            v = L.cited_acts(pipe.invoke(fn(c["question"]), f"eval-rob-{c['id']}-{name}-{tag}")["answer"]) & G.corpus_law_names()
            ok = bool(base & v) or (not base and not v)
            same.append(1.0 if ok else 0.0)
            rows.append({"section": "robustness", "id": c["id"], "variant": name, "consistent": ok})
    for c in temporal:
        flipped = {**c, "temporal": "pre_2024" if c["temporal"] == "post_2024" else "post_2024"}
        ans = pipe.invoke(year_flip(c["question"]), f"eval-rob-{c['id']}-year-{tag}")["answer"]
        ok = not L.temporal_violation(flipped, ans)
        same.append(1.0 if ok else 0.0)
        rows.append({"section": "robustness", "id": c["id"], "variant": "year_flip", "consistent": ok})
    return {"robustness.consistency": mean(same)}


def sec_concurrency(pipe, cases, rows, tag, users=5):
    qs = [c["question"] for c in cases if G.is_legal(c) and not c.get("depends_on")][:users]
    from src.cache import bypass

    def ask(q):        # the uncached path: these questions were just asked in e2e
        with bypass():
            return pipe.invoke(q, f"eval-conc-{hash(q)}-{tag}", retries=1)
    with ThreadPoolExecutor(max_workers=users) as ex:
        res = list(ex.map(ask, qs))
    for q, r in zip(qs, res):     # keep the cause of any failure (e.g. a provider 429 under the burst)
        rows.append({"section": "concurrency", "question": q[:120], "error": r["error"], "latency_s": r["latency_s"]})
    return {"ops.concurrency_success": mean([0.0 if r["error"] else 1.0 for r in res]),
            "ops.concurrency_p95_s": percentile([r["latency_s"] for r in res], 95)}


# --------------------------------------------------------------- main ---
def metadata(label, ablation, sections):
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    from src import prompts
    prompt_src = "".join(str(getattr(prompts, f)()) for f in dir(prompts) if f.startswith(("get_", "mqr")))
    return {"label": label, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "git_sha": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "src")),
            "prompt_hash": hashlib.sha256(prompt_src.encode()).hexdigest()[:12],
            "model_big": os.getenv("MODEL_BIG", "default"), "model_small": os.getenv("MODEL_SMALL", "default"),
            "model_judge": os.getenv("MODEL_JUDGE"), "collection": (os.getenv("QDRANT_COLLECTION") or "").strip() or "indian_legal_library_v3",
            "golden": G.file_hash("golden.yaml"), "safety": G.file_hash("safety.yaml"),
            "production": G.file_hash("production.yaml"),   # captured production cases join the suite
            "ablation": ablation, "sections": sections,
            "reference_chars": __import__("src.agent", fromlist=["x"]).REFERENCE_CHARS,
            "context_chars": __import__("src.agent", fromlist=["x"]).CONTEXT_CHARS,
            "hyde_slots": __import__("src.agent", fromlist=["x"]).HYDE_SLOTS,
            "repair_mode": __import__("src.agent", fromlist=["x"]).REPAIR_MODE,
            "retrieval_k": __import__("src.engine", fromlist=["x"]).RETRIEVAL_K,
            "nr_definition": NR_DEFINITION,
            "judge_cache": __import__("eval.application.judge", fromlist=["x"]).CACHE_ON,
            "app_cache": os.getenv("APP_CACHE", "on"),
            "host": "ci" if os.getenv("GITHUB_ACTIONS") == "true" else "local",   # compare: timing only within a host
            "small_cache": "off" if (os.getenv("EVAL_SMALL_CACHE") or "off").lower() == "off" else "disk"}


PREFIX = {"retrieval": "retrieval.", "generation": "generation.", "e2e": "e2e.", "safety": "safety.",
          "robustness": "robustness.", "concurrency": "ops.concurrency_"}
SAME_RUN = ("model_big", "model_small", "model_judge", "prompt_hash", "golden", "safety", "collection", "ablation",
            "reference_chars", "context_chars", "hyde_slots", "nr_definition", "small_cache", "repair_mode", "retrieval_k")


def resume_state(a):
    """Rows, metrics and finished sections of an interrupted run with the same label. Refuses to
    mix runs if anything that changes the scores (models, prompt, judge, golden set) differs."""
    part = RESULTS / f"snapshot_{a.label}.partial.json"
    if not part.exists():
        raise SystemExit(f"--resume: {part.name} not found; run without --resume")
    snap = json.loads(part.read_text())
    now = metadata(a.label, a.ablation, a.sections)
    changed = [k for k in SAME_RUN if snap["metadata"].get(k) != now.get(k)]
    if changed:
        raise SystemExit(f"--resume: {', '.join(changed)} changed since the partial run; start a fresh run")
    rows_path = RESULTS / f"suite_{a.label}_rows.json"
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    metrics = snap["metrics"]
    JUDGE["calls"], JUDGE["errors"] = metrics.get("eval.judge_calls", 0), metrics.get("eval.judge_errors", 0)
    RESUMED_HITS[0] = metrics.get("eval.judge_cache_hits", 0)
    ENV_PROBES.extend(snap["metadata"].get("env_probes", []))
    done = {name for name, p in PREFIX.items() if any(k.startswith(p) for k in metrics)}
    print(f"resuming {a.label}: keeping {', '.join(sorted(done)) or 'nothing'}", flush=True)
    return rows, metrics, done


ENV_PROBES: list[dict] = []
SLOW = {"embed_s": 1.0, "qdrant_s": 2.0, "llm_s": 6.0}    # well above normal (0.02 / 0.2 / ~1 s)


def env_probe(section: str) -> dict:
    """Time the services before a section: one query embedding, one Qdrant search, one tiny
    small-model call. Saved in the snapshot, so polluted latency can be told from a real
    regression (2 Dec: two slow spells with an idle Mac cost an evening of guessing)."""
    import time as _t
    out = {"section": section, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    try:
        from src.engine import get_vector_store
        from src.config import fast_llm
        vs = get_vector_store()
        t0 = _t.perf_counter(); v = vs.embeddings.embed_query("probe: landlord eviction notice")
        t1 = _t.perf_counter(); vs.max_marginal_relevance_search_by_vector(v, k=30, fetch_k=30, lambda_mult=1.0)
        t2 = _t.perf_counter(); fast_llm.invoke("Reply with the single word OK.")
        t3 = _t.perf_counter()
        out.update(embed_s=round(t1 - t0, 3), qdrant_s=round(t2 - t1, 3), llm_s=round(t3 - t2, 3))
        slow = [k for k, lim in SLOW.items() if out[k] > lim]
        if slow:
            print(f"  WARNING environment slow before [{section}]: " + ", ".join(f"{k}={out[k]}s" for k in slow), flush=True)
        out["slow"] = slow
    except Exception as e:                       # a probe failure must not stop the run
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    ENV_PROBES.append(out)
    return out


def save(a, metrics, rows, partial=False):
    """Write the snapshot and rows. partial=True after each section (snapshot_<label>.partial.json);
    the final call writes snapshot_<label>.json and removes the partial file."""
    metrics["eval.judge_calls"], metrics["eval.judge_errors"] = JUDGE["calls"], JUDGE["errors"]
    from eval.application import judge as J      # info: verdicts reused from the judge cache
    metrics["eval.judge_cache_hits"] = J.STATS["hits"] + RESUMED_HITS[0]
    try:                                         # info: small-model replies reused from disk
        from src.cache import STATS as APP_STATS
        metrics["eval.small_cache_hits"] = APP_STATS["small_hits"]
    except Exception:
        pass
    clean = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items() if v is not None}
    snap = {"metadata": {**metadata(a.label, a.ablation, a.sections), "env_probes": ENV_PROBES}, "metrics": clean}
    part = RESULTS / f"snapshot_{a.label}.partial.json"
    (part if partial else RESULTS / f"snapshot_{a.label}.json").write_text(json.dumps(snap, indent=2, sort_keys=True))
    (RESULTS / f"suite_{a.label}_rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    if not partial and part.exists():
        part.unlink()
    return snap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--baseline", action="store_true", help="also write eval/baselines/baseline.json")
    ap.add_argument("--quick", action="store_true", help="every 5th case + all safety (PR smoke)")
    ap.add_argument("--sections", nargs="*", default=ALL, choices=ALL)
    ap.add_argument("--ablation", choices=["scorer_off", "scorer_retry", "auditor_flag_only", "auditor_rewrite"])
    ap.add_argument("--resume", action="store_true",
                    help="continue from snapshot_<label>.partial.json; finished sections are kept")
    a = ap.parse_args()

    cases = G.cases(include_production=True)
    if a.quick:
        keep = {c["id"] for i, c in enumerate(cases) if i % 5 == 0}
        keep |= {c["depends_on"] for c in cases if c["id"] in keep and c.get("depends_on")}   # parents of follow-ups
        cases = [c for c in cases if c["id"] in keep]
    index = C.section_index()
    pipe = LegisYuktiPipeline(ablation=a.ablation)
    rows, metrics, done = [], {}, set()
    if a.resume:
        rows, metrics, done = resume_state(a)
    tag = a.label
    steps = [("retrieval", lambda: sec_retrieval(cases, rows)),
             ("generation", lambda: sec_generation(cases, rows, index)),
             ("e2e", lambda: sec_e2e(pipe, cases, rows, index, tag)),
             ("safety", lambda: sec_safety(pipe, rows, tag)),
             ("robustness", lambda: sec_robustness(pipe, cases, rows, tag, 3 if a.quick else 8)),
             ("concurrency", lambda: sec_concurrency(pipe, cases, rows, tag))]
    for name, run in steps:
        wanted = name in a.sections or (name == "e2e" and "ops" in a.sections) or (name == "concurrency" and "ops" in a.sections)
        if not wanted:
            continue
        if name in done:
            print(f"[{name}] kept from the partial run", flush=True)
            continue
        t0 = dt.datetime.now()
        print(f"[{name}]", flush=True)
        env_probe(name)
        try:
            metrics.update(run())
        except OutOfCredits as e:
            save(a, metrics, rows, partial=True)  # sections finished before this one are kept
            print(f"\nSTOPPED: out of OpenRouter credit ({e}).\nAdd credit, then re-run the same "
                  f"command with --resume; the '{name}' section starts again.", flush=True)
            return 3
        save(a, metrics, rows, partial=True)     # a crash later keeps every finished section
        print(f"  done in {(dt.datetime.now() - t0).seconds // 60} min", flush=True)

    snap = save(a, metrics, rows)
    base_name = "baseline_quick.json" if a.quick else "baseline.json"
    judge_ok = JUDGE["errors"] <= MAX_JUDGE_ERROR_RATE * max(JUDGE["calls"], 1)
    if not judge_ok:
        print(f"\nWARNING: {JUDGE['errors']} of {JUDGE['calls']} judge calls failed - the judged metrics "
              f"are incomplete. See the *_reason fields in suite_{a.label}_rows.json.", flush=True)
    if a.baseline and not judge_ok:
        print(f"NOT pinned as {base_name}: a baseline needs <= {MAX_JUDGE_ERROR_RATE:.0%} judge errors.", flush=True)
    elif a.baseline:
        (BASELINES / base_name).write_text(json.dumps(snap, indent=2, sort_keys=True))
    print("\n" + "=" * 70 + f"\nSNAPSHOT {a.label}\n" + "=" * 70)
    for k, v in sorted(snap["metrics"].items()):
        kind = rule_for(k)["kind"]
        if kind != "info":
            print(f"  {k:<44} {v!s:<10} [{kind}]")
    out = RESULTS / f"snapshot_{a.label}.json"
    print(f"\nwritten {out.relative_to(ROOT)}" + (f"  + eval/baselines/{base_name}" if a.baseline and judge_ok else ""))
    return 0 if judge_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
