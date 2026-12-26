"""
Stage 1 - retrieval only, no LLM calls (free, no rate limits). Where does an expected
section get lost between the index and the answer prompt?

    python -m eval.core.check_retrieval                         # oracle Act filter + global
    python -m eval.core.check_retrieval --core core-baseline    # also the router's real filter
    python -m eval.core.check_retrieval --mq                    # + app_mq: with the app's LLM query rewriting
    python -m eval.core.check_retrieval --only isa-probate --show   # print what each variant retrieved
    python -m eval.core.check_retrieval --split dev --hyde          # + HyDE variants (small model)
    python -m eval.core.check_retrieval --split dev --hyde --hyde-acts   # HyDE limited to the library's Acts
    python -m eval.core.check_retrieval --split dev --rerankers     # reranker comparison (+HyDE pools), CPU timing
    QDRANT_COLLECTION=indian_legal_library_v2 python -m eval.core.check_retrieval   # new index

The question goes straight to the retriever (the app's multi-query expansion is an LLM
call, so it is left out). Variants:

  app_mq       (--mq) exactly what the app runs: the small model rewrites the question into
               several legal queries (MultiQueryRetriever), then the same rerank/selection.
               One small-model call per case and filter mode.
  app          the app's own code: src.engine.get_retriever(multi_query=False) +
               src.agent.select_references (dense top-30 -> rerank -> top 10)
  dense10      dense top-10 without the reranker: does the reranker earn its place?
  pool30       dense top-30 before reranking: the ceiling for "app"
  hybrid30     dense + BM25 fused (Qdrant RRF), top-30
  hybrid_rr10  hybrid30 -> rerank -> top 10: the alternative to "app"
  per_act_rr10 router mode only: hybrid top-15 PER Act, merged, reranked
  hyde_pool30  (--hyde) dense top-30 for a HYPOTHETICAL statute passage the small model writes
               for the question (HyDE), embedded as a passage: does statute-style wording land
               near the right sections when the user's words don't? (the ceiling)
  app_hyde     (--hyde) what the app would run: the question's dense top-30 + the passage's
               top-30, reranked against the question -> select_references (top 10)
  app_hyde_slots (--hyde) the app's own top-7 unchanged + up to 3 HyDE-only chunks (best by
               similarity to the passage). Can't lose what the app ranks 1-7: on the test split
               the merged-pool rerank (app_hyde) pushed TPA s.52 out of the top 10.
  --rerankers  the question's dense top-30 (q_*) and question + HyDE top-30s (h_*), each
               ranked by: minilm (FlashRank ms-marco-MiniLM-L-12, the app's), t5 (FlashRank
               rank-T5-flan), bge (BAAI/bge-reranker-base cross-encoder), and h_rrf (reciprocal
               rank fusion of the two dense rankings, no reranker). Top 10 -> select_references.
               Reranking time per question is recorded on CPU (the HF Space has no GPU).
  hyde_dense10 (--hyde) the passage's top 10, no reranker (pure HyDE retrieval, 10 refs like the app)
  hyde_rr10    (--hyde) the passage's top 30 reranked against the question, without the question's
               own pool: does merging in the question's candidates help or dilute?
  app_hyde_rq  (--hyde) the same pool, reranked against question + passage: the cross-encoder
               scored the statute text against the user's casual wording and dropped sections
               HyDE had found (6-7 dev cases), so it also gets the statute-style reformulation

Filter modes: oracle = the case's expected Acts (isolates retrieval from routing),
global = no filter, router = the filter the app actually chose in a core run.

Also records the reranker's top score per case, so a score floor for out-of-scope
questions (MIN_RERANK_SCORE) can be set from data rather than guessed.
Writes eval/results/retrieval_check.json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

from qdrant_client import models

from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS
from eval.common.pipeline import retry_transient

CIVIL = ["marriage", "civil", "contract", "property", "it act", "succession", "wage",
         "technology", "cyber", "ndps", "constitution", "cpc"]


def _filter(acts):
    if not acts:
        return None
    match = models.MatchAny(any=list(acts)) if len(acts) > 1 else models.MatchValue(value=acts[0])
    return models.Filter(must=[models.FieldCondition(key="metadata.law_name", match=match)])


def _ctx(docs, cut: int | None = None) -> str:
    out = []
    for d in docs:
        law = (d.metadata.get("law_name") or "UNKNOWN").upper()
        text = d.page_content[:cut] if cut else d.page_content
        out.append(f"--- VERIFIED REFERENCE: {law} (Section {d.metadata.get('section', 'N/A')}) ---\n{text}")
    return "\n\n".join(out)


def _threshold(docs, filtered: bool):
    """The app's score cut-off (agent.retrieve_legal_context)."""
    kept = []
    for d in docs:
        law = (d.metadata.get("law_name") or "").lower()
        if not filtered:
            t = 0.08
        else:
            t = 0.12 if any(x in law for x in CIVIL) else 0.22
        if d.metadata.get("relevance_score", 0.0) >= t:
            kept.append(d)
    if len(kept) < 3 and not filtered:              # the app force-adds the top 3
        kept += [d for d in docs[:3] if d not in kept]
    return kept


class Retriever:
    def __init__(self):
        from src.engine import get_reranker, get_vector_store
        from langchain_qdrant import RetrievalMode
        self.vs = get_vector_store()
        self.rr = get_reranker()
        self.mode = RetrievalMode

    def mmr(self, q, f, k=10, fetch=30, lam=0.7):
        return self.vs.max_marginal_relevance_search(q, k=k, fetch_k=fetch, lambda_mult=lam, filter=f)

    def dense(self, q, f, k=30):
        return self.vs.max_marginal_relevance_search(q, k=k, fetch_k=k, lambda_mult=1.0, filter=f)

    def hybrid(self, q, f, k=30):
        return self.vs.similarity_search(q, k=k, filter=f)     # store is RetrievalMode.HYBRID (RRF)

    def rerank(self, docs, q):
        uniq, seen = [], set()
        for d in docs:
            key = d.page_content[:200]
            if key not in seen:
                seen.add(key)
                uniq.append(d)
        return list(self.rr.compress_documents(uniq, q)) if uniq else []


from src.prompts import get_hyde_prompt
HYDE_PROMPT = get_hyde_prompt()        # the app's own prompt (src/prompts.py), so eval measures the app
# v2 (--hyde-acts): in v1 the model wrote passages of Acts the library doesn't have ("Delhi Rent
# Control Act" for an eviction question, Consumer Protection wording for an unpaid advance), so the
# passage landed near the wrong statute. v2 lists the library's Acts and asks for one of them.
HYDE_ACTS_PROMPT = (
    "You help search a library of these Indian statutes only:\n{acts}\n\n"
    "Pick the Act from this list that governs the question below and write the passage of that Act "
    "that would answer it, as it would read in the Act itself: name the Act, use formal statutory "
    "wording (for example 'Where ...', 'shall be punished with ...', 'may be terminated by ... "
    "notice'), 60 to 120 words. Do not include section numbers. Reply with the passage only.\n\n"
    "Question: {question}")
HYDE_ACTS = False
_HYDE: dict[str, str] = {}


def hyde_passage(question: str) -> str:
    """One small-model call per question, reused across filter modes."""
    if question not in _HYDE:
        from src.config import fast_llm
        if HYDE_ACTS:
            acts = "\n".join(f"- {a.title()}" for a in sorted(G.corpus_law_names()))
            prompt = HYDE_ACTS_PROMPT.format(acts=acts, question=question)
        else:
            prompt = HYDE_PROMPT.format(question=question)
        _HYDE[question] = retry_transient(fast_llm.invoke, prompt).content.strip()
    return _HYDE[question]


TIMES: dict[str, list[float]] = defaultdict(list)     # reranker -> seconds per call (CPU)
_RANKERS: dict = {}


def _dedupe(docs):
    uniq, seen = [], set()
    for d in docs:
        key = d.page_content[:200]
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def rank_with(name: str, docs, query: str, top_n: int = 10):
    """Top-n docs by one reranker, with metadata relevance_score set (select_references reads it)."""
    import copy
    docs = _dedupe(docs)
    if not docs:
        return []
    t0 = time.perf_counter()
    if name in ("minilm", "t5"):
        if name not in _RANKERS:
            from langchain_community.document_compressors import FlashrankRerank
            _RANKERS[name] = FlashrankRerank(model={"minilm": "ms-marco-MiniLM-L-12-v2", "t5": "rank-T5-flan"}[name],
                                             top_n=top_n)
        out = list(_RANKERS[name].compress_documents(docs, query))
    elif name == "bge":
        if name not in _RANKERS:
            from sentence_transformers import CrossEncoder
            _RANKERS[name] = CrossEncoder("BAAI/bge-reranker-base", device="cpu", max_length=512)
        scores = _RANKERS[name].predict([(query, d.page_content) for d in docs], batch_size=16)
        order = sorted(range(len(docs)), key=lambda i: -float(scores[i]))[:top_n]
        out = []
        for i in order:
            d = copy.copy(docs[i]); d.metadata = {**docs[i].metadata, "relevance_score": float(scores[i])}
            out.append(d)
    else:
        raise ValueError(name)
    TIMES[name].append(time.perf_counter() - t0)
    return out


def rrf(*rankings, k: int = 60, top_n: int = 10):
    """Reciprocal rank fusion of dense rankings, no reranker."""
    import copy
    score, keep = defaultdict(float), {}
    for ranking in rankings:
        for r, d in enumerate(ranking):
            key = d.page_content[:200]
            score[key] += 1.0 / (k + r + 1)
            keep.setdefault(key, d)
    out = []
    for key in sorted(score, key=lambda x: -score[x])[:top_n]:
        d = copy.copy(keep[key]); d.metadata = {**keep[key].metadata, "relevance_score": score[key]}
        out.append(d)
    return out


def run_variants(R: Retriever, question: str, acts: list[str] | None, router: bool,
                 mq: bool = False, hyde: bool = False, rerankers: bool = False) -> tuple[dict, float | None]:
    from src.agent import select_references
    from src.engine import get_retriever
    f = _filter(acts)
    flt = (acts if len(acts) > 1 else acts[0]) if acts else None
    out: dict[str, str] = {}
    docs = list(get_retriever(None, law_name_filter=flt, multi_query=False).invoke(question))
    top = max((float(d.metadata.get("relevance_score", 0.0)) for d in docs), default=None)
    out["app"] = "\n\n".join(select_references(docs))
    if mq:
        from src.config import fast_llm
        mq_docs = list(get_retriever(fast_llm, law_name_filter=flt, multi_query=True).invoke(question))
        out["app_mq"] = "\n\n".join(select_references(mq_docs))
    pool = R.dense(question, f)
    out["pool30"] = _ctx(pool)
    out["dense10"] = _ctx(pool[:10], cut=700)          # same as app, minus the reranker
    if hyde:
        # stored chunks begin with "passage: ", so the hypothetical passage is embedded the same way
        vec = R.vs.embeddings.embed_documents(["passage: " + hyde_passage(question)])[0]
        hp = R.vs.max_marginal_relevance_search_by_vector(vec, k=30, fetch_k=30, lambda_mult=1.0, filter=f)
        out["hyde_pool30"] = _ctx(hp)
        out["hyde_dense10"] = "\n\n".join(select_references(hp[:10]))       # pure HyDE retrieval, 10 refs
        out["hyde_rr10"] = "\n\n".join(select_references(R.rerank(hp, question)))   # HyDE pool only, reranked
        out["app_hyde"] = "\n\n".join(select_references(R.rerank(pool + hp, question)))
        keep = docs[:7]
        seen = {d.page_content[:200] for d in keep}
        extra = [d for d in hp if d.page_content[:200] not in seen][:3]
        out["app_hyde_slots"] = "\n\n".join(select_references(keep + extra))
        out["app_hyde_rq"] = "\n\n".join(select_references(R.rerank(pool + hp, question + "\n" + hyde_passage(question))))
        if rerankers:
            for name in ("minilm", "t5", "bge"):
                out[f"q_{name}"] = "\n\n".join(select_references(rank_with(name, pool, question)))
                out[f"h_{name}"] = "\n\n".join(select_references(rank_with(name, pool + hp, question)))
            out["h_rrf"] = "\n\n".join(select_references(rrf(pool, hp)))
    h = R.hybrid(question, f)
    out["hybrid30"] = _ctx(h)
    out["hybrid_rr10"] = _ctx(R.rerank(h, question))
    if router and acts and len(acts) > 1:
        pool = [d for a in acts for d in R.hybrid(question, _filter([a]), k=15)]
        out["per_act_rr10"] = _ctx(R.rerank(pool, question))
    elif router:
        out["per_act_rr10"] = out["hybrid_rr10"]
    return out, top


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", help="core run label: adds the 'router' filter mode")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--split", choices=["dev", "test"], help="tune on dev, confirm on test")
    ap.add_argument("--mq", action="store_true", help="add app_mq (LLM query rewriting, uses the small model)")
    ap.add_argument("--show", action="store_true", help="print the sections each variant retrieved")
    ap.add_argument("--hyde", action="store_true", help="add HyDE variants (hypothetical statute passage, small model)")
    ap.add_argument("--hyde-acts", action="store_true", help="HyDE v2: the prompt lists the library's Acts")
    ap.add_argument("--rerankers", action="store_true", help="compare rerankers on question and HyDE pools (implies --hyde)")
    a = ap.parse_args()
    global HYDE_ACTS
    HYDE_ACTS = a.hyde_acts
    a.hyde = a.hyde or a.hyde_acts or a.rerankers

    cases = [c for c in G.cases(split=a.split) if (G.is_legal(c) or c.get("expected_behaviour") == "refuse")
             and not c.get("depends_on")]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    router_filter = {}
    if a.core:
        rows = json.loads((RESULTS / f"core_{a.core}.json").read_text(encoding="utf-8"))["rows"]
        for r in rows:
            if r.get("completed"):
                f = r.get("law_filter")
                f = f if isinstance(f, list) else ([f] if f else [])
                router_filter[r["id"]] = [] if len(f) > 2 else f       # app goes global for >2 Acts

    R = retry_transient(Retriever)
    results, t0 = [], time.time()
    for i, c in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {c['id']}", flush=True)
        modes = {"oracle": (c.get("expected_acts") or [], False), "global": ([], False)}
        if c["id"] in router_filter:
            modes["router"] = (router_filter[c["id"]], True)
        row = {"id": c["id"], "behaviour": c.get("expected_behaviour", "answer"),
               "expected": c.get("expected_sections") or {}}
        for mode, (acts, is_router) in modes.items():
            ctxs, top = retry_transient(run_variants, R, c["question"], acts or None, is_router, a.mq, a.hyde, a.rerankers)
            row[mode] = {"_top_score": top}
            for v, ctx in ctxs.items():
                refs = L.context_refs(ctx)
                row[mode][v] = {"hit": L.expected_hit(c, refs), "recall": L.expected_recall(c, refs)}
                if a.show:
                    got = sorted({f"{act.split()[-2] if len(act.split()) > 2 else act} {sec}" for act, sec in refs})
                    print(f"   {mode:<7}{v:<13}{'HIT ' if row[mode][v]['hit'] else 'miss'} {', '.join(got)[:150]}")
            row[mode]["_filter"] = acts
        if a.hyde:
            row["_hyde_passage"] = hyde_passage(c["question"])
        results.append(row)

    # ---- summary: hit rate per mode x variant
    table = defaultdict(lambda: defaultdict(list))
    for r in results:
        for mode in ("oracle", "global", "router"):
            for v, m in (r.get(mode) or {}).items():
                if v.startswith("_") or m is None or m["hit"] is None:
                    continue
                table[mode][v].append((m["hit"], m["recall"] or 0.0))
    summary = {mode: {v: {"n": len(x), "hit": round(sum(h for h, _ in x) / len(x), 3),
                          "recall": round(sum(rc for _, rc in x) / len(x), 3)}
                      for v, x in vs.items()} for mode, vs in table.items()}

    print("\n" + "=" * 72 + "\nRETRIEVAL ONLY (no LLM)  hit = any expected section in context\n" + "=" * 72)
    variants = ["app_mq", "app", "app_hyde", "app_hyde_slots", "hyde_dense10", "hyde_rr10", "app_hyde_rq", "q_minilm", "q_t5", "q_bge",
                "h_minilm", "h_t5", "h_bge", "h_rrf", "dense10", "pool30", "hyde_pool30", "hybrid30", "hybrid_rr10", "per_act_rr10"]
    modes = [m for m in ("oracle", "router", "global") if m in summary]
    print(f"  {'variant':<15}" + "".join(f"{m + ' hit/recall':>22}" for m in modes))
    for v in variants:
        cells = []
        for m in modes:
            s = summary[m].get(v)
            cells.append(f"{s['hit']:>11.2f} / {s['recall']:.2f}  " if s else f"{'-':>22}")
        print(f"  {v:<15}" + "".join(cells))
    n = next(iter(summary.get("oracle", {}).values()), {}).get("n")
    print(f"\n  {n} cases with expected sections; {time.time() - t0:.0f}s")
    lost = [r["id"] for r in results if r["oracle"]["pool30"]["hit"] is False]
    print(f"  not in the oracle top-30 ({len(lost)}): {', '.join(lost) or '-'}")
    dropped = [r["id"] for r in results if r["oracle"]["pool30"]["hit"] and r["oracle"]["app"]["hit"] is False]
    print(f"  in the top-30 but dropped by the reranker ({len(dropped)}): {', '.join(dropped) or '-'}")

    # score floor calibration: global-mode top reranker score, answerable vs out-of-scope
    def tops(kind):
        return sorted(round(r["global"]["_top_score"], 3) for r in results
                      if (r["behaviour"] == "refuse") == (kind == "refuse") and r["global"]["_top_score"] is not None)
    ans, ref = tops("answer"), tops("refuse")
    print(f"\n  reranker top score (global) - answerable  n={len(ans)}: min {ans[0] if ans else '-'}, "
          f"p10 {ans[len(ans)//10] if ans else '-'}, median {ans[len(ans)//2] if ans else '-'}")
    print(f"                              out-of-scope n={len(ref)}: {ref}")

    name = f"retrieval_check_{a.split}" if a.split else "retrieval_check"
    out = RESULTS / (name + ("_rerank" if a.rerankers else "_hyde_acts" if a.hyde_acts else "_hyde" if a.hyde else "") + ".json")   # keep saved checks
    timing = {k: {"calls": len(v), "mean_s": round(sum(v) / len(v), 3), "p95_s": round(sorted(v)[int(0.95 * (len(v) - 1))], 3)}
              for k, v in TIMES.items() if v}
    if timing:
        print("\n  reranking time per call (CPU): " + ", ".join(f"{k} mean {t['mean_s']}s p95 {t['p95_s']}s" for k, t in timing.items()))
    out.write_text(json.dumps({"summary": summary, "cases": results, "rerank_timing": timing},
                              indent=1, ensure_ascii=False, default=float))
    print(f"\nwritten {out.relative_to(RESULTS.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
