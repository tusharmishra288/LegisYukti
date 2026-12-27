"""
Reranking cost vs quality, on a CPU the size of the Hugging Face Space (eval experiment 9).

Production traces showed 13-24 s of retrieval per answer on the Space's free CPU (2 vCPU),
almost all of it FlashRank reranking: the app reranks the UNION of 3 searches (the question +
2 rewrites, top 30 each, so up to ~90 chunks), all in one batch padded to 512 tokens. Cost grows
with pool size x token length, so this measures smaller pools (top k per search) and a shorter
reranker input, against the same quality checks the suite uses.

    uv run python -m eval.core.check_rerank                      # 6 variants, dev + test, 2 threads
    uv run python -m eval.core.check_rerank --variants 30:512 20:256 --modes global

Everything except the variant is the app's own path: the same rewrites and HyDE passages (from
the eval small-model cache), Act filter, HyDE slots and select_references. Only reranking is
timed, with ONNX Runtime limited to --threads CPU threads. -> eval/results/rerank_check.json

Decision rule (fixed before looking): the fastest variant that loses no test question and is
net >= 0 on dev (hit, app path with HyDE slots), with key-point recall within 0.02 of the
current setting; then a full suite run before it ships.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS, ROOT

BASE = (30, 512)   # the app before this experiment: top 30 per search, reranker input up to 512 tokens


def ranker(max_length: int, threads: int):
    """FlashRank's MiniLM-L-12 (the app's model) with its ONNX session limited to `threads`."""
    import onnxruntime as ort
    from flashrank import Ranker
    from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
    r = Ranker(model_name="ms-marco-MiniLM-L-12-v2", max_length=max_length)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    r.session = ort.InferenceSession(r.session._model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    return FlashrankRerank(client=r, model="ms-marco-MiniLM-L-12-v2", top_n=10)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["30:512", "20:512", "15:512", "30:256", "20:256", "15:256"],
                    help="k:max_length pairs (top k per search, reranker token limit)")
    ap.add_argument("--modes", nargs="*", default=["oracle", "global"], choices=["oracle", "global"])
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for reranking (HF free Space: 2 vCPU)")
    a = ap.parse_args()
    variants = [tuple(int(x) for x in v.split(":")) for v in a.variants]
    if BASE not in variants:
        variants.insert(0, BASE)

    from src.agent import add_hyde_slots, hyde_passage, select_references
    from src.config import fast_llm
    from src.engine import get_retriever

    cases = [c for s in ("dev", "test") for c in G.cases(split=s)
             if G.is_legal(c) and not c.get("depends_on") and c.get("expected_sections")]
    print(f"{len(cases)} questions x {len(a.modes)} modes x {len(variants)} variants, reranking on {a.threads} threads")
    rankers = {L_: ranker(L_, a.threads) for L_ in sorted({m for _, m in variants})}
    rows, times, pools = [], {v: [] for v in variants}, {v: [] for v in variants}
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        q = c["question"]
        passage = hyde_passage(q)                      # cached: same text as the suite
        row = {"id": c["id"], "split": c.get("split", "dev")}
        for mode in a.modes:
            acts = (c.get("expected_acts") or []) if mode == "oracle" else []
            flt = (acts if len(acts) > 1 else acts[0]) if acts else None
            pool_by_k = {}
            for k in sorted({k for k, _ in variants}):
                r = get_retriever(fast_llm, law_name_filter=flt)          # the app's MultiQuery retriever
                r.base_retriever.retriever.search_kwargs.update(k=k, fetch_k=k)
                pool_by_k[k] = list(r.base_retriever.invoke(q))           # the union, before reranking
            for k, max_len in variants:
                pool = pool_by_k[k]
                s = time.perf_counter()
                ranked = list(rankers[max_len].compress_documents(pool, q)) if pool else []
                times[(k, max_len)].append(time.perf_counter() - s)
                pools[(k, max_len)].append(len(pool))
                docs = add_hyde_slots(ranked, passage, flt)
                ctx = "\n\n".join(select_references(docs))
                refs = L.context_refs(ctx)
                row.setdefault(mode, {})[f"{k}:{max_len}"] = {
                    "hit": L.expected_hit(c, refs), "recall": L.expected_recall(c, refs),
                    "keypoint": L.keypoint_recall(c, ctx)}
        rows.append(row)
        print(f"[{i}/{len(cases)}] {c['id']}  ({time.time() - t0:.0f}s)", flush=True)

    def agg(mode, v, key, split=None):
        xs = [r[mode][v][key] for r in rows if (split is None or r["split"] == split) and r[mode][v][key] is not None]
        return sum(float(x) for x in xs) / len(xs) if xs else None

    base = f"{BASE[0]}:{BASE[1]}"
    summary = {}
    print("\n" + "=" * 100)
    print(f"{'variant':<9}{'pool':>6}{'rerank p50':>12}{'p95':>8}" + "".join(f"{m + ' dev hit/kp':>22}{m + ' test hit':>14}" for m in a.modes)
          + f"{'dev +/- vs ' + base:>22}{'test lost':>11}")
    for k, max_len in variants:
        v = f"{k}:{max_len}"
        ts = sorted(times[(k, max_len)])
        p50, p95 = statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]
        cells, won, lost, tlost = "", [], [], []
        for m in a.modes:
            cells += f"{agg(m, v, 'hit', 'dev'):>14.3f}/{agg(m, v, 'keypoint', 'dev'):.3f}{agg(m, v, 'hit', 'test'):>14.3f}"
            for r in rows:
                b, n = r[m][base]["hit"], r[m][v]["hit"]
                if b is None or n is None or b == n:
                    continue
                (tlost if r["split"] == "test" and b and not n else lost if b and not n else won).append(f"{r['id']}@{m}")
        summary[v] = {"pool_mean": round(statistics.mean(pools[(k, max_len)]), 1), "rerank_p50_s": round(p50, 2),
                      "rerank_p95_s": round(p95, 2), "dev_won": won, "dev_lost": lost, "test_lost": tlost,
                      **{f"{m}_{s}_{key}": round(agg(m, v, key, s), 3) for m in a.modes for s in ("dev", "test")
                         for key in ("hit", "recall", "keypoint")}}
        print(f"{v:<9}{summary[v]['pool_mean']:>6}{p50:>11.2f}s{p95:>7.2f}s{cells}{f'+{len(won)} / -{len(lost)}':>22}{len(tlost):>11}")
    out = RESULTS / "rerank_check.json"
    out.write_text(json.dumps({"threads": a.threads, "modes": a.modes, "summary": summary, "rows": rows}, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
