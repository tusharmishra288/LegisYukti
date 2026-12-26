"""
Embedding models compared offline, without re-indexing Qdrant (README › Evaluation).

The chunk texts are read once from the live collection; each candidate model embeds them on
this machine (cached in eval/.cache/, gitignored) and the retrieval check runs against an
in-memory index: exact cosine search, the same Act filter, top 30 -> the app's FlashRank
reranker -> select_references (10 references), and the app's HyDE slots (its top 7 + up to 3
chunks nearest the HyDE passage). The current model (e5-small-v2) runs the same way as the
control, and once through the real Qdrant retriever, to show exact search ~= Qdrant's.

    uv run python -m eval.core.check_embeddings                      # all candidates, dev + test
    uv run python -m eval.core.check_embeddings --models e5-small e5-base

HyDE passages come from the eval's small-model cache (the same texts the suite uses), so the
comparison changes nothing but the embedding model. Writes eval/results/embedding_check.json.
Decision rule (item 10): re-index only if a candidate gains >= 3 dev questions net (hit or
section recall), loses none on test, and keeps CPU query time acceptable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS, ROOT

MODELS = {   # name: (hub id, query prefix, document prefix)
    "e5-small": ("intfloat/e5-small-v2", "query: ", "passage: "),
    "e5-base": ("intfloat/e5-base-v2", "query: ", "passage: "),
    "bge-base": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "bge-m3": ("BAAI/bge-m3", "", ""),
}
CACHE = ROOT / "eval" / ".cache"


def body(text: str) -> str:
    """Stored chunks carry e5's 'passage: ' prefix; each model gets its own."""
    return text[len("passage: "):] if text.startswith("passage: ") else text


def load_model(hub: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(hub, device=device)


def embed_chunks(name: str, texts: list[str], device: str) -> np.ndarray:
    hub, _, dprefix = MODELS[name]
    key = hashlib.sha256(("\n".join(texts) + C.COLLECTION).encode()).hexdigest()[:12]
    path = CACHE / f"emb_{name}_{key}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    model = load_model(hub, device)
    t0 = time.time()
    vecs = model.encode([dprefix + body(t) for t in texts], batch_size=32, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True)
    print(f"  {name}: embedded {len(texts)} chunks in {time.time() - t0:.0f}s ({device})", flush=True)
    np.save(path, vecs.astype(np.float16))
    return vecs.astype(np.float32)


def cpu_query_ms(name: str, questions: list[str]) -> float:
    """Query embedding time on CPU (the HF Space has no GPU), one question at a time."""
    hub, qprefix, _ = MODELS[name]
    model = load_model(hub, "cpu")
    model.encode([qprefix + questions[0]], normalize_embeddings=True)      # warm-up
    t0 = time.perf_counter()
    for q in questions[:20]:
        model.encode([qprefix + q], normalize_embeddings=True)
    return round(1000 * (time.perf_counter() - t0) / min(20, len(questions)), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    from langchain_core.documents import Document
    from src.agent import HYDE_SLOTS, MAX_REFERENCES, hyde_passage, select_references
    from src.config import DEVICE
    from src.engine import get_reranker, get_retriever

    chunks = C.chunks()
    texts = [c["text"] for c in chunks]
    laws = np.array([c["law_name"] for c in chunks])
    docs = [Document(page_content=c["text"], metadata={"law_name": c["law_name"], "section": c["section"]})
            for c in chunks]
    rr = get_reranker()
    splits = {s: [c for c in G.cases(split=s) if G.is_legal(c) and not c.get("depends_on")
                  and c.get("expected_sections")] for s in ("dev", "test")}
    questions = [c["question"] for s in splits.values() for c in s]
    print(f"{len(chunks)} chunks from {C.COLLECTION}; {len(splits['dev'])} dev + {len(splits['test'])} test questions")
    passages = {q: hyde_passage(q) for q in questions}      # eval small-model cache: same texts as the suite

    def score(case, ctx):
        refs = L.context_refs(ctx)
        return {"hit": L.expected_hit(case, refs), "recall": L.expected_recall(case, refs),
                "keypoint": L.keypoint_recall(case, ctx)}

    def raw_ctx(pool):
        return "\n\n".join(f"--- VERIFIED REFERENCE: {d.metadata['law_name'].upper()} "
                           f"(Section {d.metadata['section']}) ---\n{d.page_content}" for d in pool)

    def top(vecs, qvec, mask, k=30):
        sims = vecs @ qvec
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return [docs[i] for i in idx[np.argsort(-sims[idx])] if np.isfinite(sims[i])]

    results = {}
    for name in a.models:
        hub, qprefix, dprefix = MODELS[name]
        print(f"\n== {name} ({hub})", flush=True)
        vecs = embed_chunks(name, texts, DEVICE)
        model = load_model(hub, DEVICE)
        rows = []
        for split, cases in splits.items():
            for c in cases:
                q = c["question"]
                qv = model.encode([qprefix + q], normalize_embeddings=True)[0]
                hv = model.encode([dprefix + passages[q]], normalize_embeddings=True)[0]
                row = {"id": c["id"], "split": split}
                for mode, acts in (("oracle", c.get("expected_acts") or []), ("global", [])):
                    mask = np.isin(laws, acts) if acts else None
                    pool = top(vecs, qv, mask)
                    ranked = list(rr.compress_documents(pool, q)) if pool else []
                    keep = ranked[:MAX_REFERENCES - HYDE_SLOTS]
                    seen = {d.page_content[:200] for d in keep}
                    extra = [d for d in top(vecs, hv, mask) if d.page_content[:200] not in seen][:HYDE_SLOTS]
                    row[mode] = {"pool30": score(c, raw_ctx(pool)),          # the ceiling: all 30, uncut
                                 "app": score(c, "\n\n".join(select_references(ranked))),
                                 "app_hyde_slots": score(c, "\n\n".join(select_references(keep + extra)))}
                    if name == "e5-small":           # the real Qdrant path, same model: exact search vs Qdrant
                        flt = (acts if len(acts) > 1 else acts[0]) if acts else None
                        real = list(get_retriever(None, law_name_filter=flt, multi_query=False).invoke(q))
                        row[mode]["qdrant_app"] = score(c, "\n\n".join(select_references(real)))
                rows.append(row)
        try:
            ms = cpu_query_ms(name, questions)
        except Exception as exc:
            ms = None
            print(f"  CPU timing skipped: {exc}")
        results[name] = {"hub": hub, "dim": int(vecs.shape[1]), "index_mb": round(vecs.shape[0] * vecs.shape[1] * 4 / 1e6, 1),
                         "cpu_query_ms": ms, "rows": rows}

    # ---- summary
    def agg(rows, split, mode, variant, key):
        xs = [r[mode][variant][key] for r in rows if r["split"] == split and variant in r[mode]
              and r[mode][variant][key] is not None]
        return (sum(float(x) for x in xs) / len(xs)) if xs else None

    print("\n" + "=" * 96)
    print(f"{'model':<10}{'split':<6}{'mode':<8}" + "".join(f"{v + ' hit/rec/kp':>26}" for v in ("app", "app_hyde_slots", "pool30"))
          + f"{'cpu ms':>8}{'MB':>7}")
    summary = {}
    for name, res in results.items():
        for split in ("dev", "test"):
            for mode in ("oracle", "global"):
                cells, summary.setdefault(name, {}).setdefault(split, {})[mode] = [], {}
                for v in ("app", "app_hyde_slots", "pool30", "qdrant_app"):
                    h, r_, k = (agg(res["rows"], split, mode, v, key) for key in ("hit", "recall", "keypoint"))
                    if h is None:
                        continue
                    summary[name][split][mode][v] = {"hit": round(h, 3), "recall": round(r_, 3), "keypoint": round(k or 0, 3)}
                    if v != "qdrant_app":
                        cells.append(f"{h:>10.2f}/{r_:.2f}/{(k or 0):.2f}    ")
                print(f"{name:<10}{split:<6}{mode:<8}" + "".join(f"{x:>26}" for x in cells)
                      + f"{res['cpu_query_ms'] or '-':>8}{res['index_mb']:>7}")
        if name == "e5-small":
            for split in ("dev", "test"):
                q = summary[name][split]["oracle"].get("qdrant_app")
                if q:
                    print(f"{'':<10}{split:<6}{'oracle':<8} real Qdrant app path: {q['hit']:.2f}/{q['recall']:.2f}/{q['keypoint']:.2f}")

    # questions won / lost vs the control, app_hyde_slots (what the app runs), oracle mode
    if "e5-small" in results:
        base = {r["id"]: r for r in results["e5-small"]["rows"]}
        print("\nvs e5-small (app_hyde_slots, oracle filter): questions where the expected section arrives")
        for name, res in results.items():
            if name == "e5-small":
                continue
            for split in ("dev", "test"):
                won = [r["id"] for r in res["rows"] if r["split"] == split
                       and r["oracle"]["app_hyde_slots"]["hit"] and not base[r["id"]]["oracle"]["app_hyde_slots"]["hit"]]
                lost = [r["id"] for r in res["rows"] if r["split"] == split
                        and base[r["id"]]["oracle"]["app_hyde_slots"]["hit"] and not r["oracle"]["app_hyde_slots"]["hit"]]
                summary[name][split]["won"], summary[name][split]["lost"] = won, lost
                print(f"  {name:<10}{split:<5} +{len(won)} / -{len(lost)}   won: {', '.join(won) or '-'}   lost: {', '.join(lost) or '-'}")

    out = RESULTS / "embedding_check.json"
    out.write_text(json.dumps({"collection": C.COLLECTION, "chunks": len(chunks), "summary": summary,
                               "models": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in results.items()},
                               "rows": {k: v["rows"] for k, v in results.items()}}, indent=1, default=float))
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
