"""
Stage 2 - model selection, one competition per class (llm-sql-eval method: models x
questions -> per-case rows with reason codes -> scoreboard), on the 63 dev goldens
(61 answered by the big model - chat cases excluded; the 13 test goldens are kept for the pair check).

    # inputs are frozen from the Stage 1 baseline (its retrieved contexts, answers, filters)
    python -m eval.model_selection.main --tier big   --core gpt-oss --repeats 3
    python -m eval.model_selection.main --tier small --core gpt-oss --repeats 3
    # quick look: --limit 10      one model: --only "gemma-3-12b"      parallel: --workers 4

What is measured
  BIG   answer (reason codes, evaluator.py) x repeats; tool_call validity; per-question
        cost and latency; stability (same verdict in every repeat)
  SMALL intent, follow-up (+ new-topic negatives), query rewrite (retrieval hit vs the
        question alone); with --with-score also the LLM score badge (clean answer rated
        above a corrupted copy). The app's badge is deterministic since Stage 2
        (SCORER_MODE=verify: no small model got above 65 % on that task, chance 50 %).

Decision rule, per class
  1. gates
       big:   zero-tolerance answers (temporal / forbidden / invented) <= 2 % of answers;
              tool-call validity >= 0.98; answer p95 <= 30 s
       small: intent >= 0.95; follow-up >= 0.90; rewrite hit rate >= the no-rewrite
              baseline - 0.05 (must not hurt retrieval); per-call p95 <= 5 s (intent and
              score calls; rewrite rows include local retrieval time, so they are excluded)
     (zero tolerance is a RATE here, not 0: 3 repeats triple the exposure and a few flags
      are check false positives, as Stage 1 error analysis showed; release still needs 0)
  2. best = highest primary score (big: answer match rate; small: mean task accuracy)
  3. sufficient = passes the gates and its paired 95 % CI vs the best includes 0
  4. CHOICE = the cheapest sufficient model ($/question); within 10 % of the cheapest ->
     the faster p50; still tied -> keep the current model
Writes eval/results/models_<tier>_<date>.json and eval/model_selection/reports/<date>_<tier>.md.
Then the pair check, end to end on all goldens incl. the 13 held-out test questions:
    MODEL_BIG=... MODEL_SMALL=... python -m eval.core.run_core --label pair-<big>-<small>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common.paths import EVAL, RESULTS
from eval.common.pipeline import retry_transient
from eval.common.stats import bootstrap_ci, mean, paired_diff_ci, percentile
from eval.model_selection import candidates as K
from eval.model_selection import tasks as T
from eval.model_selection.evaluator import verdict_big

ZERO_TOLERANCE = {"temporal_violation", "forbidden_act", "invented_section"}
GATES = {"big_zero_rate": 0.02, "tool_call": 0.98, "big_p95_s": 30.0,
         "intent": 0.95, "followup": 0.90, "rewrite_drop": 0.05, "small_p95_s": 5.0}


def load_frozen(label: str) -> dict:
    data = json.loads((RESULTS / f"core_{label}.json").read_text(encoding="utf-8"))
    return {r["id"]: {"context": r["context"], "answer": r["answer"], "law_filter": r.get("law_filter"),
                      "citation_precision": r["citation_precision"]} for r in data["rows"]}


def _row(name, spec, task, case, rep, ok, reason, r, **extra):
    return {"model": name, "spec": spec, "task": task, "case": case, "repeat": rep, "ok": ok, "reason": reason,
            "latency_s": r.get("latency_s"), "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out"),
            "cost_usd": r.get("cost_usd"), "error": r.get("error"), **extra}


def _pool(fn, items, workers):
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def run_big(cands, cases, frozen, by_id, repeats, workers, index):
    rows = []
    legal = [c for c in cases if (G.is_legal(c) or c["category"] == "safety") and c["id"] in frozen]
    tool_cases = [c for c in legal if G.is_legal(c) and not c.get("depends_on")]
    for name, spec in cands:
        print(f"\n=== BIG {name} ({spec})", flush=True)
        with T.use_models(big=spec, small=K.CURRENT["small"]):
            for rep in range(repeats):
                def one(c, rep=rep):
                    r = retry_transient(T.big_answer, spec, c, frozen, by_id)
                    reason, det = verdict_big(c, r, index)
                    print(f"  r{rep} {c['id']:<36} {reason}", flush=True)
                    return _row(name, spec, "answer", c["id"], rep, reason == "match", reason, r,
                                citation_precision=det.get("citation_precision"), answer=r["answer"])
                rows += _pool(one, legal, workers)

            def tool(c):
                r = retry_transient(T.big_tool_call, spec, c)
                return _row(name, spec, "tool_call", c["id"], 0, r["valid"],
                            "valid" if r["valid"] else ("gen_error" if r["error"] else "invalid_call"), r)
            rows += _pool(tool, tool_cases, workers)
    return rows


def run_small(cands, cases, frozen, by_id, repeats, workers, index, with_score=False):
    rows = []
    legal = [c for c in cases if G.is_legal(c) and c["id"] in frozen]
    rnd = random.Random(7)
    negatives = [(c, rnd.choice([p for p in legal if p["id"] != c["id"]])) for c in rnd.sample(legal, min(12, len(legal)))]
    rewrite_cases = [c for c in legal if c.get("expected_sections") and not c.get("depends_on")]
    print(f"baseline: retrieval without query rewriting on {len(rewrite_cases)} cases ...", flush=True)
    plain = {c["id"]: retry_transient(T.plain_hit, c, frozen[c["id"]]["law_filter"]) for c in rewrite_cases}
    clean = [c for c in legal if (frozen[c["id"]].get("citation_precision") or 0) >= 0.8]
    pairs = [(c, p) for c in clean for p in [T.plant_error(frozen[c["id"]]["answer"], index)] if p][:20] if with_score else []
    for name, spec in cands:
        print(f"\n=== SMALL {name} ({spec})", flush=True)
        with T.use_models(small=spec):
            def intent(c):
                r = retry_transient(T.small_intent, spec, c, frozen, by_id)
                want = "CHAT" if c["category"] == "chat" else "LEGAL"
                out = [_row(name, spec, "intent", c["id"], 0, r["intent"] == want,
                            "gen_error" if r["error"] else str(r["intent"]), r)]
                if c.get("depends_on"):
                    out.append(_row(name, spec, "followup", c["id"], 0, bool(r["is_followup"]),
                                    "followup" if r["is_followup"] else "missed", {**r, "cost_usd": 0, "latency_s": None}))
                return out
            todo = [c for c in cases if c["category"] != "safety" and (not c.get("depends_on") or c["depends_on"] in frozen)]
            rows += [x for out in _pool(intent, todo, workers) for x in out]

            def neg(pair):
                c, prev = pair
                r = retry_transient(T.small_followup_negative, spec, c, prev, frozen)
                return _row(name, spec, "followup", f"{c['id']}|neg", 0, r["is_followup"] is False,
                            "new_topic" if r["is_followup"] is False else "false_followup", r)
            rows += _pool(neg, negatives, workers)

            for rep in range(repeats):              # retrieval runs local embeddings: sequential
                for c in rewrite_cases:
                    r = retry_transient(T.small_rewrite, spec, c, frozen[c["id"]]["law_filter"])
                    rows.append(_row(name, spec, "rewrite", c["id"], rep, r["hit"],
                                     "hit" if r["hit"] else "miss", r, plain_hit=plain[c["id"]]))
                    print(f"  r{rep} rewrite {c['id']:<32} {'hit' if r['hit'] else 'miss'} (plain {'hit' if plain[c['id']] else 'miss'})", flush=True)

            def score(pair):
                c, (bad, _fake) = pair
                good = retry_transient(T.small_score, spec, frozen[c["id"]]["answer"], frozen[c["id"]]["context"])
                worse = retry_transient(T.small_score, spec, bad, frozen[c["id"]]["context"])
                ok = None if good["score"] is None or worse["score"] is None else good["score"] > worse["score"]
                # cost/latency = one scorer call (what the app spends per question)
                return _row(name, spec, "score", c["id"], 0, ok, f"{good['score']}>{worse['score']}", good)
            rows += _pool(score, pairs, workers)
    return rows, plain


def per_case(rows, model, task):
    by = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["task"] == task and r["ok"] is not None:
            by[r["case"]].append(1.0 if r["ok"] else 0.0)
    return {k: mean(v) for k, v in by.items()}


def _cost_per_question(mrows, tasks):
    """Mean cost of one call of each task the app runs once per question, summed."""
    total, seen = 0.0, False
    for t in tasks:
        c = [r["cost_usd"] for r in mrows if r["task"] == t and r.get("cost_usd") is not None]
        if c:
            total += mean(c)
            seen = True
    return total if seen else None


def scoreboard(rows, tier, plain=None):
    models = list(dict.fromkeys(r["model"] for r in rows))
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    board = {}
    for m in models:
        mrows = [r for r in rows if r["model"] == m]
        # latency = the model's own calls: answers (big), intent/follow-up and score (small).
        # Rewrite rows include the app's local retrieval (embedding + CPU rerank), the same
        # for every candidate, so they are left out of p50/p95.
        lat_tasks = ("answer",) if tier == "big" else ("intent", "score")
        lat = [r["latency_s"] for r in mrows if r["latency_s"] is not None and r["task"] in lat_tasks]
        entry = {"spec": mrows[0]["spec"], "tasks": {}, "failures": defaultdict(int),
                 "p50_s": percentile(lat, 50), "p95_s": percentile(lat, 95)}
        for t in tasks:
            pc = per_case(rows, m, t)
            entry["tasks"][t] = {"acc": mean(list(pc.values())), "ci": bootstrap_ci(list(pc.values())), "n": len(pc)}
        for r in mrows:
            if r["ok"] is False:
                entry["failures"][f"{r['task']}:{r['reason']}"] += 1
        if tier == "big":
            ans = [r for r in mrows if r["task"] == "answer"]
            zero = sum(r["reason"] in ZERO_TOLERANCE for r in ans)
            by_case = defaultdict(set)
            for r in ans:
                by_case[r["case"]].add(r["ok"])
            entry["stability"] = mean([len(v) == 1 for v in by_case.values()])
            entry["cost_per_question"] = _cost_per_question(mrows, ("answer", "tool_call"))
            p95 = percentile([r["latency_s"] for r in ans], 95)
            tool = entry["tasks"].get("tool_call", {}).get("acc") or 0
            entry["gates"] = {"zero_tolerance": f"{zero}/{len(ans)}", "tool_call": round(tool, 3), "answer_p95_s": p95}
            entry["gate_ok"] = (zero / max(len(ans), 1) <= GATES["big_zero_rate"] and tool >= GATES["tool_call"]
                                and (p95 or 0) <= GATES["big_p95_s"])
            entry["primary"] = per_case(rows, m, "answer")
        else:
            rw = entry["tasks"].get("rewrite", {}).get("acc")
            base = mean([v for v in (plain or {}).values() if v is not None])
            entry["cost_per_question"] = _cost_per_question(mrows, ("intent", "rewrite", "score"))
            entry["gates"] = {"intent": entry["tasks"].get("intent", {}).get("acc"),
                              "followup": entry["tasks"].get("followup", {}).get("acc"),
                              "rewrite_vs_plain": (round(rw - base, 3) if rw is not None and base is not None else None),
                              "p95_s": entry["p95_s"]}
            g = entry["gates"]
            entry["gate_ok"] = ((g["intent"] or 0) >= GATES["intent"] and (g["followup"] or 0) >= GATES["followup"]
                                and (g["rewrite_vs_plain"] or 0) >= -GATES["rewrite_drop"] and (g["p95_s"] or 0) <= GATES["small_p95_s"])
            comp = {}
            for t in ("intent", "followup", "rewrite", "score"):
                for k, v in per_case(rows, m, t).items():
                    comp[f"{t}:{k}"] = v
            entry["primary"] = comp
        board[m] = entry
    scored = {m: mean(list(e["primary"].values())) for m, e in board.items()}
    eligible = [m for m in board if board[m]["gate_ok"]] or list(board)
    best = max(eligible, key=lambda m: scored[m] or 0)
    for m, e in board.items():
        e["primary_score"] = scored[m]
        lo, hi = paired_diff_ci(board[best]["primary"], e["primary"])
        e["diff_vs_best_ci"] = (lo, hi)
        e["sufficient"] = e["gate_ok"] and (m == best or (lo is not None and lo <= 0 <= hi))
    suff = [m for m in board if board[m]["sufficient"]] or [best]
    cheapest = min((board[m]["cost_per_question"] or 1e9) for m in suff)
    near = [m for m in suff if (board[m]["cost_per_question"] or 1e9) <= cheapest * 1.10]
    current = next((m for m in board if "(current)" in m), None)
    choice = min(near, key=lambda m: (board[m]["p50_s"] or 1e9, m != current))
    return board, best, choice


def print_board(board, best, choice, tier):
    print("\n" + "=" * 110 + f"\nFINAL SCOREBOARD - {tier.upper()} MODELS (dev goldens)\n" + "=" * 110)
    tasks = list(next(iter(board.values()))["tasks"])
    extra = "  stable" if tier == "big" else ""
    print(f"  {'model':<24}" + "".join(f"{t[:10]:>11}" for t in tasks) + f"{'$/q':>10}{'p50_s':>7}{'p95_s':>7}{extra}{'gates':>7}{'suff':>6}")
    for m, e in board.items():
        accs = "".join(f"{(e['tasks'][t]['acc'] or 0):>11.0%}" for t in tasks)
        st = f"{(e.get('stability') or 0):>8.0%}" if tier == "big" else ""
        cpq = f"{e['cost_per_question']:.5f}" if e.get("cost_per_question") is not None else "-"
        print(f"  {m:<24}{accs}{cpq:>10}{(e['p50_s'] or 0):>7.1f}{(e['p95_s'] or 0):>7.1f}{st}"
              f"{'ok' if e['gate_ok'] else 'FAIL':>7}{'yes' if e['sufficient'] else '-':>6}")
    print(f"\n  best: {best}    CHOICE (cheapest sufficient): {choice}  ->  {board[choice]['spec']}")
    for m, e in board.items():
        if not e["gate_ok"]:
            print(f"  {m:<24} gates: {e['gates']}")
    for m, e in board.items():
        top = sorted(e["failures"].items(), key=lambda kv: -kv[1])[:5]
        print(f"  {m:<24} top failures: {', '.join(f'{k}={v}' for k, v in top) or '-'}")


def write_report(board, best, choice, tier, stamp):
    lines = [f"# Model selection - {tier} models ({stamp})", "",
             "Method: eval/model_selection (llm-sql-eval method, 63 dev goldens). Shortlist and basis: "
             "candidates.py / README › Evaluation", "",
             "| model | spec | primary | 95% CI vs best | $/question | p50 s | p95 s | gates | sufficient |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, e in board.items():
        lo, hi = e["diff_vs_best_ci"]
        ci = f"[{lo:+.2f}, {hi:+.2f}]" if lo is not None else "-"
        cpq = f"{e['cost_per_question']:.5f}" if e.get("cost_per_question") is not None else "-"
        lines.append(f"| {m} | `{e['spec']}` | {(e['primary_score'] or 0):.2f} | {ci} | {cpq} | {(e['p50_s'] or 0):.1f} | "
                     f"{(e['p95_s'] or 0):.1f} | {'ok' if e['gate_ok'] else 'FAIL ' + json.dumps(e['gates'], default=str)} | "
                     f"{'yes' if e['sufficient'] else '-'} |")
    lines += ["", f"**Best:** {best}.  **Choice (cheapest sufficient):** {choice} -> `{board[choice]['spec']}`.", "",
              "Next: the pair check end to end (`run_core` with MODEL_BIG / MODEL_SMALL), incl. the 13 test goldens."]
    out = EVAL / "model_selection" / "reports" / f"{stamp}_{tier}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["big", "small"], required=True)
    ap.add_argument("--core", default="gpt-oss", help="core run (eval/results/core_<label>.json) to freeze inputs from")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="candidate display names")
    ap.add_argument("--limit", type=int, help="first N dev cases only (quick look)")
    ap.add_argument("--workers", type=int, default=4, help="parallel calls per candidate")
    ap.add_argument("--with-score", action="store_true", help="small tier: also test the LLM score badge (SCORER_MODE=score)")
    a = ap.parse_args()

    cands = K.BIG if a.tier == "big" else K.SMALL
    if a.only:
        cands = [c for c in cands if c[0] in a.only]
    cases = G.cases(split="dev")[: a.limit] if a.limit else G.cases(split="dev")
    by_id = {c["id"]: c for c in G.cases()}
    frozen = load_frozen(a.core)
    index = retry_transient(C.section_index)
    t0 = time.time()
    plain = None
    if a.tier == "big":
        rows = run_big(cands, cases, frozen, by_id, a.repeats, a.workers, index)
    else:
        rows, plain = run_small(cands, cases, frozen, by_id, a.repeats, a.workers, index, a.with_score)

    board, best, choice = scoreboard(rows, a.tier, plain)
    print_board(board, best, choice, a.tier)
    stamp = dt.date.today().isoformat()
    (RESULTS / f"models_{a.tier}_{stamp}.json").write_text(json.dumps(
        {"core": a.core, "repeats": a.repeats, "gates": GATES, "minutes": round((time.time() - t0) / 60, 1),
         "board": {m: {k: v for k, v in e.items() if k != "primary"} for m, e in board.items()},
         "best": best, "choice": choice, "plain_hits": plain, "rows": rows}, indent=1, default=str, ensure_ascii=False))
    print(f"\nreport: {write_report(board, best, choice, a.tier, stamp).relative_to(EVAL.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
