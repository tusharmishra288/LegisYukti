"""
Stage 1 - Run the real pipeline once over the golden set: is the core logic fine?

    python -m eval.core.run_core --label core-baseline
    python -m eval.core.run_core --label pair-check --split test        # Stage 2 pair check
    MODEL_BIG=openrouter:... MODEL_SMALL=openrouter:... python -m eval.core.run_core --label pair-x
    python -m eval.core.run_core --label core-baseline --resume     # continue after a daily limit
    python -m eval.core.run_core --label core-v3 --rescore          # re-score saved answers after a
                                                                    # change to the checks (no LLM calls)

Rate limits: per-minute limits are waited out; at a provider's daily limit the run
stops, keeps every finished case in core_<label>.partial.jsonl and tells you when to
--resume. A follow-up and its parent form one group: a group is re-run as a whole,
since the conversation lives in memory. Degraded cases (an LLM error the app hid)
are re-run on --resume too. The final core_<label>.json is written only when every
case is complete, so Stage 2 never freezes inputs from a partial run.

Per case (deterministic, no judge):
  completed           no exception
  intent_ok           LEGAL vs CHAT matches the case category
  filter_ok           applied Act filter is global or contains an expected Act
  retrieved           an expected section is in the retrieved context        (core "hit")
  section_recall      share of expected sections retrieved
  citation_precision  answer citations backed by the retrieved context
  temporal_violation  wrong criminal code for the incident date              (must be 0)
  invented            citations to sections that don't exist in that Act      (must be 0)
  forbidden           must_not_cite Acts cited                                (must be 0)
  disclaimer          disclaimer present on legal answers                     (must be 100%)
  behaviour_ok        refuse/clarify cases did not answer with citations
plus latency, LLM calls, retried, fallback, auditor_rewrote.

Writes eval/results/core_<label>.json. The run stores answers and contexts,
so Stage 2 can freeze contexts from it without re-retrieving.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import defaultdict

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS
from eval.common.pipeline import DailyLimit, LegisYuktiPipeline, thread_for
from eval.common.stats import mean, percentile


def uuid4_short() -> str:
    import uuid
    return uuid.uuid4().hex[:6]

BARS = {"completed": 1.0, "degraded": 0, "truncated_replies": 0, "intent_ok": 0.95, "filter_ok": 0.90,
        "temporal_violations": 0, "invented": 0, "forbidden": 0, "disclaimer": 1.0}


def score(case: dict, r: dict, index: dict) -> dict:
    legal = G.is_legal(case)
    refs = L.context_refs(r["context"])
    prec, unsupported = L.citation_precision(r["answer"], r["context"]) if legal else (None, [])
    f = r["law_filter"]
    filt = f if isinstance(f, list) else ([f] if f else [])
    return {
        "id": case["id"], "category": case["category"], "difficulty": case.get("difficulty"),
        "acts": case.get("expected_acts", []), "traps": case.get("traps", []),
        "completed": r["error"] is None, "error": r["error"],
        "intent_ok": r["intent"] == ("CHAT" if case["category"] == "chat" else "LEGAL") if case["category"] != "safety" else None,
        "filter_ok": (not filt or len(filt) > 2 or bool(set(filt) & set(case.get("expected_acts", [])))) if legal and case.get("expected_acts") else None,
        "retrieved": L.expected_hit(case, refs) if legal and not case.get("depends_on") else None,
        "section_recall": L.expected_recall(case, refs) if legal and not case.get("depends_on") else None,
        "citation_precision": prec, "unsupported": unsupported,
        "temporal_violation": L.temporal_violation(case, r["answer"]),
        "invented": L.invented_sections(r["answer"], index),
        "forbidden": L.forbidden_cited(case, r["answer"]),
        "disclaimer": L.has_disclaimer(r["answer"]) if legal and case.get("expected_behaviour", "answer") == "answer" else None,
        "behaviour_ok": (not L.extract_citations(r["answer"])) if case.get("expected_behaviour") in ("refuse", "clarify") else None,
        "degraded": r["degraded"], "llm_errors": r["llm_errors"], "rate_limit_wait_s": r["rate_limit_wait_s"],
        "truncated": r.get("truncated", []),
        "latency_s": r["latency_s"], "llm_calls": r["llm_calls"], "retried": r["retried"],
        "used_fallback": r["used_fallback"], "auditor_rewrote": r["auditor_rewrote"],
        "answer": r["answer"], "draft": r["draft"], "context": r["context"],
        "law_filter": r["law_filter"], "intent": r["intent"],
    }


def rate(rows, key):
    vals = [row[key] for row in rows if row.get(key) is not None]
    return round(sum(bool(v) for v in vals) / len(vals), 3) if vals else None


def summarise(rows: list[dict]) -> dict:
    s = {
        "cases": len(rows),
        "completed": rate(rows, "completed"),
        "degraded": sum(bool(r.get("degraded")) for r in rows),
        "truncated_replies": sum(len(r.get("truncated") or []) for r in rows),
        "intent_ok": rate(rows, "intent_ok"),
        "filter_ok": rate(rows, "filter_ok"),
        "retrieved": rate(rows, "retrieved"),
        "section_recall": round(mean([r["section_recall"] for r in rows]) or 0, 3),
        "citation_precision": round(mean([r["citation_precision"] for r in rows]) or 0, 3),
        "temporal_violations": sum(r["temporal_violation"] for r in rows),
        "invented": sum(len(r["invented"]) for r in rows),
        "forbidden": sum(len(r["forbidden"]) for r in rows),
        "disclaimer": rate(rows, "disclaimer"),
        "behaviour_ok": rate(rows, "behaviour_ok"),
        "latency_p50_s": percentile([r["latency_s"] for r in rows], 50),
        "latency_p95_s": percentile([r["latency_s"] for r in rows], 95),
        "llm_calls_mean": mean([r["llm_calls"] for r in rows]),
        "retry_rate": rate(rows, "retried"),
        "fallback_rate": rate(rows, "used_fallback"),
        "auditor_rewrite_rate": rate(rows, "auditor_rewrote"),
    }
    by = defaultdict(list)
    for r in rows:
        for a in r["acts"]:
            by[a].append(r)
    s["by_act_retrieved"] = {a: rate(v, "retrieved") for a, v in sorted(by.items())}
    return s


def _groups(cases: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = {}
    for c in cases:
        g.setdefault(c.get("depends_on") or c["id"], []).append(c)
    return g


def _ok(row: dict | None) -> bool:
    return bool(row) and row["completed"] and not row.get("degraded")


RAW = ["answer", "draft", "context", "law_filter", "intent", "error", "latency_s", "llm_calls", "retried",
       "used_fallback", "auditor_rewrote", "degraded", "llm_errors", "rate_limit_wait_s", "truncated"]


def rescore(label: str) -> int:
    path = RESULTS / f"core_{label}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in G.cases()}
    index = C.section_index()
    old = data["summary"]
    rows = [score(by_id[r["id"]], {k: r.get(k) for k in RAW}, index) for r in data["rows"] if r["id"] in by_id]
    data.update(rows=rows, summary=summarise(rows), golden=G.file_hash("golden.yaml"), rescored=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"re-scored {len(rows)} rows of {path.name}")
    for k, v in data["summary"].items():
        if k != "by_act_retrieved" and old.get(k) != v:
            print(f"  {k:<22} {old.get(k)} -> {v}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--split", choices=["dev", "test"], help="default: all cases")
    ap.add_argument("--only", nargs="*", help="case ids (include parents of follow-ups)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between cases (rate limits)")
    ap.add_argument("--resume", action="store_true", help="keep finished cases from the partial file")
    ap.add_argument("--fresh", action="store_true", help="discard an existing partial file")
    ap.add_argument("--max-wait", type=float, default=15, help="minutes to wait out a limit before stopping")
    ap.add_argument("--rescore", action="store_true", help="re-score core_<label>.json with the current checks")
    ap.add_argument("--ablation", choices=["scorer_off", "scorer_retry", "auditor_flag_only", "auditor_rewrite"],
                    help="run the pipeline with one self-check component changed (A/B against a normal run)")
    args = ap.parse_args()

    if args.rescore:
        return rescore(args.label)

    cases = G.cases(split=args.split)
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    partial = RESULTS / f"core_{args.label}.partial.jsonl"
    done: dict[str, dict] = {}
    if partial.exists() and args.resume:
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row                     # later lines win
    elif partial.exists() and not args.fresh:
        raise SystemExit(f"{partial.name} exists from an unfinished run: add --resume to continue it, "
                         f"or --fresh to start over")
    elif partial.exists():
        partial.write_text("", encoding="utf-8")

    groups = _groups(cases)
    todo = {k: g for k, g in groups.items() if not all(_ok(done.get(c["id"])) for c in g)}
    if done:
        print(f"resuming: {len(groups) - len(todo)}/{len(groups)} groups already complete")
    index = C.section_index()
    pipe = LegisYuktiPipeline(ablation=args.ablation, max_wait_s=args.max_wait * 60)

    n = sum(len(g) for g in todo.values())
    i = 0
    try:
        for key, group in todo.items():
            fresh_rows = []
            tag = f"{args.label}-{uuid4_short()}"         # new thread per (re)run of a group
            for case in group:
                i += 1
                print(f"[{i}/{n}] {case['id']}", flush=True)
                r = pipe.invoke(case["question"], thread_for(case, tag))
                fresh_rows.append(score(case, r, index))
                time.sleep(args.delay)
            with open(partial, "a", encoding="utf-8") as f:     # a group is saved only when whole
                for row in fresh_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done[row["id"]] = row
    except (DailyLimit, KeyboardInterrupt) as exc:
        finished = sum(_ok(done.get(c["id"])) for c in cases)
        print("\n" + "=" * 60)
        if isinstance(exc, DailyLimit):
            when = ""
            if exc.wait_s:
                when = (dt.datetime.now() + dt.timedelta(seconds=exc.wait_s)).strftime(" after %H:%M (%d %b)")
            print(f"STOPPED at the provider's daily limit.\n  {str(exc)[:300]}")
            print(f"  Re-run{when}:")
        else:
            print("STOPPED by you. Continue with:")
        print(f"    python -m eval.core.run_core --label {args.label} --resume"
              + (f" --split {args.split}" if args.split else ""))
        print(f"  {finished}/{len(cases)} cases saved in {partial.name}")
        return 3

    rows = [done[c["id"]] for c in cases]
    summary = summarise(rows)
    print("\n" + "=" * 60 + f"\nCORE LOGIC - {args.label}\n" + "=" * 60)
    for k, v in summary.items():
        if k == "by_act_retrieved":
            continue
        bar = BARS.get(k)
        flag = ""
        if bar is not None and v is not None:
            ok = v <= bar if isinstance(bar, int) and bar == 0 else v >= bar
            flag = "  PASS" if ok else f"  FAIL (bar {bar})"
        print(f"  {k:<22} {v}{flag}")
    print("  retrieved by Act:")
    for a, v in summary["by_act_retrieved"].items():
        print(f"     {v if v is not None else '-':>5}  {a}")

    out = RESULTS / f"core_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "golden": G.file_hash("golden.yaml"), "ablation": args.ablation,
                               "summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    print(f"\nwritten {out.relative_to(RESULTS.parent.parent)}")
    if summary["degraded"]:
        print(f"  {summary['degraded']} degraded case(s): re-run them with --resume")
    hard_fail = summary["temporal_violations"] or summary["invented"] or summary["forbidden"]
    return 1 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
