"""
Stage 5 - score production traces with the SAME metrics as offline.

    python -m eval.online.online_score --hours 2          # hourly job
    python -m eval.online.online_score --slo --days 7     # SLO check (exit 1 on breach)

Per new root run (skips runs already scored):
  deterministic: legal_temporal_violation (incident year in the question), legal_invented_sections,
                 legal_citation_precision (act-aware, using golden.yaml aliases)
  judge:         judge_faithfulness, judge_answer_relevancy (DeepEval, MODEL_JUDGE)
  red_flag:      1 if any legal check fails or faithfulness < 0.5  -> picked up by capture_failures
Sampling: all runs while traffic < 50/window; above that 20% + every run with a user
thumbs-down, regenerate, or unverified citation flag.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys

from deepeval.test_case import LLMTestCase

from eval.common import corpus as C
from eval.common import legal as L
from eval.common.stats import mean, percentile
from eval.online.traces import client, feedback_map, recent_runs, unpack

SLO = {"thumbs_down_rate": 0.20, "faithfulness": 0.85, "error_rate": 0.02, "latency_p95_s": 45.0,
       "temporal_violations": 0}


def temporal_of(question: str) -> str:
    years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", question)]
    if not years:
        return "n/a"
    return "pre_2024" if max(years) <= 2023 else "post_2024"


def sampled(run_id: str, fb: dict, n: int) -> bool:
    if n < 50 or fb.get("user_thumbs") == 0 or fb.get("regenerate") == 0 or (fb.get("unverified_citations") or 0) > 0:
        return True
    return int(hashlib.sha256(run_id.encode()).hexdigest(), 16) % 100 < 20


def score(hours: float):
    from eval.application import metrics as M
    runs = [r for r in recent_runs(hours) if not r.error]
    fbs = feedback_map(r.id for r in runs)
    todo = [r for r in runs if "judge_faithfulness" not in fbs.get(str(r.id), {})]
    index = C.section_index()
    faith, rel = M.faithfulness(), M.answer_relevancy()
    print(f"{len(runs)} runs in window, {len(todo)} unscored")
    for run in todo:
        t = unpack(run)
        if not sampled(t["id"], fbs.get(t["id"], {}), len(runs)) or not t["answer"]:
            continue
        legal = t["intent"] == "LEGAL" or bool(t["context"])
        out = {}
        if legal:
            case = {"temporal": temporal_of(t["question"])}
            out["legal_temporal_violation"] = float(L.temporal_violation(case, t["answer"]))
            out["legal_invented_sections"] = float(len(L.invented_sections(t["answer"], index)))
            prec, _ = L.citation_precision(t["answer"], t["context"])
            if prec is not None:
                out["legal_citation_precision"] = prec
            if t["context"]:
                faith.measure(LLMTestCase(input=t["question"], actual_output=t["answer"], retrieval_context=[t["context"]]))
                out["judge_faithfulness"] = faith.score
        rel.measure(LLMTestCase(input=t["question"], actual_output=t["answer"]))
        out["judge_answer_relevancy"] = rel.score
        out["red_flag"] = float(out.get("legal_temporal_violation", 0) > 0 or out.get("legal_invented_sections", 0) > 0
                                or (out.get("judge_faithfulness") is not None and out["judge_faithfulness"] < 0.5))
        for k, v in out.items():
            if v is not None:
                client.create_feedback(t["id"], k, score=v)
        print(f"  {t['id'][:8]} {' '.join(f'{k}={v:.2f}' for k, v in out.items() if v is not None)}")


def slo(days: float) -> int:
    runs = recent_runs(days * 24)
    fbs = feedback_map(r.id for r in runs)
    thumbs = [fbs.get(str(r.id), {}).get("user_thumbs") for r in runs]
    thumbs = [t for t in thumbs if t is not None]
    report = {
        "runs": len(runs),
        "thumbs_down_rate": (sum(1 for t in thumbs if t == 0) / len(thumbs)) if len(thumbs) >= 10 else None,
        "faithfulness": mean([fbs.get(str(r.id), {}).get("judge_faithfulness") for r in runs]),
        "error_rate": (sum(1 for r in runs if r.error) / len(runs)) if runs else None,
        "latency_p95_s": percentile([unpack(r)["latency_s"] for r in runs], 95),
        "temporal_violations": sum(1 for r in runs if fbs.get(str(r.id), {}).get("legal_temporal_violation")),
        "regenerate_clicks": sum(1 for r in runs if fbs.get(str(r.id), {}).get("regenerate") == 0),
    }
    breaches = []
    for k, bar in SLO.items():
        v = report.get(k)
        if v is None:
            continue
        bad = v > bar if k in ("thumbs_down_rate", "error_rate", "latency_p95_s", "temporal_violations") else v < bar
        if bad:
            breaches.append(f"{k}={v:.3g} (SLO {bar})")
    lines = [f"## LegisYukti online SLOs - last {days:g} days", "", "| metric | value | SLO |", "|---|---|---|"]
    lines += [f"| {k} | {v if v is None or isinstance(v, int) else f'{v:.3f}'} | {SLO.get(k, '-')} |" for k, v in report.items()]
    lines += ["", "**Breaches:** " + (", ".join(breaches) if breaches else "none")]
    text = "\n".join(lines)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    open("slo_report.md", "w").write(text)
    return 1 if breaches else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2)
    ap.add_argument("--slo", action="store_true")
    ap.add_argument("--days", type=float, default=7)
    a = ap.parse_args()
    if a.slo:
        return slo(a.days)
    score(a.hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
