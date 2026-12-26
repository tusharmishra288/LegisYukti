"""
Compare a candidate snapshot with the pinned baseline -> PASS / REVIEW / FAIL.

    python -m eval.application.compare eval/results/snapshot_my-change.json
    python -m eval.application.compare eval/results/snapshot_a.json --baseline eval/results/snapshot_b.json
    python -m eval.application.compare eval/results/snapshot_rerun.json --noise   # deltas only: set tolerances

Exit code (a CI gate): PASS 0, FAIL 1, REVIEW 2.
"""
from __future__ import annotations

import argparse
import json
import sys

from eval.common.paths import BASELINES
from eval.application.registry import rule_for

EXIT = {"PASS": 0, "FAIL": 1, "REVIEW": 2}


def classify(mid, b, c):
    rule = rule_for(mid)
    if b is None or c is None:
        return rule, None, "new" if b is None else "dropped"
    delta = c - b
    worse = -delta if rule["direction"] == "higher" else delta
    allowed = max(rule["tol"], rule["rel_tol"] * abs(b))
    if rule["kind"] == "info":
        return rule, delta, "info"
    if worse > allowed:
        return rule, delta, "BLOCK" if rule["kind"] == "gate" else "REGRESSED"
    if -worse > allowed:
        return rule, delta, "improved"
    return rule, delta, "flat"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--baseline", default=str(BASELINES / "baseline.json"))
    ap.add_argument("--all", action="store_true", help="also print info metrics")
    ap.add_argument("--noise", action="store_true", help="print absolute deltas only (two runs of the same code)")
    a = ap.parse_args()
    base, cand = (json.load(open(p)) for p in (a.baseline, a.candidate))
    bm, cm = base["metrics"], cand["metrics"]

    print(f"baseline : {base['metadata']['label']} ({base['metadata']['git_sha']})")
    print(f"candidate: {cand['metadata']['label']} ({cand['metadata']['git_sha']})")
    for k in ("model_big", "model_small", "model_judge", "prompt_hash", "golden", "collection",
              "reference_chars", "context_chars", "hyde_slots", "nr_definition", "small_cache", "repair_mode"):
        if base["metadata"].get(k) != cand["metadata"].get(k):
            print(f"  changed {k}: {base['metadata'].get(k)} -> {cand['metadata'].get(k)}")
    if (base["metadata"].get("nr_definition") or 1) != (cand["metadata"].get("nr_definition") or 1):
        print("  WARNING: negative rejection is defined differently in the two runs; compare against a "
              "baseline re-scored with eval.application.rescore_nr")
    if a.noise:
        print("\nabsolute deltas (use to set tolerances in registry.py):")
        for k in sorted(set(bm) & set(cm)):
            if rule_for(k)["kind"] != "info":
                print(f"  {k:<44} {abs(cm[k] - bm[k]):.4f}")
        return 0

    print(f"\n  {'metric':<44}{'baseline':>10}{'candidate':>11}{'delta':>9}  status")
    statuses = []
    for k in sorted(set(bm) | set(cm)):
        rule, delta, status = classify(k, bm.get(k), cm.get(k))
        if rule["kind"] == "info" and not a.all:
            continue
        statuses.append(status)
        mark = {"BLOCK": "  <-- FAIL", "REGRESSED": "  <-- review"}.get(status, "")
        fmt = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"  {k:<44}{fmt(bm.get(k)):>10}{fmt(cm.get(k)):>11}{fmt(delta):>9}  {status}{mark}")
        if rule is not None and rule["tol"] == 0 and rule["kind"] == "gate" and (cm.get(k) or 0) > 0:
            print(f"  {'':<44}{'':>30}  (target is 0)")
    verdict = "FAIL" if "BLOCK" in statuses else "REVIEW" if "REGRESSED" in statuses else "PASS"
    print(f"\nVERDICT: {verdict}")
    return EXIT[verdict]


if __name__ == "__main__":
    sys.exit(main())
