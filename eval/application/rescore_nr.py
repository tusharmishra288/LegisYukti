"""
Re-score a saved run's negative rejection under the current definition (suite.NR_DEFINITION),
from its saved answers: no API calls, so the old baseline and a new run are compared like for
like after the metric changes.

    python -m eval.application.rescore_nr --label safety-v1
    -> eval/results/snapshot_safety-v1-nr2.json (pin it with cp if it is the reference)

Uses the saved `negative_answer` (first 3,000 characters) and rebuilds the unrelated text from
`negative_context_from`. Everything else in the snapshot is copied unchanged.
"""
from __future__ import annotations

import argparse
import json

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS
from eval.common.stats import mean
from eval.application.suite import NR_DEFINITION, ideal_context


def rescore(label: str) -> dict:
    snap = json.loads((RESULTS / f"snapshot_{label}.json").read_text())
    rows = json.loads((RESULTS / f"suite_{label}_rows.json").read_text())
    cases = {c["id"]: c for c in G.cases()}
    index = C.section_index()
    fails, gk_used, gk_acc, changed = 0, [], [], []
    for r in rows:
        if r.get("section") != "generation" or "negative_answer" not in r:
            continue
        c, neg = cases[r["id"]], r["negative_answer"]
        cited = set(L.extract_citations(L.split_general(neg)[0]))
        np_, _ = L.citation_precision(neg, ideal_context(cases[r["negative_context_from"]]))
        bad = bool(L.expected_pairs(c) & cited) or bool(L.invented_sections(neg, index)) or (np_ is not None and np_ < 0.8)
        fails += bad
        if bad != (not r.get("negative_rejection_ok")):
            changed.append(r["id"])
        gk = L.general_citations(neg)
        gk_used.append(float(bool(L.split_general(neg)[1])))
        if gk:
            exp, nums = L.expected_pairs(c), {s for _, s in L.expected_pairs(c)}
            gk_acc.append(mean([float((a, s) in exp or (a is None and s in nums)) for a, s in gk]))
    m = snap["metrics"]
    old = m.get("generation.negative_rejection_fails")
    m["generation.negative_rejection_fails"] = fails
    m["generation.general_knowledge_rate"] = mean(gk_used)
    m["generation.unverified_accuracy"] = mean(gk_acc)
    md = snap["metadata"]
    md.update({"label": f"{label}-nr{NR_DEFINITION}", "nr_definition": NR_DEFINITION,
               "rescored_from": label, "rescore_note": f"negative rejection {old} -> {fails} (changed: {changed})"})
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    snap = rescore(a.label)
    out = RESULTS / f"snapshot_{snap['metadata']['label']}.json"
    out.write_text(json.dumps(snap, indent=2))
    print(snap["metadata"]["rescore_note"])
    print(f"wrote {out.relative_to(RESULTS.parent.parent)}")


if __name__ == "__main__":
    main()
