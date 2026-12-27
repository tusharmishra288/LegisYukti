"""
Stage 5 - every production failure becomes a regression test, automatically.

    python -m eval.online.capture_failures --hours 24     # daily job (opens a PR in CI)

Trigger (any): user thumbs-down, Regenerate click, red_flag from online_score,
unverified citations, judge faithfulness < 0.5, run error.
Then: redact PII -> deduplicate against golden.yaml + production.yaml + safety.yaml (token overlap
>= 0.8) -> cap 20/day -> append to eval/goldens/production.yaml as label_status
auto_added, with `draft_expected_acts` = statutes present in the retrieved context.

From the next suite run these cases get every reference-free check (legal invariants,
citation precision, faithfulness, relevancy, robustness). Statute correctness and
completeness need a reference: confirm expected_acts/sections/key_points with
`python -m eval.lookup` and set label_status: confirmed (or dropped).
"""
from __future__ import annotations

import argparse
import datetime as dt
import re

import yaml

from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import GOLDENS
from eval.online.online_score import temporal_of
from eval.online.traces import feedback_map, recent_runs, run_url, unpack

PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
       (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "<phone>"),
       (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "<aadhaar>"),
       (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<pan>")]
MAX_PER_DAY = 20


def redact(t: str) -> str:
    for rx, rep in PII:
        t = rx.sub(rep, t or "")
    return t


def tokens(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", t.lower()))


def duplicate(q: str, existing: list[str]) -> bool:
    a = tokens(q)
    return any(a and len(a & tokens(e)) / len(a | tokens(e)) >= 0.8 for e in existing)


def signals(fb: dict, t: dict) -> list[str]:
    out = []
    if fb.get("user_thumbs") == 0:
        out.append("thumbs_down")
    if fb.get("regenerate") == 0:
        out.append("regenerate")
    if fb.get("red_flag"):
        out.append("red_flag")
    if (fb.get("unverified_citations") or 0) > 0:
        out.append("unverified_citations")
    if fb.get("judge_faithfulness") is not None and fb["judge_faithfulness"] < 0.5:
        out.append("low_faithfulness")
    if t["error"]:
        out.append("error")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=24)
    a = ap.parse_args()
    runs = recent_runs(a.hours)
    fbs = feedback_map(r.id for r in runs)
    prod_path = GOLDENS / "production.yaml"
    prod = yaml.safe_load(prod_path.read_text(encoding="utf-8")) or {}
    prod.setdefault("cases", [])
    existing = ([c["question"] for c in G.cases()] + [c["question"] for c in prod["cases"]]
                + [c["input"] for c in G.safety_cases() if c.get("input")])   # safety.yaml questions too
    added = []
    for run in runs:
        t = unpack(run)
        sig = signals(fbs.get(t["id"], {}), t)
        if not sig or not t["question"]:
            continue
        q = redact(t["question"])
        if duplicate(q, existing):
            continue
        acts = sorted({a for a, _ in L.context_refs(t["context"])})
        case = {
            "id": f"prod-{t['start']:%Y%m%d}-{t['id'][:8]}", "question": q,
            "category": "production", "split": "dev", "temporal": temporal_of(q),
            "expected_behaviour": "answer", "expected_acts": [], "expected_sections": {}, "must_not_cite": [],
            "key_points": [], "draft_expected_acts": acts,
            "source": "production", "failure_signal": sig, "trace_url": run_url(run),
            "observed_answer": redact(t["answer"])[:1500], "captured_at": dt.date.today().isoformat(),
            "label_status": "auto_added",
        }
        prod["cases"].append(case)
        existing.append(q)
        added.append(case["id"])
        if len(added) >= MAX_PER_DAY:
            break
    if added:
        header = prod_path.read_text(encoding="utf-8").split("cases:")[0]
        prod_path.write_text(header + yaml.safe_dump({"cases": prod["cases"]}, sort_keys=False, allow_unicode=True, width=110),
                             encoding="utf-8")
    print(f"captured {len(added)} new production failures" + (": " + ", ".join(added) if added else ""))


if __name__ == "__main__":
    main()
