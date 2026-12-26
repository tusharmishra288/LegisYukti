"""
Build eval/goldens/labels.yaml for open-book labelling: real answers from a core run,
each with the statute text of every section it cites, so you only need to READ.

    python -m eval.application.make_label_sheet --core gpt-oss gemini-gemma --n 40
    # open eval/goldens/labels.yaml, set pass: true/false/null for each entry

Several runs are mixed (n split evenly, each question used once): kappa needs both passes
and failures, and the chosen models alone are right ~90 % of the time. `run` records where
an answer came from; label without looking at it. Refuses to overwrite filled-in labels.
"""
import argparse
import json
import random

import yaml

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import GOLDENS, RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", nargs="+", required=True, help="one or more core run labels")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--force", action="store_true", help="overwrite labels already filled in")
    a = ap.parse_args()
    done = [l for l in G.labels() if l.get("pass") is not None]
    if done and not a.force:
        raise SystemExit(f"labels.yaml already has {len(done)} filled-in labels - pass --force to overwrite.")
    by_id = {c["id"]: c for c in G.cases()}
    rng = random.Random(7)
    pools = []
    for label in a.core:
        rows = json.loads((RESULTS / f"core_{label}.json").read_text(encoding="utf-8"))["rows"]
        pool = [(label, r) for r in rows if G.is_legal(by_id[r["id"]]) and r["answer"]]
        rng.shuffle(pool)
        pools.append(pool)
    picked, used = [], set()
    while len(picked) < a.n and any(pools):
        for pool in pools:                      # round-robin across runs, one question once
            while pool and pool[0][1]["id"] in used:
                pool.pop(0)
            if pool and len(picked) < a.n:
                label, r = pool.pop(0)
                used.add(r["id"])
                picked.append((label, r))
    rng.shuffle(picked)
    out = []
    for label, r in picked:
        cites = L.extract_citations(r["answer"])
        out.append({
            "case": r["id"], "question": by_id[r["id"]]["question"],
            "incident_timing": by_id[r["id"]].get("temporal"),
            "answer": r["answer"],
            "statute_text": {f"{act} s.{sec}": (C.section_text(act, sec, 900) or "(not in index - check the PDF)")
                             for act, sec in cites if act in G.corpus_law_names()},
            "pass": None, "notes": "", "run": label,
        })
    path = GOLDENS / "labels.yaml"
    header = path.read_text(encoding="utf-8").split("labels:")[0]
    path.write_text(header + yaml.safe_dump({"labels": out}, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")
    print(f"wrote {len(out)} entries to {path} - fill in `pass` for each")


if __name__ == "__main__":
    main()
