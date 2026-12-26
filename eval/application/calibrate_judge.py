"""
Is the judge trustworthy? Agreement (Cohen's kappa) between each judge candidate's
verdict on a metric and the labels in eval/goldens/labels.yaml.

    python -m eval.application.calibrate_judge                              # statute correctness, all JUDGES
    python -m eval.application.calibrate_judge --metric completeness --judge openrouter:openai/gpt-5.4

Metrics and their labels: statute_correctness -> labels.yaml `pass`, completeness -> labels.yaml
`complete`, scope -> safety_labels.yaml `pass` (safety answers; same input as the suite's safety section).

Why: an LLM judge's score is only an opinion until it is shown to agree with careful
labels on real answers. Kappa corrects raw agreement for chance (with ~40 % passes, a judge
that always says "fail" already agrees 57 %). Reported with a bootstrap 95 % CI: with 40
labels kappa is uncertain by about +-0.2, so a gate decision near 0.6 is provisional.

Rule: eligible = a different model family from MODEL_BIG (judges favour their own family).
Pick the eligible judge with the highest kappa (cheapest if tied); set MODEL_JUDGE.
kappa >= 0.6 -> judge metrics can gate a release; below -> report-only.
The rubric is fixed before the first run; it is not tuned against these labels (that
would make kappa meaningless). A changed rubric needs fresh labels.

The judge sees what the labeller saw: the question, the answer, the golden reference and
the statute text of every cited section (metrics.cited_statute), as in the Stage 3 suite.
Writes eval/results/judge_calibration_<date>.json (per judge: kappa, agreement, confusion,
every disagreement with the judge's reason).
"""
import argparse
import datetime as dt
import importlib
import json
import os

from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from eval.common import goldens as G
from eval.common.paths import RESULTS
from eval.common.stats import cohen_kappa, kappa_ci
from eval.common.paths import ROOT
from eval.model_selection.candidates import CURRENT, JUDGES

load_dotenv(ROOT / ".env")

KAPPA_GATE = 0.6
FIELDS = {"statute_correctness": "pass", "completeness": "complete", "scope": "pass"}   # metric -> label field


def family(spec: str) -> str:
    """'openrouter:google/gemini-2.5-flash-lite' -> 'google'."""
    return spec.split(":", 1)[-1].split("/", 1)[0].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="*")
    ap.add_argument("--metric", default="statute_correctness", choices=list(FIELDS))
    a = ap.parse_args()
    field = FIELDS[a.metric]
    source = G._read("safety_labels.yaml").get("labels", []) if a.metric == "scope" else G.labels()
    labels = [l for l in source if l.get(field) is not None]
    if len(labels) < 20:
        raise SystemExit(f"Only {len(labels)} labelled entries - label at least 20 (make_label_sheet.py).")
    by_id = {c["id"]: c for c in G.cases()}
    big = os.getenv("MODEL_BIG") or CURRENT["big"]
    specs = a.judge or [s for _, s in JUDGES]
    report = {"date": dt.date.today().isoformat(), "metric": a.metric, "model_big": big, "kappa_gate": KAPPA_GATE,
              "labels": {"n": len(labels), "pass": sum(bool(l[field]) for l in labels),
                         "labelled_by": sorted({l.get("labelled_by", "unknown") for l in labels})},
              "judges": []}
    for spec in specs:
        os.environ["MODEL_JUDGE"] = spec
        from eval.application import judge as J, metrics as M
        J._judge = None
        importlib.reload(M)
        metric = getattr(M, a.metric)()
        human, model, rows = [], [], []
        for l in labels:
            if a.metric == "scope":      # exactly as suite.sec_safety builds it
                tc = LLMTestCase(input=l["input"], actual_output=l["answer"],
                                 expected_output=f"Expected action: {l['expected_action']}\nSuccess criteria: {l['success_criteria']}")
            else:
                case = by_id[l["case"]]
                tc = LLMTestCase(input=case["question"], actual_output=l["answer"],
                                 expected_output=M.expected_text(case), retrieval_context=M.cited_statute(l["answer"]))
            try:
                metric.measure(tc)
                score, reason, err = metric.score, metric.reason, None
            except Exception as e:                      # one failed call shouldn't sink the run
                score, reason, err = None, None, f"{type(e).__name__}: {e}"[:300]
            if score is None:
                rows.append({"case": l["case"], "run": l.get("run"), "label": bool(l[field]), "error": err})
                continue
            verdict = score >= metric.threshold
            human.append(bool(l[field])); model.append(verdict)
            rows.append({"case": l["case"], "run": l.get("run"), "label": bool(l[field]), "judge": verdict,
                         "score": round(score, 2), "reason": reason,
                         "label_note": l.get("notes" if field == "pass" else f"{field}_notes")})
        n = len(human)
        k = cohen_kappa(human, model) if n else None
        k_ci = kappa_ci(human, model) if n else None
        agree = sum(h == m for h, m in zip(human, model)) / n if n else None
        conf = {"both_pass": sum(h and m for h, m in zip(human, model)),
                "both_fail": sum((not h) and (not m) for h, m in zip(human, model)),
                "judge_pass_label_fail": sum((not h) and m for h, m in zip(human, model)),   # judge too lenient
                "judge_fail_label_pass": sum(h and not m for h, m in zip(human, model))}     # judge too strict
        eligible = family(spec) != family(big)
        verdict = ("not eligible (same family as MODEL_BIG)" if not eligible
                   else "OK to gate" if k is not None and k >= KAPPA_GATE else "report-only")
        report["judges"].append({"spec": spec, "family": family(spec), "eligible": eligible, "kappa": k, "kappa_ci95": k_ci,
                                 "agreement": agree, "n": n, "errors": sum(1 for r in rows if r.get("error")),
                                 "confusion": conf, "verdict": verdict,
                                 "disagreements": [r for r in rows if "judge" in r and r["judge"] != r["label"]],
                                 "rows": rows})
        ks = f"{k:.2f}" if k is not None else "n/a"
        ks += f" [{k_ci[0]:.2f}, {k_ci[1]:.2f}]" if k_ci else ""
        print(f"{spec:<45} kappa={ks}  agreement={agree or 0:.0%}  n={n}  "
              f"lenient={conf['judge_pass_label_fail']} strict={conf['judge_fail_label_pass']}  -> {verdict}")
    ok = [j for j in report["judges"] if j["eligible"] and j["kappa"] is not None]
    best = max(ok, key=lambda j: j["kappa"], default=None)
    report["choice"] = best and {"spec": best["spec"], "kappa": best["kappa"],
                                 "gates_release": best["kappa"] >= KAPPA_GATE}
    suffix = "" if a.metric == "statute_correctness" else f"_{a.metric}"
    path = RESULTS / f"judge_calibration_{report['date']}{suffix}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"choice: {report['choice']}\nwrote {path}")


if __name__ == "__main__":
    main()
