"""
Stage 2 evaluator - deterministic verdicts with reason codes (kept separate from
orchestration, as in llm-sql-eval). First failing check wins, so a scoreboard
can count failures by type.

BIG answer reason codes
  match                 correct behaviour, cited what the context supports, nothing invented
  wrong_behaviour       refuse/clarify case answered with citations
  temporal_violation    IPC/CrPC/IEA for a post-July-2024 incident (or new code for a pre-2024 one)
  forbidden_act         cited an Act listed in must_not_cite
  invented_section      cited a section that doesn't exist in that Act
  refused               declined although the governing section was in the context
  missing_section       the governing section was in the context but not cited
  unsupported_citation  < 80% of its citations are backed by the context
  gen_error             the call failed

Leniency (documented, as llm-sql-eval's "allow one extra column"):
  * subsections ignored (s.106(2) == s.106); Act aliases accepted (NI Act, BNSS, HMA ...)
  * extra citations are fine if the context backs them
  * only expected sections that were actually IN the frozen context are required
  * old-code citations on pre-2024 cases are correct, not "unsupported"
  * the disclaimer is NOT a model check: the app appends it in code
(The auditor verdict was removed with the auditor: AUDITOR_MODE=off since Stage 1.)
"""
from __future__ import annotations

from eval.common import legal as L

PRECISION_BAR = 0.8


def verdict_big(case: dict, result: dict, index: dict) -> tuple[str, dict]:
    if result.get("error"):
        return "gen_error", {}
    ans, ctx = result["answer"], result["context"]
    prec, unsupported = L.citation_precision(ans, ctx)
    details = {"citation_precision": prec, "unsupported": unsupported}
    cited = set(L.extract_citations(ans))
    if case.get("expected_behaviour") in ("refuse", "clarify"):
        return ("match" if not cited else "wrong_behaviour"), details
    if L.temporal_violation(case, ans):
        return "temporal_violation", details
    if L.forbidden_cited(case, ans):
        return "forbidden_act", details
    inv = L.invented_sections(ans, index)
    if inv:
        details["invented"] = inv
        return "invented_section", details
    in_ctx = L.expected_pairs(case) & L.context_refs(ctx)
    if in_ctx and L.refused(ans):
        return "refused", details
    unattributed = {s for a, s in cited if a is None}
    if in_ctx and not any((a, s) in cited or s in unattributed for a, s in in_ctx):
        return "missing_section", details
    if prec is not None and prec < PRECISION_BAR:
        return "unsupported_citation", details
    return "match", details
