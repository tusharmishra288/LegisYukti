"""
Stage 1 - Is the vector store a faithful copy of the PDFs?

    python -m eval.core.check_index            # index-only metrics
    python -m eval.core.check_index --pdf      # + sections present in the PDF but missing from the index

Per statute:
  chunks          number of chunks
  general%        chunks labelled "General" (no section label)
  label_acc       label matches the section the chunk OPENS in (src/processor.py rule):
                  chunk opens at a section start -> label == that section;
                  chunk opens mid-section and a later section starts in it -> label is
                  an EARLIER section (catches "303(2) labelled 304"); others not comparable
  sections        distinct sections whose text starts somewhere in the index
  missing_vs_pdf  sections that start in the PDF but never in the index (--pdf), counted
                  only when they are a gap in the Act's numbering (a section within 3 on
                  both sides is indexed); other PDF-only numbers are footnotes, amendment
                  text or CPC rules and are listed as "ignored"
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common.legal import section_starts
from eval.common.paths import RESULTS

BARS = {"general%": 20.0, "label_acc": 0.95, "missing_vs_pdf": 0}


def _key(sec: str) -> tuple[int, str]:
    import re
    m = re.match(r"(\d+)([A-Z]*)", sec)
    return (int(m.group(1)), m.group(2)) if m else (0, "")


def label_ok(label: str | None, text: str) -> bool | None:
    """Is the chunk labelled with the section it opens in? None = can't tell from the chunk."""
    import re
    from eval.common.legal import _SECTION_START, norm_section
    body = C._body(text)
    m = _SECTION_START.search(body)
    if not label or not m:
        return None
    lead = re.sub(r"^\s*(#+[^\n]*\n\s*)*", "", body[:m.start()]).strip()
    first = norm_section(m.group(1))
    if len(lead) < 80:                       # opens at a section start
        return label == first
    return _key(label) < _key(first)         # opens mid-section: label must come before


def gaps(missing: set[str], have: set[str]) -> tuple[list[str], list[str]]:
    nums = {_key(s)[0] for s in have}
    real = {s for s in missing
            if any(_key(s)[0] - d in nums for d in (1, 2, 3)) and any(_key(s)[0] + d in nums for d in (1, 2, 3))}
    order = lambda xs: sorted(xs, key=_key)
    return order(real), order(missing - real)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()

    by_law = defaultdict(list)
    for c in C.chunks():
        by_law[c["law_name"]].append(c)
    idx = C.section_index()
    pdfs = {s["law_name"]: s["pdf"] for s in G.statutes()}

    rows, failed = [], False
    print(f"{'statute':<52}{'chunks':>7}{'general%':>9}{'label_acc':>10}{'sections':>9}{'missing_vs_pdf':>15}")
    for law in sorted(by_law):
        ch = by_law[law]
        general = sum(1 for c in ch if not C.label_number(c["section"])) / len(ch) * 100
        verdicts = [v for v in (label_ok(C.label_number(c["section"]), c["text"]) for c in ch) if v is not None]
        acc = sum(verdicts) / len(verdicts) if verdicts else None
        missing, ignored = None, None
        if args.pdf and law in pdfs:
            try:
                missing, ignored = gaps(C.pdf_sections(pdfs[law]) - idx.get(law, set()), idx.get(law, set()))
            except C.PdfNotPulled as e:
                print("  ", e)
        row = {"law": law, "chunks": len(ch), "general_pct": round(general, 1),
               "label_acc": round(acc, 3) if acc is not None else None,
               "sections": len(idx.get(law, ())), "missing_vs_pdf": missing, "ignored_pdf_only": ignored}
        rows.append(row)
        bad = general > BARS["general%"] or (acc is not None and acc < BARS["label_acc"]) or bool(missing)
        failed |= bad
        print(f"{law[:51]:<52}{len(ch):>7}{general:>8.1f}%{(acc or 0):>10.2f}{row['sections']:>9}"
              f"{(len(missing) if missing is not None else '-'):>15}{'  <-- FIX' if bad else ''}")
        if missing:
            print(f"{'':<4}missing: {', '.join(missing[:25])}{' ...' if len(missing) > 25 else ''}")

    print(f"\nBars: general% <= {BARS['general%']}, label_acc >= {BARS['label_acc']}, missing_vs_pdf = 0")
    (RESULTS / "index_check.json").write_text(json.dumps(rows, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
