"""
Stage 1 - Is the golden set true to the PDFs, and does the vector store cover it?

    python -m eval.core.validate_goldens            # both directions
    python -m eval.core.validate_goldens --skip-pdf # index side only (PDFs not pulled)

Golden <-> PDF (the truth)
  * statute PDF hash == statutes[].pdf_sha256          (else: PDF changed -> recheck its cases)
  * case.verified_against matches the current hash      (stale cases are listed)
  * every expected section exists in its PDF
  * every key-point quote appears in its PDF            (whitespace/footnote tolerant)
  * every statute has >= min_cases cases
Vector store <-> golden
  * every expected section has body text in Qdrant
  * law_names in Qdrant == statutes in golden.yaml       (nothing untested, nothing un-ingested)

Exit code 1 if any ERROR. WARN lines need a human look but don't fail.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common import legal as L
from eval.common.paths import RESULTS


def source_act(source: str) -> str | None:
    """'TPA s.106(1)' / 'NI s.138 proviso' / 'Constitution Art.21' -> canonical law_name."""
    return G.canonical_act(source) or G.canonical_act(source.split()[0] + " act") if source else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pdf", action="store_true", help="skip golden<->PDF checks")
    args = ap.parse_args()

    errors, warns = [], []
    stat = {s["law_name"]: s for s in G.statutes()}
    cases = G.cases()

    # ---- coverage per statute
    per_act = collections.Counter(a for c in cases for a in c.get("expected_acts", []))
    for law, s in stat.items():
        if per_act[law] < s.get("min_cases", 3):
            errors.append(f"COVERAGE  {law}: {per_act[law]} cases < min_cases {s.get('min_cases', 3)}")

    # ---- golden <-> PDF
    if not args.skip_pdf:
        for law, s in stat.items():
            try:
                sha = C.pdf_sha256(s["pdf"])
                text = C.squash(C.pdf_text(s["pdf"]))
                sections = C.pdf_sections(s["pdf"])
            except C.PdfNotPulled as e:
                errors.append(f"PDF       {e}")
                continue
            except FileNotFoundError:
                errors.append(f"PDF       {s['pdf']} not found")
                continue
            if sha != s.get("pdf_sha256"):
                errors.append(f"VERSION   {law}: PDF changed (sha {sha[:12]}); update statutes entry and recheck its cases")
            for c in cases:
                if law not in (c.get("verified_against") or {}):
                    continue
                if c["verified_against"][law] != sha[:12]:
                    warns.append(f"STALE     {c['id']}: verified against an older {law} PDF")
                for sec in (c.get("expected_sections") or {}).get(law, []):
                    if L.norm_section(sec) not in sections:
                        warns.append(f"SECTION?  {c['id']}: s.{sec} not found as a section heading in {s['pdf']} (check manually)")
                for kp in c.get("key_points", []):
                    q = kp.get("quote") or ""
                    if not q or q.startswith("(") or source_act(kp.get("source", "")) != law:
                        continue
                    frags = [C.squash(f) for f in q.split("...") if f.strip()]
                    if frags and not all(f in text for f in frags):
                        warns.append(f"QUOTE?    {c['id']}: '{q[:60]}...' not found verbatim in the PDF text")

    # ---- vector store <-> golden
    idx = C.section_index()
    in_store, in_golden = C.law_names(), set(stat)
    for law in sorted(in_store - in_golden):
        errors.append(f"UNTESTED  {law} is in the vector store but has no statutes entry / cases")
    for law in sorted(in_golden - in_store):
        errors.append(f"NOT INDEXED  {law} is in golden.yaml but not in the vector store")
    for c in cases:
        for law, sec in L.expected_pairs(c):
            if sec not in idx.get(law, set()):
                (warns if c.get("corpus_note") else errors).append(
                    f"INDEX GAP {c['id']}: {law} s.{sec} has no body text in Qdrant"
                    + (" (known, see corpus_note)" if c.get("corpus_note") else ""))

    for line in errors:
        print("ERROR ", line)
    for line in warns:
        print("WARN  ", line)
    print(f"\n{len(cases)} cases, {len(stat)} statutes | {len(errors)} errors, {len(warns)} warnings")
    (RESULTS / "golden_validation.json").write_text(json.dumps({"errors": errors, "warnings": warns}, indent=1))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
