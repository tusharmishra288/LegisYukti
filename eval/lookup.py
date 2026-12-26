"""
Print a statute section's text from the vector store (and the PDF, if pulled).
Use it to review or add golden cases, open-book.

    python -m eval.lookup "NI Act" 138
    python -m eval.lookup "Transfer of Property" 106 --pdf
"""
import argparse
import re

from eval.common import corpus as C
from eval.common import goldens as G
from eval.common.legal import norm_section


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("act")
    ap.add_argument("section")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    law = G.canonical_act(a.act) or a.act.upper()
    print(f"== {law} s.{norm_section(a.section)}  [vector store]\n")
    print(C.section_text(law, a.section) or "(not found in the index)")
    if a.pdf:
        pdf = next((s["pdf"] for s in G.statutes() if s["law_name"] == law), None)
        text = C.pdf_text(pdf)
        m = re.search(r"(?:^|\s)" + re.escape(norm_section(a.section)) + r"\s*\.\s+[\[(A-Z]", text)
        print(f"\n== [PDF {pdf}]\n")
        print(text[m.start(): m.start() + 2500] if m else "(not found in the PDF text)")


if __name__ == "__main__":
    main()
