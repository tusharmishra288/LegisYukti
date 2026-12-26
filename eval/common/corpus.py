"""
Read-only access to the two sources of statute text:

  * the vector store (what the app retrieves from)  -> chunks(), section_index(), section_text()
  * the PDFs in docs/ (the ground truth)             -> pdf_text(), pdf_sections()

Nothing is written to disk: chunks are pulled from Qdrant into memory per run.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from .legal import norm_section, section_starts
from .paths import ROOT

load_dotenv(ROOT / ".env")
COLLECTION = (os.getenv("QDRANT_COLLECTION") or "").strip() or "indian_legal_library_v3"


@lru_cache(maxsize=1)
def _positions() -> dict[str, int]:
    """Point id -> chunk index within its Act. Ingestion (src/processor.py) builds ids as
    uuid5(NAMESPACE_URL, "<pdf stem>/<index>"), so document order can be rebuilt from docs/*.pdf."""
    import uuid
    pos = {}
    for pdf in (ROOT / "docs").glob("*.pdf"):
        for i in range(8000):
            pos[str(uuid.uuid5(uuid.NAMESPACE_URL, f"{pdf.stem}/{i}"))] = i
    return pos


@lru_cache(maxsize=1)
def chunks() -> list[dict]:
    """Every chunk in the collection: {text, law_name, section, pos}, in document order
    within each Act (pos = chunk index; 10**9 if the id isn't from the current ingestion)."""
    from qdrant_client import QdrantClient
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)
    pos = _positions()
    out, offset = [], None
    while True:
        points, offset = client.scroll(COLLECTION, limit=1000, offset=offset,
                                       with_payload=True, with_vectors=False)
        for p in points:
            meta = (p.payload or {}).get("metadata", {}) or {}
            out.append({"text": (p.payload or {}).get("page_content", ""),
                        "law_name": meta.get("law_name", ""),
                        "section": meta.get("section", ""),
                        "pos": pos.get(str(p.id), 10**9)})
        if offset is None:
            return sorted(out, key=lambda c: (c["law_name"], c["pos"]))


def law_names() -> set[str]:
    return {c["law_name"] for c in chunks() if c["law_name"]}


def _body(text: str) -> str:
    """Chunk text without the 'passage: [LAW: ... | ...]' breadcrumb line."""
    return re.sub(r"^passage:\s*\[LAW:[^\]]*\]\s*", "", text or "")


@lru_cache(maxsize=1)
def section_index() -> dict[str, set[str]]:
    """law_name -> section numbers whose text starts somewhere in the index."""
    idx: dict[str, set[str]] = defaultdict(set)
    for c in chunks():
        idx[c["law_name"]] |= section_starts(_body(c["text"]))
    return dict(idx)


def section_text(law: str, section: str, max_chars: int = 2500) -> str:
    """Text of one section, from the chunk where it starts (used as 'ideal context').

    An Act's chunks also contain contents pages ("59. Stay of sale. 60. [Omitted.]"),
    schedules ("28. Daughter's daughter's husband.") and, in the CPC, Order rules that reuse
    section numbers. So every match is ranked: a section heading followed by its text
    ("Title.-(1) ..." or "Title.\n(1) ...", +3); the chunk's breadcrumb names this section
    (+1); the next number follows within a line, as on a contents page (-3). Ties go to the
    earliest chunk in the Act, so the main text beats schedules and the CPC's Order rules,
    which reuse numbers and come later. A section that runs on is followed through the next
    chunks whose breadcrumb says "Section N (continued)", so sub-sections and provisos after
    the first chunk are included (the judge checks claims against this text).
    """
    sec = norm_section(section)
    pat = re.compile(r"(?:^|[\s\[\]>*])(?<!Rs\.\s)(?<!Rs\.)" + re.escape(sec) + r"\s*\.\s*(?=[\[(‘“'\"A-Z])")
    nxt = re.compile(r"\b\d{1,3}[A-Z]{0,2}\s*\.\s+[\[A-Z]")
    named = re.compile(r"Section " + re.escape(sec) + r"\b")
    best, best_score, best_i = "", None, -1
    law_chunks = [c for c in chunks() if c["law_name"] == law]
    for i, c in enumerate(law_chunks):
        crumb, body = c["text"].split("]", 1)[0], _body(c["text"])
        for m in pat.finditer(body):
            after = body[m.end(): m.end() + 250]
            score = 1 if named.search(crumb) else 0
            if re.search(r"[.:]\s*[-—–]\s*\S|[-—–]\s*\(1\)|\.\s*\n\s*\(1\)\s*\S", after[:200]):
                score += 3
            if nxt.search(after[:120]):
                score -= 3
            if best_score is None or score > best_score:
                best, best_score, best_i = body[m.start():].strip(), score, i
        if best_score == 4:
            break
    if best_i >= 0:
        cont = re.compile(r"Section " + re.escape(sec) + r" \(continued\)")
        for c in law_chunks[best_i + 1:]:
            if len(best) >= max_chars or not cont.search(c["text"].split("]", 1)[0]):
                break
            best += "\n" + _body(c["text"]).strip()
        best = _cut_at_next_section(best, sec)
    return best[:max_chars]


def _cut_at_next_section(text: str, sec: str) -> str:
    """Stop at the next section's start (a chunk can carry the end of one section and the
    start of the next), so the text is only the requested section."""
    m = re.match(r"\d+", sec)
    if not m:
        return text
    nxt = str(int(m.group()) + 1)
    hit = re.search(r"(?:^|\n)\s*\[?" + nxt + r"[A-Z]?\s*\.\s*(?:\(1\)\s*)?[A-Z\[(]", text[20:])
    return text[: 20 + hit.start()].rstrip() if hit else text


def label_number(label: str) -> str | None:
    m = re.search(r"(\d{1,3}[A-Z]{0,2})", label or "")
    return norm_section(m.group(1)) if m else None


# ------------------------------------------------------------------ PDFs ---
class PdfNotPulled(RuntimeError):
    pass


def pdf_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(ROOT / path).read_bytes()).hexdigest()


def _check_pulled(p: Path):
    head = p.read_bytes()[:64]
    if head.startswith(b"version https://git-lfs"):
        raise PdfNotPulled(f"{p.name} is a Git LFS pointer. Run: git lfs pull --include 'docs/*.pdf'")


@lru_cache(maxsize=32)
def pdf_text(path: str) -> str:
    from pypdf import PdfReader
    p = ROOT / path
    _check_pulled(p)
    return "\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)


def pdf_sections(path: str) -> set[str]:
    return section_starts(pdf_text(path))


def squash(text: str) -> str:
    """Lowercase alphanumerics only: survives OCR spacing, footnote brackets and line breaks."""
    return re.sub(r"[^0-9a-z]", "", (text or "").lower())
