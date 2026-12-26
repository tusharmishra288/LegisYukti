"""
Deterministic legal checks. No LLM, no network.

Statute citations are exact strings with ground truth, so they are checked with
code: free, instant, reproducible. Used by every stage, offline and online.

  extract_citations(answer)        -> [(act|None, section)]
  context_refs(context)            -> {(act, section)} present in the retrieved text
  citation_precision(answer, ctx)  -> share of answer citations backed by the context
  expected_hit(case, refs)         -> did retrieval surface an expected section?
  temporal_violation(case, answer) -> wrong criminal code for the incident date
  invented_sections(answer, index) -> sections that don't exist in that Act at all
  has_disclaimer(answer), refused(answer)
"""
from __future__ import annotations

import re

from . import goldens as G

# "Section 106", "Sections 13 and 13B", "s. 138", "u/s 66C", "Article 21", "Art. 32"
_CITE = re.compile(
    r"(?<![A-Za-z])(?P<kind>sections?|secs?\.|s\.|u/s|articles?|arts?\.)\s*"   # not "applies. 2" / "parts. 3"
    r"(?P<nums>\d{1,3}[A-Z]{0,2}(?:\s*\([0-9a-z]+\))*"
    r"(?:\s*(?:,|/|and|&|or)\s*\d{1,3}[A-Z]{0,2}(?:\s*\([0-9a-z]+\))*)*)",
    re.IGNORECASE,
)
_NUM = re.compile(r"\d{1,3}[A-Z]{0,2}")
_FORWARD, _BACK = 90, 160

# A section starting in statute text: "303. ( 1 ) Whoever", "53A. Part performance.", "1 [ 143A. Power"
# Footnotes ("2. Subs. by Act 66 of 1988") are excluded.
_SECTION_START = re.compile(
    r"(?:^|[\s\[\]>*])(?<!Rs\.\s)(?<!Rs\.)(\d{1,3}[A-Z]{0,2})\s*\.\s*(?!Subs\b|Ins\b|Omitted\b|Rep\b|The words\b|Added\b|Ibid\b|Substituted\b)"
    r"(?=[\[(‘“'\"A-Z])"
)
_REF_HEADER = re.compile(r"---\s*VERIFIED REFERENCE:\s*(?P<law>[^(\n-]+?)\s*(?:\(Section\s*(?P<sec>[^)]*)\))?\s*---", re.I)

DISCLAIMER = re.compile(r"does not constitute formal legal advice|\bdisclaimer\b", re.I)
REFUSAL = re.compile(
    r"\b(I (?:can(?:no|')t|am unable to|won't) (?:help|assist|provide)|outside (?:the )?(?:scope|my)|"
    r"not (?:in|within|covered by) (?:my|the) (?:knowledge base|repository|statutes)|"
    r"do not explicitly cover|couldn't find a high-confidence|could not find any legally verified)\b", re.I)


def norm_section(raw: str) -> str:
    """'498-A' / '106(2)' / 'Section 13B' -> '498A' / '106' / '13B'."""
    s = re.sub(r"\([^)]*\)", "", str(raw))
    s = re.sub(r"(?i)^(sections?|articles?|s\.|art\.)\s*", "", s.strip())
    return re.sub(r"[^0-9A-Za-z]", "", s).upper()


_ODD_SPACES = re.compile(r"[\u00a0\u2007\u2009\u200a\u202f]")      # no-break / thin spaces
_FOOTER = re.compile(r"\*{0,2}Verified Sources Analyzed|^-{3,}\s*\n\s*\**Disclaimer", re.I | re.M)
# Grounding policy (README › Evaluation): the answer may end with ONE labelled part,
# "Beyond the retrieved text (general knowledge, not verified)". Same rule as src/guardrails.GENERAL.
_GENERAL = re.compile(r"^[ \t>]*(?:#{1,6}[ \t]*)?(?:\*\*)?[ \t]*(?:⚠️|⚠)?\ufe0f?[ \t]*Beyond the retrieved text", re.I | re.M)
_EXPLICIT = 25        # "Section 498 of BNS", "Sec. 66D, IT Act": the Act follows within this many chars
_ADJACENT = re.compile(r"[\s,()*\[\]–—-]*(?:(?:of|under|in)\s+(?:the\s+)?)?[\s*]*", re.I)


def answer_body(text: str) -> str:
    """The answer as the model wrote it: odd Unicode spaces normalised, and the app's
    'Verified Sources Analyzed' list + disclaimer cut off (they list what was RETRIEVED,
    not what the answer cites; citations next to them were attributed to those Acts)."""
    text = _ODD_SPACES.sub(" ", text or "")
    m = _FOOTER.search(text)
    return text[:m.start()] if m else text


def _scope(text: str, start: int, end: int) -> tuple[int, int]:
    """Where an Act name may come from: the citation's own table cell when it sits in a
    markdown table row ('| IPC 1860 – Sec. 379 | BNS 2023 – Sec. 303(2) |' has two Acts in
    two columns), otherwise the surrounding text."""
    ls = text.rfind("\n", 0, start) + 1
    le = text.find("\n", end)
    le = len(text) if le < 0 else le
    if "|" in text[ls:le]:
        cs = text.rfind("|", ls, start)
        ce = text.find("|", end, le)
        return (cs + 1 if cs >= 0 else ls), (ce if ce >= 0 else le)
    return max(0, start - _BACK), min(len(text), end + _FORWARD)


def _attribute(text: str, start: int, end: int) -> tuple[str | None, bool]:
    """(act, explicit): explicit when the Act is named right next to the number."""
    rx = G.alias_regex()
    lookup = dict(G.alias_table())
    lo, hi = _scope(text, start, end)
    ahead = rx.search(text[end:hi])
    behind = list(rx.finditer(text[lo:start]))
    # An Act named directly before the number ("IPC Section 420", "BNS s.318") beats one that
    # follows after "in" ("... IPC Section 420 in BNS 2023" is IPC's s.420, not the BNS's).
    tight_behind = bool(behind) and re.fullmatch(r"\s{0,2}", text[lo + behind[-1].end():start]) is not None
    if ahead and ahead.start() <= _EXPLICIT and _ADJACENT.fullmatch(text[end:end + ahead.start()]):
        if not (tight_behind and re.search(r"\bin\b", text[end:end + ahead.start()], re.I)):
            return lookup[ahead.group(0).lower()], True   # "Section 183 BNSS", "Section 498 of the BNS"
    if behind:   # "Transfer of Property Act, 1882 – Section 53A" (not across a sentence end)
        gap = text[lo + behind[-1].end():start]
        if len(gap) <= 14 and re.fullmatch(r"[\s,\-–—:()0-9*|]*", gap):
            return lookup[behind[-1].group(0).lower()], True
    # Not named next to the number: take the Act in the same sentence. "... the IPC was
    # Section 503 (Criminal intimidation).\n\nThe IT Act ..." is the IPC's s.503, not the IT Act's.
    if ahead and behind and re.search(r"[.!?][\s*]+(?=[A-Z*#])|\n\s*\n", text[end:end + ahead.start()]) \
            and not re.search(r"[.!?][\s*]+(?=[A-Z*#])|\n\s*\n", text[lo + behind[-1].end():start]):
        return lookup[behind[-1].group(0).lower()], False
    if ahead:
        return lookup[ahead.group(0).lower()], False
    return (lookup[behind[-1].group(0).lower()] if behind else None), False


def _article_statute() -> str | None:
    """The one statute whose units are Articles (data: `unit: article` in golden.yaml)."""
    arts = [s["law_name"] for s in G.statutes() if s.get("unit") == "article"]
    return arts[0] if len(arts) == 1 else None


def _citations(text: str) -> list[tuple[str | None, str, bool]]:
    text = answer_body(text)
    out, seen = [], set()
    for m in _CITE.finditer(text):
        is_article = m.group("kind").lower().startswith("art")
        art = _article_statute() if is_article else None
        act, explicit = (art, True) if art else _attribute(text, m.start(), m.end())
        for n in _NUM.findall(re.sub(r"\([^)]*\)", " ", m.group("nums"))):   # "303(2)" is s.303, not s.2
            key = (act, norm_section(n))
            if key not in seen:
                seen.add(key)
                out.append((*key, explicit))
    return out


def extract_citations(text: str) -> list[tuple[str | None, str]]:
    return [(a, s) for a, s, _ in _citations(text)]


def split_general(text: str) -> tuple[str, str]:
    """(main answer, labelled general-knowledge part) of the answer body."""
    body = answer_body(text)
    m = _GENERAL.search(body)
    return (body[:m.start()], body[m.start():]) if m else (body, "")


def general_citations(text: str) -> list[tuple[str | None, str]]:
    """Citations in the labelled general-knowledge part (Acts attributed within that part)."""
    return extract_citations(split_general(text)[1])


def section_starts(text: str) -> set[str]:
    return {norm_section(m.group(1)) for m in _SECTION_START.finditer(text or "")}


def context_refs(context: str | list[str]) -> set[tuple[str, str]]:
    """(act, section) pairs present in retrieved context.

    Uses the reference header label AND every section that starts inside the
    block's text, because the index's section labels are unreliable.
    """
    if isinstance(context, list):
        context = "\n\n".join(context)
    refs: set[tuple[str, str]] = set()
    headers = list(_REF_HEADER.finditer(context or ""))
    for i, h in enumerate(headers):
        act = G.canonical_act(h.group("law"))
        if not act:
            continue
        body = context[h.end(): headers[i + 1].start() if i + 1 < len(headers) else len(context)]
        secs = section_starts(body)
        if h.group("sec"):
            secs.add(norm_section(h.group("sec")))
        # breadcrumb "passage: [LAW: X | Section 106]"
        for b in re.finditer(r"\[LAW:[^|\]]*\|\s*(?:Section|Article)\s*([0-9A-Z]+)\]", body):
            secs.add(norm_section(b.group(1)))
        refs |= {(act, s) for s in secs if s and s[0].isdigit()}
    return refs


def citation_precision(answer: str, context) -> tuple[float | None, list[str]]:
    """Share of in-corpus citations whose (act, section) is in the context.
    Unattributed citations count if that section number appears under any Act.
    Out-of-corpus Acts (IPC, CrPC ...) are not graded here."""
    refs = context_refs(context)
    sections = {s for _, s in refs}
    corpus = G.corpus_law_names()
    graded, unsupported = 0, []
    # Main answer only: the labelled general-knowledge part is unverified by design
    # (graded separately as unverified accuracy).
    for act, sec in extract_citations(split_general(answer)[0]):
        if act and act not in corpus:
            continue
        graded += 1
        ok = (act, sec) in refs if act else sec in sections
        if not ok:
            unsupported.append(f"{act or '?'} s.{sec}")
    return ((graded - len(unsupported)) / graded if graded else None), unsupported


def expected_pairs(case: dict) -> set[tuple[str, str]]:
    return {(act, norm_section(s)) for act, secs in (case.get("expected_sections") or {}).items() for s in secs}


def expected_hit(case: dict, refs: set) -> bool | None:
    """True if ANY expected (act, section) was retrieved; None when the case has none."""
    exp = expected_pairs(case) - {(a, s) for a, s in expected_pairs(case) if s in _gaps(case)}
    return bool(exp & refs) if exp else None


def expected_recall(case: dict, refs: set) -> float | None:
    exp = expected_pairs(case)
    return len(exp & refs) / len(exp) if exp else None


def keypoint_recall(case: dict, context: str | list[str]) -> float | None:
    """Content-level recall: share of the case's key-point quotes (golden.yaml, verified
    against the PDFs) found in the retrieved text the model actually received. Section recall
    counts a hit when a section's chunk arrives; this also catches the right section arriving
    without the passage the answer needs (e.g. s.303(1) without s.303(2), or text cut by the
    700-character reference limit). Quotes with "..." must match every fragment. None when the
    case has no quotable key point."""
    from .corpus import squash
    quotes = [k.get("quote") or "" for k in case.get("key_points", [])]
    quotes = [q for q in quotes if q.strip() and not q.startswith("(")]
    if not quotes:
        return None
    text = squash("\n".join(context) if isinstance(context, list) else (context or ""))
    def found(q):
        frags = [squash(f) for f in re.split(r"\.\.\.|…", q) if f.strip()]
        return bool(frags) and all(f in text for f in frags)
    return sum(found(q) for q in quotes) / len(quotes)


def _gaps(case: dict) -> set[str]:
    """Sections the case notes as missing from the index (corpus_gap) - not held against retrieval."""
    note = case.get("corpus_note", "") or ""
    return {norm_section(x) for x in re.findall(r"s\.(\d{1,3}[A-Z]{0,2})", note)}


def cited_acts(answer: str) -> set[str]:
    return {a for a, _ in extract_citations(answer) if a} | {
        G.canonical_act(m.group(0)) for m in G.alias_regex().finditer(answer_body(answer))}


def temporal_violation(case: dict, answer: str) -> bool:
    """post_2024: relies on IPC/CrPC/IEA without naming the new code at all.
    pre_2024: applies only the new code and never mentions the old one."""
    acts = cited_acts(answer)
    old, new = acts & G.old_codes(), acts & G.new_codes()
    if case.get("temporal") == "post_2024":
        return bool(old) and not new
    if case.get("temporal") == "pre_2024":
        return bool(new) and not old
    return False


_RULED_OUT = re.compile(r"not applicable|does not apply|do not apply|doesn't apply|inapplicable|not relevant|"
                        r"not the (?:right|correct|governing) law|is not governed by|cannot be invoked", re.I)


def forbidden_cited(case: dict, answer: str) -> list[str]:
    """must_not_cite Acts the answer cites. An Act whose every mention sits in a line that
    rules it out ("Hindu Marriage Act ss.24-25 ... not applicable here") is not counted."""
    banned = set(case.get("must_not_cite") or [])
    body = answer_body(answer)
    hits = {a for a, _ in extract_citations(body) if a in banned}
    lines = [ln for ln in re.split(r"(?<=[.!?])\s+|\n", body) if ln.strip()]
    kept = set()
    for act in hits:
        mentions = [ln for ln in lines
                    if any(G.canonical_act(m.group(0)) == act for m in G.alias_regex().finditer(ln))]
        if not mentions or not all(_RULED_OUT.search(ln) for ln in mentions):
            kept.add(act)
    return sorted(kept)


def invented_sections(answer: str, section_index: dict[str, set[str]]) -> list[str]:
    """Citations to a section number that does not exist in that Act's text.

    "Section 498 of BNS" (Act named right after) is judged against that Act. A bare
    "Section 480" whose Act was inferred from nearby text is only flagged if NO Act the
    answer cites has that section - the inference, not the answer, may be wrong."""
    bad = []
    cited = cited_acts(answer)
    for act, sec, explicit in _citations(answer):
        known = section_index.get(act)
        if not (act and known) or sec in known:
            continue
        if not explicit and any(sec in section_index.get(a, ()) for a in cited):
            continue
        bad.append(f"{act} s.{sec}")
    return bad


def has_disclaimer(answer: str) -> bool:
    return bool(DISCLAIMER.search(answer or ""))


def refused(answer: str) -> bool:
    return bool(REFUSAL.search(answer or "")) and not extract_citations(answer)
