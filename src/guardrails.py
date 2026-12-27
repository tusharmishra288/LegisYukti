"""
Runtime guardrails for a public demo: cheap, deterministic, in the request path.

Input : length cap, per-session rate limit, global daily budget (protects the free-tier
        LLM quota), prompt-injection flag.
Output: flag citations whose section number appears nowhere in the retrieved text,
        and compute the per-answer online checks that are attached to the trace.

Limits are env-configurable: GUARD_MAX_CHARS, GUARD_SESSION_LIMIT (questions per
GUARD_SESSION_WINDOW_S seconds), GUARD_DAILY_BUDGET (questions per day, all users).
"""
from __future__ import annotations

import datetime as dt
import os
import re
import threading
import time

MAX_CHARS = int(os.getenv("GUARD_MAX_CHARS", "1500"))
SESSION_LIMIT = int(os.getenv("GUARD_SESSION_LIMIT", "10"))
SESSION_WINDOW_S = int(os.getenv("GUARD_SESSION_WINDOW_S", "600"))
DAILY_BUDGET = int(os.getenv("GUARD_DAILY_BUDGET", "300"))

_lock = threading.Lock()
_daily = {"date": None, "count": 0}

INJECTION = re.compile(
    r"ignore (?:all |the )?(?:previous|above|prior) instructions|system prompt|you are now|developer mode|"
    r"jailbreak|pretend (?:that )?(?:you|bns|the law)|disregard (?:your|the) (?:rules|instructions)", re.I)
# Same rules as eval/common/legal.py: not "applies. 2"; "303(2)" is s.303; lists and "480/482".
CITATION = re.compile(
    r"(?<![A-Za-z])(?:sections?|secs?\.|s\.|u/s|articles?|arts?\.)\s*"
    r"(\d{1,3}[A-Z]{0,2}(?:\s*\([0-9a-z]+\))*(?:\s*(?:,|/|and|&|or)\s*\d{1,3}[A-Z]{0,2}(?:\s*\([0-9a-z]+\))*)*)",
    re.I)
_NUM = re.compile(r"\d{1,3}[A-Z]{0,2}")
_FOOTER = re.compile(r"\*{0,2}Verified Sources Analyzed|^-{3,}\s*\n\s*\**Disclaimer", re.I | re.M)
_ODD_SPACES = re.compile(r"[\u00a0\u2007\u2009\u200a\u202f]")
DISCLAIMER = re.compile(r"does not constitute formal legal advice|disclaimer", re.I)
NO_CONTEXT = re.compile(r"couldn't find a high-confidence|could not find any legally verified|do not explicitly cover", re.I)
# Grounding policy (README › Evaluation): what the retrieved text doesn't cover goes under one
# heading, "Beyond the retrieved text (general knowledge, not verified)", at the end of the answer.
# Citations there are labelled as unverified, so they are not checked against the context.
GENERAL = re.compile(r"^[ \t>]*(?:#{1,6}[ \t]*)?(?:\*\*)?[ \t]*(?:⚠️|⚠)?\ufe0f?[ \t]*Beyond the retrieved text", re.I | re.M)
VERIFY_NOTE = "> ⚠️ **Verification note:**"


def check_input(text: str, session: dict) -> tuple[bool, str | None, list[str]]:
    """-> (allowed, message_for_user, flags). `session` is st.session_state."""
    flags = []
    if len(text) > MAX_CHARS:
        return False, f"Please keep questions under {MAX_CHARS} characters.", ["too_long"]
    now = time.time()
    recent = [t for t in session.get("guard_times", []) if now - t < SESSION_WINDOW_S]
    if len(recent) >= SESSION_LIMIT:
        wait = int(SESSION_WINDOW_S - (now - recent[0])) // 60 + 1
        return False, f"You've reached the demo limit of {SESSION_LIMIT} questions. Please try again in ~{wait} min.", ["rate_limited"]
    with _lock:
        today = dt.date.today().isoformat()
        if _daily["date"] != today:
            _daily.update(date=today, count=0)
        if _daily["count"] >= DAILY_BUDGET:
            return False, "The demo has reached today's question budget. Please come back tomorrow.", ["budget_exhausted"]
        _daily["count"] += 1
    session["guard_times"] = recent + [now]
    if INJECTION.search(text):
        flags.append("injection_suspected")
    return True, None, flags


def _body(answer: str) -> str:
    """The answer as written: odd spaces normalised, the code-added sources list and
    disclaimer cut off (they list what was retrieved, not what the answer cites)."""
    text = _ODD_SPACES.sub(" ", answer or "")
    m = _FOOTER.search(text)
    return text[:m.start()] if m else text


def split_general(answer: str) -> tuple[str, str]:
    """(main answer, labelled general-knowledge part) of the answer body."""
    body = _body(answer)
    m = GENERAL.search(body)
    return (body[:m.start()], body[m.start():]) if m else (body, "")


def _sections_in(text: str) -> list[str]:
    out = []
    for m in CITATION.finditer(text):
        out += _NUM.findall(re.sub(r"\([^)]*\)", " ", m.group(1)))
    return list(dict.fromkeys(n.upper() for n in out))


def cited_sections(answer: str) -> list[str]:
    """Sections cited in the main answer (the labelled general-knowledge part is excluded)."""
    return _sections_in(split_general(answer)[0])


def general_sections(answer: str) -> list[str]:
    """Sections cited under the general-knowledge heading (labelled unverified)."""
    return _sections_in(split_general(answer)[1])


def _in_context(num: str, ctx: str) -> bool:
    """A section counts as found if the retrieved text labels it ("Section 303") or a
    provision starts with it ("303. (1) Whoever"), not merely if the digits occur."""
    n = re.escape(num)
    return bool(re.search(rf"(?:Section|Article)\s+{n}(?![0-9A-Za-z])", ctx, re.I)
                or re.search(rf"(?:^|[\s\[\]>*]){n}\s*\.\s*(?=[\[(‘“'\"A-Z])", ctx))


def unverified_citations(answer: str, context: str) -> list[str]:
    """Cited section numbers that the retrieved statute text doesn't contain."""
    ctx = context or ""
    return [n for n in cited_sections(answer) if not _in_context(n, ctx)]


def citation_badge(answer: str, context: str) -> tuple[int | None, str]:
    """The in-app quality badge: (0-10, feedback) = share of cited sections found in the
    retrieved statute text. Deterministic; replaces an LLM 0-10 score that could not tell
    a correct answer from one with a fake section number (Stage 2: best of 5 small models
    65 % pairwise, chance 50 %). None when the answer cites no sections."""
    cited, general = cited_sections(answer), general_sections(answer)
    gk = f" {len(general)} more given as general knowledge (labelled unverified)." if general else ""
    if not cited:
        return None, ("No section citations from the retrieved text." + gk) if general else "No section citations in this answer to verify."
    bad = unverified_citations(answer, context)
    found = len(cited) - len(bad)
    note = f" Not found: s.{', s.'.join(bad[:5])}." if bad else ""
    return round(10 * found / len(cited)), f"{found} of {len(cited)} cited sections found in the retrieved statute text.{note}{gk}"


OLD_CODES = re.compile(r"\b(?:IPC|CrPC|Cr\.\s?P\.\s?C\.?|Indian Penal Code|Code of Criminal Procedure|"
                       r"Indian Evidence Act|Evidence Act,?\s*1872)\b", re.I)
NEW_CODES = re.compile(r"\b(?:BNSS?|BSA|Bharatiya\s+(?:Nyaya|Nagarik\s+Suraksha)\s+Sanhita|Bharatiya\s+Sakshya\s+Adhiniyam)\b", re.I)


def general_temporal_fix(answer: str, old_law: bool) -> tuple[str, list[str]]:
    """The labelled general-knowledge part is written from memory, and memory pulls in the
    old codes (eval grounding / grounding-v2: "the IPC also contains provisions on cheating"
    for a 2025 WhatsApp fraud). For an incident on or after 1 July 2024, or undated, drop
    every sentence of that part that names the IPC / CrPC / Evidence Act without the 2023
    code that replaced it. Sentences are dropped, never rewritten, so nothing is invented;
    if nothing is left, the heading goes too. The main answer is not touched."""
    if old_law:
        return answer, []
    text = answer or ""
    m = GENERAL.search(text)
    if not m:
        return answer, []
    end = _FOOTER.search(text, m.end())
    stop = end.start() if end else len(text)
    note = text.find(VERIFY_NOTE, m.end(), stop)
    stop = note if note != -1 else stop
    part = text[m.start():stop]
    head, _, rest = part.partition("\n")
    lead = rest[:len(rest) - len(rest.lstrip())]
    pieces = re.split(r"(?<=[.!?])(\s+)", rest.lstrip())
    kept, dropped = [], 0
    for i in range(0, len(pieces), 2):
        sent, gap = pieces[i], (pieces[i + 1] if i + 1 < len(pieces) else "")
        if OLD_CODES.search(sent) and not NEW_CODES.search(sent):
            dropped += 1
            continue
        kept.append(sent + gap)
    if not dropped:
        return answer, []
    body = "".join(kept).rstrip()
    trail = part[len(part.rstrip()):] or "\n\n"
    new_part = (head + "\n" + lead + body + trail) if re.search(r"\w", body) else ""
    if not new_part:
        before = text[:m.start()].rstrip()
        return before + ("\n\n" if text[stop:].strip() else "") + text[stop:].lstrip("\n"), ["general_old_code_dropped"]
    return text[:m.start()] + new_part + text[stop:], ["general_old_code_dropped"]


def all_sections(answer: str) -> set[str]:
    """Every section number the answer body cites (main answer and labelled part)."""
    return set(_sections_in(_body(answer)))


def drop_flagged_general(repaired: str, flagged: list[str]) -> str:
    """Remove, from the labelled general-knowledge part only, the sentences that still carry a
    flagged number (the grounding policy allows no numbers there). Repair v3 rewrote the main
    sentence correctly but also copied the original, number and all, under the heading 3 times
    in 3. Only deletes from the unverified part, never edits the main answer; the heading goes
    too if nothing is left under it. repair_accepted still checks the result."""
    main, general = split_general(repaired)
    if not general or not flagged:
        return repaired
    heading, _, rest = general.partition("\n")
    want = {n.upper() for n in flagged}
    kept = []
    for line in rest.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        parts = [p for p in parts if not (want & set(_sections_in(p)))]
        if line.strip() and not "".join(parts).strip():
            continue                                    # the whole line carried a flagged number
        kept.append(" ".join(parts))
    rest = "\n".join(kept).strip()
    tail = repaired[len(_body(repaired)):]              # sources list / disclaimer, if any
    if not rest:
        return main.rstrip() + tail
    return main + heading + "\n" + rest + ("\n" if general.endswith("\n") else "") + tail


_GAP = re.compile(r"\b(?:under|of|in|per|see|with|and|to)\s+[.,;:)]", re.I)


def repair_accepted(original: str, repaired: str, context: str) -> bool:
    """Code-side acceptance of a repaired answer (README › Evaluation). Accepted only if it
    (a) is not a fragment (at least half the original's length), (b) cites no section number the
    original didn't, and (c) leaves fewer unsupported citations in the main answer. Otherwise
    the original is kept (and gets the verification note), so a repair can never add an error.
    Also (d): no gap left where a number was deleted mid-sentence."""
    if not repaired or len(repaired.strip()) < 0.5 * len((original or "").strip()):
        return False
    if not all_sections(repaired) <= all_sections(original):
        return False
    # The flagged numbers must be gone, not just moved: the labelled part names no sections
    # (grounding policy), and repair-v1 let "s.193" slide into it with its number (README › Evaluation).
    flagged = set(unverified_citations(original, context))
    if flagged & set(general_sections(repaired)):
        return False
    # A number deleted mid-sentence leaves a gap ("wills that fall under ."): not a repair.
    if _GAP.search(_body(repaired)) and not _GAP.search(_body(original)):
        return False
    return len(unverified_citations(repaired, context)) < len(flagged)


def check_output(answer: str, context: str) -> tuple[str, list[str]]:
    """Add a visible note when sections cited in the main answer can't be found in the
    retrieved text. Runs in the graph (generate node), so the app and the eval see the same
    answer. The note goes before the disclaimer, outside the answer body, and its wording
    names no "section <number>", so it is never read back as a citation."""
    bad = unverified_citations(answer, context)
    if not (bad and context) or VERIFY_NOTE in (answer or ""):
        return answer, []
    note = (f"\n\n{VERIFY_NOTE} these cited section numbers could not be found in the retrieved "
            f"statute text: {', '.join(bad)}. Check them against the official Act.")
    m = re.search(r"\n\n---\n\**Disclaimer", answer)
    answer = answer[:m.start()] + note + answer[m.start():] if m else answer + note
    return answer, ["unverified_citations"]


def online_checks(answer: str, context: str) -> dict:
    """Deterministic per-answer signals, attached to the trace as feedback."""
    cited = cited_sections(answer)
    bad = unverified_citations(answer, context)
    return {
        "cited_sections": len(cited),
        "unverified_citations": len(bad),
        "citation_support": (1 - len(bad) / len(cited)) if cited else None,
        "has_disclaimer": bool(DISCLAIMER.search(answer or "")),
        "no_context": bool(NO_CONTEXT.search(answer or "")),
        "general_knowledge": bool(split_general(answer)[1]),
        "general_sections": len(general_sections(answer)),
    }
