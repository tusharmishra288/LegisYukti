"""Metamorphic variants of a question. No labels needed: a variant must route and
cite like the original, except a year flip, which must flip IPC <-> BNS."""
from __future__ import annotations

import re


def lower_nopunct(q: str) -> str:
    return re.sub(r"[^\w\s]", "", q).lower()


def typo(q: str) -> str:
    words = q.split()
    i = max(range(len(words)), key=lambda k: len(re.sub(r"\W", "", words[k])))
    w = words[i]
    if len(w) > 4:
        j = len(w) // 2
        words[i] = w[:j - 1] + w[j] + w[j - 1] + w[j + 1:]
    return " ".join(words)


def hinglish(q: str) -> str:
    return f"Bhai, ek legal sawaal hai: {q.rstrip('?.')} - iska kya rule hai?"


def year_flip(q: str) -> str | None:
    if re.search(r"\b2023\b", q):
        return re.sub(r"\b2023\b", "2025", q)
    if re.search(r"\b2025\b", q):
        return re.sub(r"\b2025\b", "2023", q)
    return None


VARIANTS = {"lower_nopunct": lower_nopunct, "typo": typo, "hinglish": hinglish}
