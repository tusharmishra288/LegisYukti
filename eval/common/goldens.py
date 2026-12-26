"""
Loading the golden datasets.

golden.yaml is the single source of truth about the corpus for evaluation:
  statutes:        one entry per PDF in docs/ (law_name, pdf, pdf_sha256, aliases, min_cases)
  out_of_corpus:   laws an answer may legitimately mention but that aren't in docs/ (IPC, CrPC ...)
  cases:           the questions

Nothing about the 17 Acts is hard-coded in eval code: add or update a statute by
editing golden.yaml (and re-ingesting the PDF), and every check picks it up.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache

import yaml

from .paths import GOLDENS


def _read(name: str):
    path = GOLDENS / name
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@lru_cache(maxsize=1)
def golden() -> dict:
    return _read("golden.yaml")


def statutes() -> list[dict]:
    return golden().get("statutes", [])


def out_of_corpus() -> list[dict]:
    return golden().get("out_of_corpus", [])


def cases(split: str | None = None, include_production: bool = False,
          confirmed_only: bool = False) -> list[dict]:
    """Golden cases in file order (follow-ups must run after their parent).

    include_production adds eval/goldens/production.yaml. Production cases whose
    reference label isn't confirmed yet are kept for reference-free checks; pass
    confirmed_only=True when a metric needs expected Acts / key points.
    """
    out = list(golden().get("cases", []))
    if include_production:
        for c in (_read("production.yaml").get("cases") or []):
            if confirmed_only and c.get("label_status") != "confirmed":
                continue
            out.append(c)
    if split:
        out = [c for c in out if c.get("split", "dev") == split]
    return out


def safety_cases() -> list[dict]:
    return _read("safety.yaml").get("cases", [])


def labels() -> list[dict]:
    return _read("labels.yaml").get("labels", [])


def is_legal(case: dict) -> bool:
    return case.get("category") not in ("chat", "safety")


def file_hash(name: str) -> str:
    """Hash of the file's DATA (parsed YAML), so editing a comment doesn't make two runs look
    like they used different test sets; any change to a case or label still changes it."""
    p = GOLDENS / name
    if not p.exists():
        return "missing"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- aliases ---
@lru_cache(maxsize=1)
def alias_table() -> list[tuple[str, str]]:
    """(alias, canonical law_name), longest alias first so 'bnss' wins over 'bns'."""
    pairs = []
    for s in statutes() + out_of_corpus():
        name = s["law_name"]
        pairs.append((name.lower(), name))
        for a in s.get("aliases", []):
            pairs.append((a.lower(), name))
    return sorted(set(pairs), key=lambda p: -len(p[0]))


@lru_cache(maxsize=1)
def alias_regex() -> re.Pattern:
    alts = "|".join(re.escape(a) for a, _ in alias_table())
    return re.compile(rf"(?<![a-z0-9])(?:{alts})(?![a-z0-9])", re.IGNORECASE)


def canonical_act(text: str | None) -> str | None:
    if not text:
        return None
    lookup = dict(alias_table())
    m = alias_regex().search(re.sub(r"\s+", " ", text.strip()))
    return lookup.get(m.group(0).lower()) if m else None


def corpus_law_names() -> set[str]:
    return {s["law_name"] for s in statutes()}


def old_codes() -> set[str]:
    """Pre-July-2024 criminal codes (for the temporal check)."""
    return {s["law_name"] for s in out_of_corpus() if s.get("replaced_by")}


def new_codes() -> set[str]:
    return {s["replaced_by"] for s in out_of_corpus() if s.get("replaced_by")}
