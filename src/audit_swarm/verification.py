"""Deterministic verbatim span verification with minimum-substance guards."""

import re
from typing import Literal, Tuple

MatchMode = Literal["strict", "soft_whitespace"]
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_span(
    doc_text: str,
    span: str,
    mode: MatchMode = "soft_whitespace",
    min_chars: int = 12,
    min_tokens: int = 3,
) -> Tuple[bool, str]:
    """
    Returns (is_match, match_kind) where match_kind is one of:
    'EXACT', 'SOFT_WHITESPACE', 'TOO_SHORT', or 'NO_MATCH'.
    Rejects trivial spans like 'the' or '.' that would falsely verify hallucinations.
    """
    needle = (span or "").strip()
    if len(needle) < min_chars or len(TOKEN_RE.findall(needle)) < min_tokens:
        return False, "TOO_SHORT"
    if needle in doc_text:
        return True, "EXACT"
    if mode == "soft_whitespace":
        if normalize_whitespace(needle) in normalize_whitespace(doc_text):
            return True, "SOFT_WHITESPACE"
    return False, "NO_MATCH"
