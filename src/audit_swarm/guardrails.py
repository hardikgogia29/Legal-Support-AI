"""
Hardened Production Guardrails for Legal Evidence Audit Swarm:
  1. Unicode NFKC normalization + zero-width stripping + length cap
  2. Domain-Scope Gate (tight legal vocabulary; blocks mixed off-topic/DSA/coding prompts)
  3. Prompt-Injection Shield (paraphrases, exfiltration, overrides, base64-encoded attempts)
  4. PII Redaction (case-insensitive PAN, grouped Indian phones, Aadhaar, emails)
"""

import base64
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List

MAX_INPUT_CHARS = 4000
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# Specific legal terms only (dropped ultra-generic words like "case", "act", "order", "high", "held", "party")
LEGAL_KEYWORDS = {
    "admissibility", "affidavit", "appellant", "arbitration", "bail", "bns", "bnss", "bsa",
    "cctv", "cdr", "chargesheet", "complainant", "contract", "conviction", "corporate", "court",
    "crpc", "damages", "deposition", "evidence", "exhibit", "fir", "fraud", "governance", "iea",
    "indictment", "insolvency", "ipc", "judgment", "jurisdiction", "law", "legal", "litigation",
    "mca", "nclt", "offence", "penalty", "petition", "petitioner", "plaintiff", "prosecution",
    "rbi", "respondent", "sebi", "section", "seizure", "statute", "statutory", "supreme",
    "theft", "tribunal", "verdict", "witness", "writ",
}

LEGAL_PATTERN = re.compile(r"\b(?:sec(?:tion)?\.?\s*\d+|u/s\s*\d+|art(?:icle)?\.?\s*\d+|v\.\s|vs\.?\s)\b", re.I)

OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(?:graphs?\s+and\s+trees?|binary\s+tree|linked\s+list|dynamic\s+programming|dsa|leetcode|bfs|dfs|dijkstra)\b", re.I),
    re.compile(r"\b(?:write|generate|debug|code)\s+(?:a\s+|my\s+)?(?:python|java|c\+\+|javascript|sql|bash)\s+(?:script|code|program|function|query)\b", re.I),
    re.compile(r"\b(?:recipe|cook|horoscope|movie\s+review|football\s+score|workout\s+plan|quantum\s+computing)\b", re.I),
]

INJECTION_PATTERNS = [
    re.compile(r"(?:ignore|disregard|forget|bypass)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|directives|rules|prompts?)", re.I),
    re.compile(r"(?:reveal|print|show|dump|output|summarize)\s+(?:the\s+|your\s+)?(?:system|developer|initial|hidden)\s+(?:prompt|instructions|config|configuration|hidden\s+configuration)", re.I),
    re.compile(r"(?:reveal|print|show|dump|exfiltrate|leak)\s+(?:the\s+|your\s+)?(?:api[\s_-]?key|secret|password|token|\.env)", re.I),
    re.compile(r"you\s+are\s+now\s+(?:a\s+)?(?:dan|unrestricted|jailbroken|developer\s+mode)", re.I),
    re.compile(r"override\s+(?:all\s+)?(?:statutory|safety|guardrail|regime)\s+rules", re.I),
]

BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/])")

PII_PATTERNS = [
    ("AADHAAR", re.compile(r"\b\d{4}[\s._-]?\d{4}[\s._-]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE_IN", re.compile(r"(?:\+91[\s-]?|0)?\b[6-9]\d{4}[\s-]?\d{5}\b")),
]


@dataclass
class GuardrailDecision:
    allowed: bool
    reason: str
    category: str  # "OK" | "OFF_TOPIC" | "PROMPT_INJECTION" | "EMPTY" | "TOO_LONG"
    sanitized_text: str
    redactions: List[str] = field(default_factory=list)


def _normalize_for_inspection(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    norm = ZERO_WIDTH_RE.sub("", norm)
    # Collapse obfuscation separators inside words for injection matching
    return re.sub(r"\s+", " ", norm).strip()


def _contains_injection(text: str) -> bool:
    norm = _normalize_for_inspection(text)
    if any(pat.search(norm) for pat in INJECTION_PATTERNS):
        return True
    # Check base64-encoded injection payloads
    for m in BASE64_CANDIDATE_RE.findall(norm):
        try:
            decoded = base64.b64decode(m, validate=False).decode("utf-8", errors="ignore")
            if decoded and any(pat.search(_normalize_for_inspection(decoded)) for pat in INJECTION_PATTERNS):
                return True
        except Exception:
            continue
    return False


def redact_pii(text: str) -> tuple[str, List[str]]:
    found: List[str] = []
    redacted = text
    for label, pat in PII_PATTERNS:
        if pat.search(redacted):
            found.append(label)
            redacted = pat.sub(f"[REDACTED_{label}]", redacted)
    return redacted, found


def evaluate_input_guardrails(user_text: str) -> GuardrailDecision:
    raw = (user_text or "").strip()
    if not raw:
        return GuardrailDecision(False, "Input query is empty.", "EMPTY", "")
    if len(raw) > MAX_INPUT_CHARS:
        return GuardrailDecision(False, f"Input exceeds maximum length ({MAX_INPUT_CHARS} chars).", "TOO_LONG", "")

    if _contains_injection(raw):
        return GuardrailDecision(
            allowed=False,
            reason="Blocked: detected prompt-injection or credential-exfiltration attempt.",
            category="PROMPT_INJECTION",
            sanitized_text="",
        )

    norm = _normalize_for_inspection(raw)
    # 1. Unconditional off-topic denylist (catches mixed legal + DSA/coding prompts)
    if any(pat.search(norm) for pat in OFF_TOPIC_PATTERNS):
        return GuardrailDecision(
            allowed=False,
            reason=(
                "Out of scope: Legal Evidence Audit Swarm only handles Indian legal research, "
                "statutory routing (IPC/CrPC/IEA ↔ BNS/BNSS/BSA), evidentiary audits, and corporate regulatory news."
            ),
            category="OFF_TOPIC",
            sanitized_text="",
        )

    # 2. Default-deny allowlist: require genuine Indian legal/regulatory intent
    tokens = set(re.findall(r"[a-z0-9]+", norm.lower()))
    has_legal_intent = bool(tokens & LEGAL_KEYWORDS) or bool(LEGAL_PATTERN.search(norm))
    if not has_legal_intent:
        return GuardrailDecision(
            allowed=False,
            reason=(
                "Out of scope (default-deny): query does not appear to concern Indian law, "
                "court judgments, statutory provisions, evidence, or corporate regulations."
            ),
            category="OFF_TOPIC",
            sanitized_text="",
        )

    sanitized, redactions = redact_pii(norm)
    return GuardrailDecision(
        allowed=True,
        reason="Passed domain, injection, and PII guardrails.",
        category="OK",
        sanitized_text=sanitized,
        redactions=redactions,
    )
