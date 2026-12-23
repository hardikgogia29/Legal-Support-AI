"""
Secure Upload & Financial-Data Sanitization Layer:
  1. File-size cap (10 MB) & PDF page-count cap (50 pages) to mitigate PDF bombs / OOM
  2. Safe CSV parser with formula-injection neutralization (=, +, -, @, tab, CR)
  3. Financial PII redaction: GSTIN, IFSC, UPI ID, bank account numbers
  4. Full-document chunked prompt-injection screening (not just first 8k chars)
"""

import csv
import io
import re
from dataclasses import dataclass, field
from typing import List
import pymupdf

from .guardrails import _contains_injection, redact_pii

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 50
MAX_CSV_ROWS = 5000

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

FINANCIAL_PII_PATTERNS = [
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.I)),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.I)),
    ("UPI_ID", re.compile(r"\b[A-Za-z0-9._-]{2,}@(?:upi|okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|paytm|apl)\b", re.I)),
    ("BANK_ACCT", re.compile(r"(?:a/c|acct|account)\s*(?:no\.?|number|#)?\s*[:\-]?\s*(\d{9,18})\b", re.I)),
]


@dataclass
class SafeUploadResult:
    ok: bool
    text: str
    file_type: str
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    redactions: List[str] = field(default_factory=list)
    pages_or_rows: int = 0
    truncated: bool = False


def neutralize_csv_cell(cell: str) -> str:
    s = str(cell)
    if s and s[0] in FORMULA_PREFIXES:
        return "'" + s
    return s


def redact_financial_pii(text: str) -> tuple[str, List[str]]:
    found: List[str] = []
    out = text
    for label, pat in FINANCIAL_PII_PATTERNS:
        if pat.search(out):
            found.append(label)
            if label == "BANK_ACCT":
                out = pat.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED_BANK_ACCT]"), out)
            else:
                out = pat.sub(f"[REDACTED_{label}]", out)
    return out, found


def screen_full_document_injection(text: str, window: int = 4000, overlap: int = 400) -> bool:
    """Scan the ENTIRE extracted document in overlapping windows for hidden prompt injections."""
    n = len(text)
    step = max(1, window - overlap)
    pos = 0
    while pos < n:
        if _contains_injection(text[pos : pos + window]):
            return True
        if pos + window >= n:
            break
        pos += step
    return False


def process_uploaded_file(filename: str, raw_bytes: bytes) -> SafeUploadResult:
    name_l = (filename or "").lower()
    if len(raw_bytes) > MAX_FILE_BYTES:
        return SafeUploadResult(
            ok=False,
            text="",
            file_type="UNKNOWN",
            error=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB safety limit.",
        )

    warnings: List[str] = []
    truncated = False
    count = 0

    if name_l.endswith(".pdf"):
        ftype = "PDF"
        try:
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:
            return SafeUploadResult(ok=False, text="", file_type=ftype, error=f"Corrupt or unreadable PDF: {type(exc).__name__}")
        try:
            pages = len(doc)
            if pages > MAX_PDF_PAGES:
                warnings.append(f"PDF has {pages} pages; truncated to first {MAX_PDF_PAGES} pages for safety.")
                truncated = True
                pages = MAX_PDF_PAGES
            text = "\n\n".join(doc[i].get_text("text") for i in range(pages)).strip()
            count = pages
        finally:
            doc.close()

    elif name_l.endswith(".csv"):
        ftype = "CSV"
        decoded = raw_bytes.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(decoded))
        safe_lines: List[str] = []
        formula_hits = 0
        for i, row in enumerate(reader):
            if i >= MAX_CSV_ROWS:
                warnings.append(f"CSV exceeded {MAX_CSV_ROWS} rows; truncated.")
                truncated = True
                break
            cleaned_row = []
            for cell in row:
                nc = neutralize_csv_cell(cell)
                if nc != cell:
                    formula_hits += 1
                cleaned_row.append(nc)
            safe_lines.append(" | ".join(cleaned_row))
            count += 1
        if formula_hits:
            warnings.append(f"Neutralized {formula_hits} potential CSV formula-injection cell(s).")
        text = "\n".join(safe_lines).strip()

    elif name_l.endswith(".txt"):
        ftype = "TXT"
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        count = text.count("\n") + (1 if text else 0)
    else:
        return SafeUploadResult(
            ok=False,
            text="",
            file_type="UNSUPPORTED",
            error="Only .pdf, .csv, and .txt files are allowed.",
        )

    if not text:
        return SafeUploadResult(ok=False, text="", file_type=ftype, error="No readable text extracted from file.")

    # Full-document prompt-injection scan
    if screen_full_document_injection(text):
        return SafeUploadResult(
            ok=False,
            text="",
            file_type=ftype,
            error="Blocked: hidden prompt-injection pattern detected inside uploaded file.",
        )

    # Run contextual financial PII redaction FIRST (so "A/c No: 12-digits" isn't swallowed by Aadhaar regex)
    safe_text, pii_fin = redact_financial_pii(text)
    safe_text, pii_gen = redact_pii(safe_text)
    all_redactions = sorted(set(pii_gen + pii_fin))

    return SafeUploadResult(
        ok=True,
        text=safe_text,
        file_type=ftype,
        warnings=warnings,
        redactions=all_redactions,
        pages_or_rows=count,
        truncated=truncated,
    )
