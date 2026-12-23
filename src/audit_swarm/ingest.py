"""Real data ingestion from AWS Open Data s3://indian-supreme-court-judgments."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pymupdf
import requests

from .config import CUTOFF_DATE, DEFAULT_S3_BASE_URL, get_data_dir
from .models import LegalRegime, SourceDocument
from .repository import AuditRepository

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_english_pdfs(year: int = 2024, limit: int = 6, base_url: str = DEFAULT_S3_BASE_URL) -> List[str]:
    url = f"{base_url}/?list-type=2&prefix=data/pdf/year={year}/english/&max-keys={max(limit * 3, 20)}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    keys: List[Tuple[int, str]] = []
    for item in root.findall("s3:Contents", S3_NS):
        key = item.find("s3:Key", S3_NS).text
        size = int(item.find("s3:Size", S3_NS).text)
        if key.endswith("_EN.pdf") and 50_000 <= size <= 350_000:
            keys.append((size, key))
    keys.sort(key=lambda x: x[0])
    return [k for _, k in keys[:limit]]


def extract_pdf_text(pdf_path: Path) -> str:
    doc = pymupdf.open(str(pdf_path))
    try:
        pages = [page.get_text("text") for page in doc]
    finally:
        doc.close()
    raw = "\n\n".join(pages)
    # Normalize trailing spaces while preserving paragraph breaks
    cleaned = re.sub(r"[ \t]+\n", "\n", raw)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def parse_decision_date(meta: Dict[str, Any], fallback_year: int) -> date:
    raw_html = str(meta.get("raw_html", ""))
    # Look for ISO or DD-MM-YYYY decision date in metadata
    for key in ("decision_date", "date_of_judgment", "judgment_date"):
        val = meta.get(key)
        if isinstance(val, str):
            try:
                return date.fromisoformat(val[:10])
            except ValueError:
                pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})", raw_html)
    if m:
        try:
            return date.fromisoformat(m.group(1))
        except ValueError:
            pass
    m2 = re.search(r"(\d{2})-(\d{2})-(\d{4})", raw_html)
    if m2:
        try:
            return date(int(m2.group(3)), int(m2.group(2)), int(m2.group(1)))
        except ValueError:
            pass
    return date(fallback_year, 7, 1)


def ingest_supreme_court_cases(
    year: int = 2024,
    limit: int = 5,
    base_url: str = DEFAULT_S3_BASE_URL,
    data_dir: Optional[Path] = None,
    repo: Optional[AuditRepository] = None,
) -> List[SourceDocument]:
    out_dir = data_dir or get_data_dir()
    raw_pdf_dir = out_dir / "raw_pdfs"
    raw_meta_dir = out_dir / "raw_metadata"
    raw_pdf_dir.mkdir(parents=True, exist_ok=True)
    raw_meta_dir.mkdir(parents=True, exist_ok=True)

    repo = repo or AuditRepository(data_dir=out_dir)
    pdf_keys = list_english_pdfs(year=year, limit=limit, base_url=base_url)

    ingested: List[SourceDocument] = []
    for pdf_key in pdf_keys:
        fname = Path(pdf_key).name  # e.g. 2024_10_150_153_EN.pdf
        stem = fname.replace("_EN.pdf", "")
        meta_key = f"metadata/json/year={year}/{stem}.json"

        pdf_path = raw_pdf_dir / fname
        if not pdf_path.exists():
            r = requests.get(f"{base_url}/{pdf_key}", timeout=60)
            r.raise_for_status()
            pdf_path.write_bytes(r.content)

        meta: Dict[str, Any] = {}
        meta_path = raw_meta_dir / f"{stem}.json"
        if not meta_path.exists():
            rm = requests.get(f"{base_url}/{meta_key}", timeout=30)
            if rm.status_code == 200:
                meta_path.write_bytes(rm.content)
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}

        text = extract_pdf_text(pdf_path)
        decision_dt = parse_decision_date(meta, year)
        regime = LegalRegime.MODERN_BNS if decision_dt >= CUTOFF_DATE else LegalRegime.LEGACY_IPC

        case_id = f"SC_{stem}"
        doc_id = f"DOC_{stem}_EN"
        doc = SourceDocument(
            doc_id=doc_id,
            doc_type="JUDGMENT",
            content=text,
            source_uri=f"s3://indian-supreme-court-judgments/{pdf_key}",
            metadata={
                "year": year,
                "stem": stem,
                "decision_date": decision_dt.isoformat(),
                "pdf_bytes": pdf_path.stat().st_size,
                "char_count": len(text),
                "nc_display": meta.get("nc_display"),
                "title": meta.get("title") or meta.get("case_name") or stem,
            },
        )
        doc.compute_hash()

        repo.upsert_case(
            case_id=case_id,
            offence_date=decision_dt.isoformat(),
            regime=regime,
            source_uri=doc.source_uri,
            metadata=doc.metadata,
        )
        repo.save_document(case_id=case_id, doc=doc, is_electronic=False)
        ingested.append(doc)
        print(
            f"[INGESTED] {case_id} | date={decision_dt.isoformat()} | regime={regime.name} "
            f"| chars={len(text):,} | sha256={doc.sha256_hash[:12]}"
        )

    return ingested


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real Indian Supreme Court judgments")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    docs = ingest_supreme_court_cases(year=args.year, limit=args.limit)
    print(f"Total ingested: {len(docs)} documents")


if __name__ == "__main__":
    main()
