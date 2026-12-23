"""
Stage 1 Deterministic Pre-Lock Validator for the Golden Dataset.
Validates candidate JSONL records before Stage 2 (Gemini Helium LLM-as-a-Judge).
"""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

CUTOFF_DATE = date(2024, 7, 1)
LEGACY_REGIME = "IPC_1860_CrPC_1973_IEA_1872"
MODERN_REGIME = "BNS_2023_BNSS_2023_BSA_2023"


def validate_record(record: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []

    case_id = record.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        errors.append("Missing or empty case_id")

    docs = record.get("source_documents")
    if not isinstance(docs, list) or len(docs) == 0:
        errors.append("source_documents must be a non-empty list")
        docs = []

    doc_map = {
        d.get("doc_id"): d.get("content", "")
        for d in docs
        if isinstance(d, dict) and d.get("doc_id")
    }

    offence_date_str = record.get("offence_date")
    expected_regime = None
    if not isinstance(offence_date_str, str):
        errors.append("Missing offence_date")
    else:
        try:
            offence_dt = date.fromisoformat(offence_date_str)
            expected_regime = MODERN_REGIME if offence_dt >= CUTOFF_DATE else LEGACY_REGIME
        except ValueError:
            errors.append(f"Invalid ISO-8601 offence_date: {offence_date_str}")

    declared_regime = record.get("expected_regime")
    if expected_regime and declared_regime != expected_regime:
        errors.append(
            f"Regime misalignment for {offence_date_str}: expected {expected_regime}, got {declared_regime}"
        )

    claims = record.get("ground_truth_claims", [])
    if not isinstance(claims, list) or len(claims) == 0:
        errors.append("ground_truth_claims must be a non-empty list")
    else:
        for idx, claim in enumerate(claims):
            doc_id = claim.get("doc_id")
            span = claim.get("source_span", "")
            if doc_id not in doc_map:
                errors.append(f"Claim[{idx}] references unknown doc_id '{doc_id}'")
            elif not span or span.strip() not in doc_map[doc_id]:
                errors.append(f"Claim[{idx}] source_span not found verbatim in '{doc_id}': {span!r}")

    return (len(errors) == 0, errors)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Golden Dataset candidates (Stage 1)")
    parser.add_argument("input", type=Path, help="Path to candidates JSONL file")
    parser.add_argument("--manifest", type=Path, help="Optional output path for Stage 1 SHA-256 manifest")
    args = parser.parse_args()

    lines = [ln.strip() for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passed = 0
    failed = 0
    results = []

    for i, line in enumerate(lines, start=1):
        rec = json.loads(line)
        ok, errs = validate_record(rec)
        if ok:
            passed += 1
        else:
            failed += 1
        results.append({"case_id": rec.get("case_id", f"LINE_{i}"), "passed": ok, "errors": errs})

    file_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
    summary = {
        "input_file": str(args.input),
        "input_sha256": file_sha256,
        "stage": "STAGE_1_DETERMINISTIC_PRE_LOCK",
        "stage_2_llm_judge_status": "PENDING",
        "total": len(lines),
        "passed": passed,
        "failed": failed,
        "results": results,
    }

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
