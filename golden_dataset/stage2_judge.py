"""
Stage 2 Gemini LLM-as-a-Judge Pre-Lock Gate for the Golden Dataset.
Scores candidate records that passed Stage 1 across 6 weighted dimensions
(pass threshold >= 0.85) and locks passing records to golden_test_v1.jsonl
with an immutable SHA-256 manifest.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "golden_dataset"))

from audit_swarm.llm_client import GeminiClient
from stage1_validator import validate_record

WEIGHTS = {
    "factual_groundedness": 0.25,
    "temporal_statutory_accuracy": 0.25,
    "contradiction_label_precision": 0.15,
    "admissibility_completeness": 0.15,
    "adversarial_difficulty": 0.10,
    "schema_compliance": 0.10,
}
PASS_THRESHOLD = 0.85

JUDGE_SYSTEM_PROMPT = """You are a strict legal evaluation judge for Indian criminal law (July 1, 2024 cutoff:
offence_date < 2024-07-01 => IPC 1860 / CrPC 1973 / IEA 1872;
offence_date >= 2024-07-01 => BNS 2023 / BNSS 2023 / BSA 2023).

Score the candidate golden dataset record from 0.0 to 1.0 on these 6 dimensions:
1. factual_groundedness (25%): zero unverified claims; every source_span exists verbatim.
2. temporal_statutory_accuracy (25%): exact regime alignment for offence_date.
3. contradiction_label_precision (15%): injected contradictions (if any) are genuinely irreconcilable.
4. admissibility_completeness (15%): electronic evidence / certificate tags are accurate.
5. adversarial_difficulty (10%): non-trivial edge case testing reasoning.
6. schema_compliance (10%): clean structured JSON matching required keys.

Return ONLY a JSON object with keys:
factual_groundedness, temporal_statutory_accuracy, contradiction_label_precision,
admissibility_completeness, adversarial_difficulty, schema_compliance, rationale.
Each score must be a float between 0.0 and 1.0."""


def compute_weighted_score(scores: Dict[str, Any]) -> float:
    total = 0.0
    for key, w in WEIGHTS.items():
        val = max(0.0, min(1.0, float(scores.get(key, 0.0))))
        total += w * val
    return round(total, 4)


def judge_candidates(
    candidates_path: Path,
    locked_output: Path,
    manifest_output: Path,
) -> Dict[str, Any]:
    client = GeminiClient()
    raw_lines = [ln.strip() for ln in candidates_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    locked_lines: List[str] = []
    evaluations: List[Dict[str, Any]] = []

    for line in raw_lines:
        record = json.loads(line)
        case_id = record.get("case_id", "UNKNOWN")
        s1_ok, s1_errors = validate_record(record)
        if not s1_ok:
            evaluations.append(
                {
                    "case_id": case_id,
                    "stage1_passed": False,
                    "stage1_errors": s1_errors,
                    "stage2_passed": False,
                    "weighted_score": 0.0,
                }
            )
            continue

        raw_resp = client.generate_text(
            prompt=json.dumps(record, indent=2),
            system_instruction=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_resp.strip(), flags=re.IGNORECASE | re.DOTALL)
        scores = json.loads(cleaned)
        weighted = compute_weighted_score(scores)
        s2_ok = weighted >= PASS_THRESHOLD

        if s2_ok:
            locked_lines.append(json.dumps(record, ensure_ascii=False))

        evaluations.append(
            {
                "case_id": case_id,
                "stage1_passed": True,
                "stage2_passed": s2_ok,
                "model_used": client.last_model_used,
                "weighted_score": weighted,
                "dimension_scores": {k: float(scores.get(k, 0.0)) for k in WEIGHTS},
                "rationale": scores.get("rationale", ""),
            }
        )

    locked_output.parent.mkdir(parents=True, exist_ok=True)
    locked_content = "\n".join(locked_lines) + ("\n" if locked_lines else "")
    locked_output.write_text(locked_content, encoding="utf-8")
    locked_sha256 = hashlib.sha256(locked_output.read_bytes()).hexdigest()

    manifest = {
        "stage": "STAGE_2_LLM_AS_A_JUDGE_LOCKED",
        "pass_threshold": PASS_THRESHOLD,
        "weights": WEIGHTS,
        "source_candidates": str(candidates_path),
        "locked_dataset": str(locked_output),
        "locked_sha256": locked_sha256,
        "total_candidates": len(raw_lines),
        "total_locked": len(locked_lines),
        "evaluations": evaluations,
    }
    manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2 Gemini LLM-as-a-Judge locker")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "golden_dataset" / "candidates.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "golden_dataset" / "golden_test_v1.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "golden_dataset" / "golden_test_v1.manifest.json",
    )
    args = parser.parse_args()

    manifest = judge_candidates(args.input, args.output, args.manifest)
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["total_locked"] == manifest["total_candidates"] else 1


if __name__ == "__main__":
    sys.exit(main())
