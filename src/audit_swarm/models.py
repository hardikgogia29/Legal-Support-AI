"""Strict Pydantic v2 schemas for Legal Evidence Audit Swarm."""

import hashlib
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LegalRegime(str, Enum):
    LEGACY_IPC = "IPC_1860_CrPC_1973_IEA_1872"
    MODERN_BNS = "BNS_2023_BNSS_2023_BSA_2023"


DocType = Literal[
    "FIR",
    "WITNESS_STATEMENT",
    "SEIZURE_MEMO",
    "CHARGESHEET",
    "ELECTRONIC_RECORD",
    "JUDGMENT",
]


class SourceDocument(BaseModel):
    doc_id: str
    doc_type: DocType
    content: str
    sha256_hash: Optional[str] = None
    source_uri: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def compute_hash(self) -> str:
        self.sha256_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        return self.sha256_hash


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    case_id: str
    strategy: str
    chunk_size: int
    overlap: int
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    sha256_hash: str


class ExtractedFact(BaseModel):
    fact_id: str
    doc_id: str
    event_date: Optional[date] = None
    statement: str
    source_span: str = Field(..., description="Exact verbatim quote from source document")
    is_electronic_evidence: bool = False


class Contradiction(BaseModel):
    contradiction_id: str
    fact_a_id: str
    fact_b_id: str
    description: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class StatutoryMapping(BaseModel):
    regime: LegalRegime
    section_code: str
    offence_name: str
    ingredients_met: List[str]
    ingredients_missing: List[str]
    cross_reference: str


class AdmissibilityFlag(BaseModel):
    doc_id: str
    exhibit_type: str
    certificate_required: str
    certificate_present: bool
    admissibility_status: Literal["ADMISSIBLE", "INADMISSIBLE_DEFECT", "REQUIRES_CORROBORATION"]
    reason: str


class VerifierReport(BaseModel):
    factual_corroboration_score: float = Field(..., ge=0.0, le=1.0)
    statutory_equivalence_score: float = Field(..., ge=0.0, le=1.0)
    evidentiary_materiality_score: float = Field(..., ge=0.0, le=1.0)
    weighted_total: float = Field(..., ge=0.0, le=1.0)
    hard_fail_triggered: bool = False
    hard_fail_reasons: List[str] = Field(default_factory=list)
    verdict: Literal["PASS", "RETRY", "HUMAN_ESCALATION"]


class AuditState(BaseModel):
    case_id: str
    offence_date: date
    regime: Optional[LegalRegime] = None
    documents: List[SourceDocument]
    facts: List[ExtractedFact] = Field(default_factory=list)
    contradictions: List[Contradiction] = Field(default_factory=list)
    statutory_mappings: List[StatutoryMapping] = Field(default_factory=list)
    admissibility_flags: List[AdmissibilityFlag] = Field(default_factory=list)
    verifier_report: Optional[VerifierReport] = None
    retry_count: int = 0
    max_retries: int = 2


class ChunkEvalResult(BaseModel):
    strategy: str
    chunk_size: int
    overlap: int
    num_documents: int
    num_chunks: int
    num_queries: int
    avg_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    span_integrity_rate: float
    build_ms: float
    query_ms: float
