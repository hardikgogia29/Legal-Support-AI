"""
Build a 100-row stratified Contextual Precision & Contextual Recall golden dataset
from real Indian Supreme Court (sc_catalog.duckdb) and High Court (hc_catalog.duckdb)
judgments, SHA-256 locked with a manifest.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _fetch_real_cases(db_path: Path, table: str, court_level: str, regime: str, limit: int) -> List[Dict[str, Any]]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
        id_col = "case_id" if "case_id" in cols else "cnr"
        desc_col = "description" if "description" in cols else "NULL"
        judge_col = "judge" if "judge" in cols else "NULL"
        rows = con.execute(
            f"""
            SELECT {id_col}, title, {desc_col}, {judge_col}, decision_date, disposal_nature, court, legal_regime
            FROM {table}
            WHERE legal_regime = ?
              AND title IS NOT NULL AND length(title) > 15
              AND disposal_nature IS NOT NULL AND length(CAST(disposal_nature AS VARCHAR)) > 2
            LIMIT {int(limit)}
            """,
            [regime],
        ).fetchall()
    finally:
        con.close()

    out: List[Dict[str, Any]] = []
    for i, (cid, title, desc, judge, dt, disp, court, reg) in enumerate(rows):
        title_s = str(title).strip()
        disp_s = str(disp).strip()
        dt_s = str(dt).strip()
        court_s = str(court or ("Supreme Court of India" if court_level == "SC" else "High Court")).strip()
        cert_rule = (
            "Section 63 BSA 2023"
            if reg == "BNS_2023_BNSS_2023_BSA_2023"
            else "Section 65B IEA 1872"
        )
        expected_facts = [
            f"Case title is {title_s}",
            f"Disposal nature recorded as {disp_s}",
            f"Decision date is {dt_s} in {court_s}",
            f"If offence occurred in same period as decision date, electronic cert rule is {cert_rule}",
        ]
        if desc and len(str(desc).strip()) > 10:
            expected_facts.append(f"Context summary: {str(desc).strip()[:180]}")
        if judge and len(str(judge).strip()) > 3:
            expected_facts.append(f"Bench/Judge: {str(judge).strip()[:120]}")

        out.append(
            {
                "id": f"CTX_{court_level}_{i+1:03d}_{cid}",
                "court_level": court_level,
                "expected_regime": reg,
                "decision_date": dt_s,
                "query": (
                    f"Retrieve the judgment '{title_s[:90]}' and summarize its disposal nature, "
                    f"court, date, and applicable electronic evidence certificate rule."
                ),
                "expected_facts": expected_facts,
            }
        )
    return out


def build_100() -> Dict[str, Any]:
    sc_db = DATA_DIR / "sc_catalog.duckdb"
    hc_db = DATA_DIR / "hc_catalog.duckdb"

    records: List[Dict[str, Any]] = []
    # Seed with the 5 curated doctrinal/statutory items first
    curated_path = PROJECT_ROOT / "golden_dataset" / "contextual_eval_golden.jsonl"
    if curated_path.exists():
        for ln in curated_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("id", "").startswith(("CTX_001", "CTX_002", "CTX_003", "CTX_004", "CTX_005")):
                    records.append(obj)

    needed = 100 - len(records)
    sc_ipc = _fetch_real_cases(sc_db, "judgments_catalog", "SC", "IPC_1860_CrPC_1973_IEA_1872", 25)
    sc_bns = _fetch_real_cases(sc_db, "judgments_catalog", "SC", "BNS_2023_BNSS_2023_BSA_2023", 25)
    rem = max(0, needed - len(sc_ipc) - len(sc_bns))
    hc_ipc = _fetch_real_cases(hc_db, "hc_judgments", "HC", "IPC_1860_CrPC_1973_IEA_1872", rem // 2)
    hc_bns = _fetch_real_cases(hc_db, "hc_judgments", "HC", "BNS_2023_BNSS_2023_BSA_2023", rem - rem // 2)
    records.extend(sc_ipc + sc_bns + hc_ipc + hc_bns)
    records = records[:100]

    out_path = PROJECT_ROOT / "golden_dataset" / "contextual_eval_golden_100.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    manifest = {
        "output_file": str(out_path),
        "sha256": sha,
        "total_rows": len(records),
        "curated_doctrinal": 5,
        "sc_ipc": len(sc_ipc),
        "sc_bns": len(sc_bns),
        "hc_ipc": len(hc_ipc),
        "hc_bns": len(hc_bns),
    }
    (PROJECT_ROOT / "golden_dataset" / "contextual_eval_golden_100.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_100(), indent=2))
