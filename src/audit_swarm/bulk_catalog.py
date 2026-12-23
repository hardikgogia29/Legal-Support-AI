"""
Bulk catalog ingestion for AWS Open Data s3://indian-supreme-court-judgments.
Streams all available yearly metadata.parquet partitions (1950-2026) into a
local DuckDB analytical database without requiring AWS credentials.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple
import duckdb
import requests

from .config import DEFAULT_S3_BASE_URL, get_data_dir


def download_year_parquet(year: int, out_dir: Path, base_url: str = DEFAULT_S3_BASE_URL) -> Tuple[int, bool, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"year={year}_metadata.parquet"
    if target.exists() and target.stat().st_size > 0:
        return year, True, target.stat().st_size

    url = f"{base_url}/metadata/parquet/year={year}/metadata.parquet"
    try:
        resp = requests.get(url, timeout=45)
        if resp.status_code == 200 and len(resp.content) > 0:
            target.write_bytes(resp.content)
            return year, True, len(resp.content)
        return year, False, 0
    except requests.RequestException:
        return year, False, 0


def build_catalog(
    start_year: int = 1950,
    end_year: int = 2026,
    workers: int = 8,
    data_dir: Path | None = None,
) -> dict:
    base = data_dir or get_data_dir()
    parquet_dir = base / "parquet_metadata"
    db_path = base / "sc_catalog.duckdb"

    years = list(range(start_year, end_year + 1))
    downloaded: List[Tuple[int, int]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_year_parquet, y, parquet_dir): y for y in years}
        for f in as_completed(futs):
            y, ok, sz = f.result()
            if ok:
                downloaded.append((y, sz))

    downloaded.sort()
    files = sorted(parquet_dir.glob("year=*_metadata.parquet"))
    if not files:
        raise RuntimeError("No metadata.parquet files downloaded.")

    con = duckdb.connect(str(db_path))
    try:
        glob_path = str(parquet_dir / "year=*_metadata.parquet").replace("\\", "/")
        con.execute("DROP TABLE IF EXISTS judgments_catalog;")
        con.execute(
            f"""
            CREATE TABLE judgments_catalog AS
            SELECT *,
                   CASE
                     WHEN COALESCE(
                            TRY_CAST(decision_date AS DATE),
                            TRY_STRPTIME(CAST(decision_date AS VARCHAR), '%d-%m-%Y')::DATE,
                            TRY_STRPTIME(CAST(decision_date AS VARCHAR), '%Y-%m-%d')::DATE
                          ) >= DATE '2024-07-01'
                       THEN 'BNS_2023_BNSS_2023_BSA_2023'
                     ELSE 'IPC_1860_CrPC_1973_IEA_1872'
                   END AS legal_regime
            FROM read_parquet('{glob_path}', union_by_name=true);
            """
        )
        total_rows = con.execute("SELECT COUNT(*) FROM judgments_catalog").fetchone()[0]
        cols = [r[0] for r in con.execute("DESCRIBE judgments_catalog").fetchall()]
        regime_counts = dict(
            con.execute("SELECT legal_regime, COUNT(*) FROM judgments_catalog GROUP BY legal_regime").fetchall()
        )
        yr_min, yr_max = con.execute("SELECT MIN(year), MAX(year) FROM judgments_catalog").fetchone()
    finally:
        con.close()

    total_bytes = sum(f.stat().st_size for f in files)
    return {
        "db_path": str(db_path),
        "parquet_partitions": len(files),
        "parquet_mb": round(total_bytes / 1_000_000, 2),
        "year_range": f"{yr_min}-{yr_max}",
        "total_judgments": int(total_rows),
        "regime_counts": regime_counts,
        "columns": cols,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest SC metadata.parquet (1950-2026) into DuckDB")
    parser.add_argument("--start-year", type=int, default=1950)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    import json

    summary = build_catalog(args.start_year, args.end_year, args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
