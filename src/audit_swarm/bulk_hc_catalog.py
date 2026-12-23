"""
Bulk ingestion for AWS Open Data s3://indian-high-court-judgments.
Lists and downloads all court/bench metadata.parquet partitions for selected years
(default 2024-2026 -> millions of judgments!) into data/hc_catalog.duckdb.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple
import duckdb
import requests

from .config import get_data_dir

HC_S3_BASE_URL = "https://indian-high-court-judgments.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_year_parquets(year: int) -> List[Tuple[str, int]]:
    keys: List[Tuple[str, int]] = []
    token = None
    while True:
        url = f"{HC_S3_BASE_URL}/?list-type=2&prefix=metadata/parquet/year={year}/&max-keys=1000"
        if token:
            url += f"&continuation-token={requests.utils.quote(token, safe='')}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for item in root.findall("s3:Contents", S3_NS):
            key = item.find("s3:Key", S3_NS).text
            sz = int(item.find("s3:Size", S3_NS).text)
            if key.endswith("metadata.parquet") and sz > 0:
                keys.append((key, sz))
        is_trunc = root.find("s3:IsTruncated", S3_NS)
        if is_trunc is not None and is_trunc.text == "true":
            tok_el = root.find("s3:NextContinuationToken", S3_NS)
            token = tok_el.text if tok_el is not None else None
            if not token:
                break
        else:
            break
    return keys


def _download_one(key: str, out_root: Path) -> Tuple[str, bool, int]:
    # Flatten key safely: year=2024__court=10_8__bench=patna.parquet
    rel = key.replace("metadata/parquet/", "").replace("/", "__")
    target = out_root / rel
    if target.exists() and target.stat().st_size > 0:
        return key, True, target.stat().st_size
    try:
        with requests.get(f"{HC_S3_BASE_URL}/{key}", stream=True, timeout=120) as r:
            if r.status_code != 200:
                return key, False, 0
            tmp = target.with_suffix(".part")
            written = 0
            try:
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                tmp.replace(target)
                return key, True, written
            except Exception:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                return key, False, 0
    except requests.RequestException:
        return key, False, 0


def ingest_high_courts(
    years: List[int],
    workers: int = 8,
    max_total_mb: int = 2500,
    data_dir: Path | None = None,
) -> dict:
    base = data_dir or get_data_dir()
    pq_dir = base / "hc_parquet_metadata"
    pq_dir.mkdir(parents=True, exist_ok=True)
    db_path = base / "hc_catalog.duckdb"

    all_keys: List[Tuple[str, int]] = []
    for y in years:
        y_keys = list_year_parquets(y)
        print(f"[LIST] year={y}: {len(y_keys)} bench partitions ({sum(s for _, s in y_keys)/1e6:.1f} MB)", flush=True)
        all_keys.extend(y_keys)

    # Cap total download if requested so disk/RAM stays safe
    all_keys.sort(key=lambda x: x[1])
    selected: List[str] = []
    running_mb = 0.0
    for k, sz in all_keys:
        if running_mb + (sz / 1e6) > max_total_mb:
            continue
        selected.append(k)
        running_mb += sz / 1e6

    print(f"[DOWNLOAD] Fetching {len(selected)}/{len(all_keys)} partitions (~{running_mb:.1f} MB) with {workers} workers...", flush=True)
    ok_count = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_one, k, pq_dir) for k in selected]
        for i, fut in enumerate(as_completed(futs), start=1):
            _k, ok, sz = fut.result()
            if ok:
                ok_count += 1
                total_bytes += sz
            if i % 25 == 0 or i == len(selected):
                print(f"  progress: {i}/{len(selected)} | downloaded={ok_count} | {total_bytes/1e6:.1f} MB", flush=True)

    # Create a DuckDB VIEW directly over Parquet files (near-zero extra disk & RAM!)
    con = duckdb.connect(str(db_path))
    try:
        glob_path = str(pq_dir / "*.parquet").replace("\\", "/")
        con.execute("DROP VIEW IF EXISTS hc_judgments;")
        con.execute(
            f"""
            CREATE VIEW hc_judgments AS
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
        total_rows = con.execute("SELECT COUNT(*) FROM hc_judgments").fetchone()[0]
        regime_counts = dict(
            con.execute("SELECT legal_regime, COUNT(*) FROM hc_judgments GROUP BY legal_regime").fetchall()
        )
    finally:
        con.close()

    summary = {
        "years": years,
        "partitions_listed": len(all_keys),
        "partitions_downloaded": ok_count,
        "parquet_mb": round(total_bytes / 1e6, 2),
        "parquet_gb": round(total_bytes / 1e9, 4),
        "total_hc_judgments": int(total_rows),
        "regime_counts": regime_counts,
        "db_path": str(db_path),
    }
    (base / "hc_catalog_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest Indian High Court metadata (2024-2026)")
    parser.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-total-mb", type=int, default=2500)
    args = parser.parse_args()
    summary = ingest_high_courts(years=args.years, workers=args.workers, max_total_mb=args.max_total_mb)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
