"""Unified Parquet + DuckDB lakehouse ingestion for GraphGuard benchmarks."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

LAKEHOUSE_ROOT = Path(
    os.environ.get("GRAPHGUARD_LAKEHOUSE", str(Path.home() / ".cache" / "graphguard_lakehouse"))
)
SPARKOV_DIR = Path(
    os.environ.get("GRAPHGUARD_SPARKOV_DIR", str(LAKEHOUSE_ROOT / "raw" / "sparkov_data"))
)
DEFAULT_REGISTRY_JSON = Path(
    os.environ.get(
        "GRAPHGUARD_REGISTRY_JSON",
        str(Path(__file__).resolve().parents[3] / "evidence" / "lakehouse_registry.json"),
    )
)
KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"


def _kaggle_auth_header() -> str:
    """Build HTTP Basic auth header from ~/.kaggle/kaggle.json without logging secrets."""
    if not KAGGLE_JSON.exists():
        raise FileNotFoundError(f"Missing Kaggle credentials file: {KAGGLE_JSON}")
    with KAGGLE_JSON.open("r", encoding="utf-8") as fh:
        creds = json.load(fh)
    token = base64.b64encode(f"{creds['username']}:{creds['key']}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def download_kaggle_file(url: str, dest: Path, force: bool = False) -> Path:
    """Stream-download a file from Kaggle API to dest, skipping if already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip download] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": _kaggle_auth_header(),
            "User-Agent": "GraphGuard-Lakehouse/1.0",
        },
    )
    print(f"[download] {dest.name} ...")
    with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest)
    print(f"[downloaded] {dest.name} ({dest.stat().st_size:,} bytes)")
    return dest


def _extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract a zip archive cleanly into extract_dir."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def _assert_monotonic_sorted(df: pl.DataFrame, cols: list[str], name: str) -> None:
    """Verify zero nulls in sort keys and strict non-decreasing sort order."""
    for col in cols:
        nulls = df.select(pl.col(col).is_null().sum()).item()
        if nulls != 0:
            raise ValueError(f"{name}: found {nulls} null values in sort column '{col}'")
        if df.schema[col].is_float():
            nans = df.select(pl.col(col).is_nan().sum()).item()
            if nans != 0:
                raise ValueError(f"{name}: found {nans} NaN values in sort column '{col}'")

    if len(cols) == 1:
        is_sorted = df.select(pl.col(cols[0]).is_sorted()).item()
    else:
        # Check lexicographical non-decreasing order via row-wise shift comparison
        checks = []
        prev_eq = pl.lit(True)
        for col in cols:
            gt = pl.col(col) > pl.col(col).shift(1)
            eq = pl.col(col) == pl.col(col).shift(1)
            checks.append(prev_eq & gt)
            prev_eq = prev_eq & eq
        combined = checks[0]
        for c in checks[1:]:
            combined = combined | c
        combined = combined | prev_eq
        is_sorted = df.slice(1).select(combined.all()).item() if df.height > 1 else True

    if not is_sorted:
        raise AssertionError(f"{name}: rows are NOT monotonically sorted by {cols}")


def ingest_sparkov(parquet_dir: Path, force: bool = False) -> Path:
    """Combine Sparkov fraudTrain.csv + fraudTest.csv, mark orig_split, sort by unix_time."""
    out_path = parquet_dir / "sparkov.parquet"
    if out_path.exists() and not force:
        print(f"[skip convert] {out_path.name} already exists")
        return out_path

    train_csv = SPARKOV_DIR / "fraudTrain.csv"
    test_csv = SPARKOV_DIR / "fraudTest.csv"
    print("[ingest] Sparkov (fraudTrain.csv + fraudTest.csv) ...")

    def _read_split(path: Path, split_name: str) -> pl.DataFrame:
        df = pl.read_csv(path, infer_schema_length=50_000)
        unnamed = [c for c in df.columns if c == "" or c.startswith("Unnamed")]
        if unnamed:
            df = df.drop(unnamed)
        return df.with_columns(pl.lit(split_name).alias("orig_split"))

    df_train = _read_split(train_csv, "train")
    df_test = _read_split(test_csv, "test")
    df = pl.concat([df_train, df_test], how="vertical")
    df = df.sort("unix_time", maintain_order=True)
    _assert_monotonic_sorted(df, ["unix_time"], "sparkov")

    tmp_out = out_path.with_suffix(".parquet.part")
    df.write_parquet(tmp_out, compression="zstd")
    os.replace(tmp_out, out_path)
    print(f"[saved] {out_path} ({df.height:,} rows, {df.width} cols)")
    return out_path


def ingest_ieee_cis(raw_dir: Path, parquet_dir: Path, force: bool = False, cleanup_zips: bool = True) -> Path:
    """Download and join IEEE-CIS train_transaction + train_identity on TransactionID, sort by TransactionDT."""
    out_path = parquet_dir / "ieee_cis.parquet"
    if out_path.exists() and not force:
        print(f"[skip convert] {out_path.name} already exists")
        return out_path

    zip_path = raw_dir / "ieeecis-fraud-detection.zip"
    download_kaggle_file(
        "https://www.kaggle.com/api/v1/datasets/download/lnasiri007/ieeecis-fraud-detection",
        zip_path,
        force=force,
    )
    extract_dir = raw_dir / "_tmp_ieee_cis"
    _extract_zip(zip_path, extract_dir)

    tx_path = extract_dir / "train_transaction.csv"
    id_path = extract_dir / "train_identity.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"Expected {tx_path} inside IEEE-CIS archive")

    print("[ingest] IEEE-CIS (train_transaction + train_identity) ...")
    # Full schema scan prevents mid-file null-to-string/float inference issues on V/id columns
    tx_df = pl.read_csv(tx_path, infer_schema_length=None)
    if id_path.exists():
        id_df = pl.read_csv(id_path, infer_schema_length=None)
        df = tx_df.join(id_df, on="TransactionID", how="left")
    else:
        df = tx_df

    df = df.sort("TransactionDT", maintain_order=True)
    _assert_monotonic_sorted(df, ["TransactionDT"], "ieee_cis")

    tmp_out = out_path.with_suffix(".parquet.part")
    df.write_parquet(tmp_out, compression="zstd")
    os.replace(tmp_out, out_path)
    print(f"[saved] {out_path} ({df.height:,} rows, {df.width} cols)")

    shutil.rmtree(extract_dir, ignore_errors=True)
    if cleanup_zips and zip_path.exists():
        zip_path.unlink()
        print(f"[cleanup] Removed {zip_path.name}")
    return out_path


def ingest_elliptic(
    raw_dir: Path, parquet_dir: Path, force: bool = False, cleanup_zips: bool = True
) -> tuple[Path, Path]:
    """Download Elliptic Bitcoin dataset and build elliptic_nodes.parquet + elliptic_edges.parquet."""
    nodes_out = parquet_dir / "elliptic_nodes.parquet"
    edges_out = parquet_dir / "elliptic_edges.parquet"
    if nodes_out.exists() and edges_out.exists() and not force:
        print(f"[skip convert] {nodes_out.name} and {edges_out.name} already exist")
        return nodes_out, edges_out

    zip_path = raw_dir / "elliptic-data-set.zip"
    download_kaggle_file(
        "https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set",
        zip_path,
        force=force,
    )
    extract_dir = raw_dir / "_tmp_elliptic"
    _extract_zip(zip_path, extract_dir)

    feat_files = list(extract_dir.rglob("elliptic_txs_features.csv"))
    cls_files = list(extract_dir.rglob("elliptic_txs_classes.csv"))
    edge_files = list(extract_dir.rglob("elliptic_txs_edgelist.csv"))
    if not (feat_files and cls_files and edge_files):
        raise FileNotFoundError("Missing expected CSVs inside elliptic-data-set.zip")

    print("[ingest] Elliptic Bitcoin (features + classes + edgelist) ...")
    feat_cols = ["txId", "time_step"] + [f"f{i}" for i in range(1, 166)]
    feat_df = pl.read_csv(
        feat_files[0],
        has_header=False,
        new_columns=feat_cols,
        schema_overrides={"txId": pl.Int64, "time_step": pl.Int32},
    )
    cls_df = pl.read_csv(
        cls_files[0],
        has_header=True,
        schema_overrides={"txId": pl.Int64, "class": pl.String},
    ).with_columns(
        pl.when(pl.col("class") == "1")
        .then(1)
        .when(pl.col("class") == "2")
        .then(0)
        .otherwise(-1)
        .cast(pl.Int8)
        .alias("class")
    )

    nodes_df = (
        feat_df.join(cls_df, on="txId", how="left")
        .with_columns(pl.col("class").fill_null(-1).cast(pl.Int8))
    )
    # Reorder so metadata/target columns sit upfront
    ordered_cols = ["txId", "time_step", "class"] + [f"f{i}" for i in range(1, 166)]
    nodes_df = nodes_df.select(ordered_cols).sort(["time_step", "txId"], maintain_order=True)
    _assert_monotonic_sorted(nodes_df, ["time_step", "txId"], "elliptic_nodes")

    edges_df = pl.read_csv(
        edge_files[0],
        has_header=True,
        schema_overrides={"txId1": pl.Int64, "txId2": pl.Int64},
    ).select(["txId1", "txId2"])

    tmp_nodes = nodes_out.with_suffix(".parquet.part")
    nodes_df.write_parquet(tmp_nodes, compression="zstd")
    os.replace(tmp_nodes, nodes_out)
    print(f"[saved] {nodes_out} ({nodes_df.height:,} rows, {nodes_df.width} cols)")

    tmp_edges = edges_out.with_suffix(".parquet.part")
    edges_df.write_parquet(tmp_edges, compression="zstd")
    os.replace(tmp_edges, edges_out)
    print(f"[saved] {edges_out} ({edges_df.height:,} rows, {edges_df.width} cols)")

    shutil.rmtree(extract_dir, ignore_errors=True)
    if cleanup_zips and zip_path.exists():
        zip_path.unlink()
        print(f"[cleanup] Removed {zip_path.name}")
    return nodes_out, edges_out


def ingest_paysim(raw_dir: Path, parquet_dir: Path, force: bool = False, cleanup_zips: bool = True) -> Path:
    """Download PaySim mobile money dataset and write chronological paysim.parquet."""
    out_path = parquet_dir / "paysim.parquet"
    if out_path.exists() and not force:
        print(f"[skip convert] {out_path.name} already exists")
        return out_path

    zip_path = raw_dir / "paysim1.zip"
    download_kaggle_file(
        "https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1",
        zip_path,
        force=force,
    )
    extract_dir = raw_dir / "_tmp_paysim"
    _extract_zip(zip_path, extract_dir)
    csv_files = list(extract_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV found inside paysim1.zip")

    print(f"[ingest] PaySim ({csv_files[0].name}) ...")
    df = pl.read_csv(csv_files[0], infer_schema_length=50_000)
    df = df.sort("step", maintain_order=True)
    _assert_monotonic_sorted(df, ["step"], "paysim")

    tmp_out = out_path.with_suffix(".parquet.part")
    df.write_parquet(tmp_out, compression="zstd")
    os.replace(tmp_out, out_path)
    print(f"[saved] {out_path} ({df.height:,} rows, {df.width} cols)")

    shutil.rmtree(extract_dir, ignore_errors=True)
    if cleanup_zips and zip_path.exists():
        zip_path.unlink()
        print(f"[cleanup] Removed {zip_path.name}")
    return out_path


def ingest_ibm_aml(raw_dir: Path, parquet_dir: Path, force: bool = False, cleanup_zips: bool = True) -> Path:
    """Download HI-Small_Trans.csv, resolve duplicate Account col, parse unix_time, sort strictly."""
    out_path = parquet_dir / "ibm_aml.parquet"
    if out_path.exists() and not force:
        print(f"[skip convert] {out_path.name} already exists")
        return out_path

    csv_path = raw_dir / "HI-Small_Trans.csv"
    download_path = raw_dir / "HI-Small_Trans.download"
    extract_dir = raw_dir / "_tmp_ibm_aml"
    downloaded_zip = False

    if not csv_path.exists() or force:
        download_kaggle_file(
            "https://www.kaggle.com/api/v1/datasets/download/"
            "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv",
            download_path,
            force=force,
        )
        with download_path.open("rb") as fh:
            magic = fh.read(2)
        if magic == b"PK":
            downloaded_zip = True
            _extract_zip(download_path, extract_dir)
            found = list(extract_dir.rglob("*.csv"))
            if not found:
                raise FileNotFoundError("No CSV found inside HI-Small_Trans download zip")
            csv_input = found[0]
        else:
            os.replace(download_path, csv_path)
            csv_input = csv_path
    else:
        csv_input = csv_path

    print(f"[ingest] IBM AML ({csv_input.name}) ...")
    df = pl.read_csv(
        csv_input,
        has_header=True,
        schema_overrides={
            "From Bank": pl.String,
            "Account": pl.String,
            "To Bank": pl.String,
            "Account_duplicated_0": pl.String,
        },
        infer_schema_length=50_000,
    ).rename(
        {
            "Timestamp": "timestamp",
            "From Bank": "from_bank",
            "Account": "from_account",
            "To Bank": "to_bank",
            "Account_duplicated_0": "to_account",
            "Amount Received": "amount_received",
            "Receiving Currency": "receiving_currency",
            "Amount Paid": "amount_paid",
            "Payment Currency": "payment_currency",
            "Payment Format": "payment_format",
            "Is Laundering": "is_laundering",
        }
    )

    df = df.with_columns(
        pl.col("timestamp")
        .str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M", strict=True)
        .dt.epoch("s")
        .cast(pl.Int64)
        .alias("unix_time")
    )
    df = df.sort("unix_time", maintain_order=True)
    _assert_monotonic_sorted(df, ["unix_time"], "ibm_aml")

    tmp_out = out_path.with_suffix(".parquet.part")
    df.write_parquet(tmp_out, compression="zstd")
    os.replace(tmp_out, out_path)
    print(f"[saved] {out_path} ({df.height:,} rows, {df.width} cols)")

    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    if cleanup_zips and downloaded_zip and download_path.exists():
        download_path.unlink()
        print(f"[cleanup] Removed {download_path.name}")
    return out_path


def build_duckdb_and_registry(
    parquet_dir: Path, db_path: Path, registry_json_path: Path
) -> list[dict[str, Any]]:
    """Register Parquet views + dataset_registry in DuckDB and export verified JSON registry."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    registry_json_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))

    specs = [
        {
            "dataset_id": "sparkov",
            "view_name": "v_sparkov",
            "parquet_file": "sparkov.parquet",
            "domain": "Credit Card Fraud",
            "data_origin": "Realistic Simulator",
            "label_expr": "COUNT(*)",
            "fraud_expr": "SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END)",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT cc_num) AS n_cards,
                    COUNT(DISTINCT merchant) AS n_merchants
                FROM v_sparkov
            """,
            "ts_col": "unix_time",
            "split_query": """
                SELECT
                    orig_split,
                    COUNT(*) AS rows,
                    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_rows,
                    MIN(unix_time) AS min_ts,
                    MAX(unix_time) AS max_ts,
                    MIN(trans_date_trans_time) AS min_dt,
                    MAX(trans_date_trans_time) AS max_dt
                FROM v_sparkov
                GROUP BY orig_split
                ORDER BY min_ts
            """,
        },
        {
            "dataset_id": "ieee_cis",
            "view_name": "v_ieee_cis",
            "parquet_file": "ieee_cis.parquet",
            "domain": "E-Commerce Fraud",
            "data_origin": "Real-World",
            "label_expr": "COUNT(*)",
            "fraud_expr": "SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END)",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT card1) AS n_card1,
                    COUNT(DISTINCT addr1) AS n_addr1,
                    COUNT(DISTINCT P_emaildomain) AS n_p_emaildomain
                FROM v_ieee_cis
            """,
            "ts_col": "TransactionDT",
            "split_query": None,
        },
        {
            "dataset_id": "elliptic_nodes",
            "view_name": "v_elliptic_nodes",
            "parquet_file": "elliptic_nodes.parquet",
            "domain": "Cryptocurrency Illicit Transactions (Nodes)",
            "data_origin": "Real-World",
            "label_expr": "SUM(CASE WHEN class IN (0, 1) THEN 1 ELSE 0 END)",
            "fraud_expr": "SUM(CASE WHEN class = 1 THEN 1 ELSE 0 END)",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT txId) AS n_tx_nodes,
                    COUNT(DISTINCT time_step) AS n_time_steps,
                    SUM(CASE WHEN class = -1 THEN 1 ELSE 0 END) AS n_unknown
                FROM v_elliptic_nodes
            """,
            "ts_col": "time_step",
            "split_query": """
                SELECT
                    CASE WHEN time_step <= 34 THEN 'train_1_34' ELSE 'test_35_49' END AS std_split,
                    COUNT(*) AS rows,
                    SUM(CASE WHEN class IN (0, 1) THEN 1 ELSE 0 END) AS labeled_rows,
                    SUM(CASE WHEN class = 1 THEN 1 ELSE 0 END) AS fraud_rows,
                    MIN(time_step) AS min_step,
                    MAX(time_step) AS max_step
                FROM v_elliptic_nodes
                GROUP BY 1
                ORDER BY min_step
            """,
        },
        {
            "dataset_id": "elliptic_edges",
            "view_name": "v_elliptic_edges",
            "parquet_file": "elliptic_edges.parquet",
            "domain": "Cryptocurrency Illicit Transactions (Edges)",
            "data_origin": "Real-World",
            "label_expr": "0",
            "fraud_expr": "0",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT txId1) AS n_src_nodes,
                    COUNT(DISTINCT txId2) AS n_dst_nodes
                FROM v_elliptic_edges
            """,
            "ts_col": None,
            "split_query": None,
        },
        {
            "dataset_id": "paysim",
            "view_name": "v_paysim",
            "parquet_file": "paysim.parquet",
            "domain": "Mobile Money Fraud",
            "data_origin": "Realistic Simulator",
            "label_expr": "COUNT(*)",
            "fraud_expr": "SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END)",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT nameOrig) AS n_orig_accounts,
                    COUNT(DISTINCT nameDest) AS n_dest_accounts,
                    COUNT(DISTINCT type) AS n_tx_types
                FROM v_paysim
            """,
            "ts_col": "step",
            "split_query": None,
        },
        {
            "dataset_id": "ibm_aml",
            "view_name": "v_ibm_aml",
            "parquet_file": "ibm_aml.parquet",
            "domain": "Anti-Money Laundering (Multi-Bank)",
            "data_origin": "Realistic Simulator",
            "label_expr": "COUNT(*)",
            "fraud_expr": "SUM(CASE WHEN is_laundering = 1 THEN 1 ELSE 0 END)",
            "entity_query": """
                SELECT
                    COUNT(DISTINCT from_bank || ':' || from_account) AS n_from_accounts,
                    COUNT(DISTINCT to_bank || ':' || to_account) AS n_to_accounts,
                    COUNT(DISTINCT from_bank) AS n_from_banks,
                    COUNT(DISTINCT to_bank) AS n_to_banks
                FROM v_ibm_aml
            """,
            "ts_col": "unix_time",
            "split_query": None,
        },
    ]

    con.execute("DROP TABLE IF EXISTS dataset_registry;")
    con.execute(
        """
        CREATE TABLE dataset_registry (
            dataset_id VARCHAR PRIMARY KEY,
            domain VARCHAR,
            data_origin VARCHAR,
            total_rows BIGINT,
            labeled_rows BIGINT,
            fraud_rows BIGINT,
            fraud_rate DOUBLE,
            entity_summary VARCHAR,
            parquet_path VARCHAR
        );
        """
    )

    registry_records: list[dict[str, Any]] = []

    for spec in specs:
        pq_path = parquet_dir / spec["parquet_file"]
        pq_str = str(pq_path)
        view_name = spec["view_name"]
        con.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{pq_str}');")

        total_rows, labeled_rows, fraud_rows = con.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT AS total_rows,
                ({spec['label_expr']})::BIGINT AS labeled_rows,
                ({spec['fraud_expr']})::BIGINT AS fraud_rows
            FROM {view_name}
            """
        ).fetchone()

        fraud_rate = (fraud_rows / labeled_rows) if labeled_rows > 0 else None

        ent_cur = con.execute(spec["entity_query"])
        ent_cols = [d[0] for d in ent_cur.description]
        ent_vals = ent_cur.fetchone()
        entity_counts = dict(zip(ent_cols, ent_vals))
        entity_summary = ", ".join(f"{k}={v:,}" for k, v in entity_counts.items())

        cols_info = con.execute(f"DESCRIBE SELECT * FROM {view_name};").fetchall()
        columns = [row[0] for row in cols_info]

        ts_col = spec["ts_col"]
        if ts_col is not None:
            ts_min, ts_max, ts_nulls = con.execute(
                f"""
                SELECT
                    MIN({ts_col}),
                    MAX({ts_col}),
                    SUM(CASE WHEN {ts_col} IS NULL THEN 1 ELSE 0 END)
                FROM {view_name}
                """
            ).fetchone()
            # Also report chronological 70/15/15 quantile boundaries
            q70, q85 = con.execute(
                f"""
                SELECT
                    QUANTILE_CONT({ts_col}, 0.70),
                    QUANTILE_CONT({ts_col}, 0.85)
                FROM {view_name}
                """
            ).fetchone()
            chrono_quantiles = {"p70": float(q70), "p85": float(q85)}
        else:
            ts_min = ts_max = ts_nulls = None
            chrono_quantiles = None

        splits = None
        if spec["split_query"] is not None:
            sp_cur = con.execute(spec["split_query"])
            sp_cols = [d[0] for d in sp_cur.description]
            splits = [dict(zip(sp_cols, row)) for row in sp_cur.fetchall()]

        con.execute(
            """
            INSERT INTO dataset_registry (
                dataset_id, domain, data_origin, total_rows,
                labeled_rows, fraud_rows, fraud_rate, entity_summary, parquet_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                spec["dataset_id"],
                spec["domain"],
                spec["data_origin"],
                int(total_rows),
                int(labeled_rows),
                int(fraud_rows),
                float(fraud_rate) if fraud_rate is not None else None,
                entity_summary,
                pq_str,
            ],
        )

        record = {
            "dataset_id": spec["dataset_id"],
            "view_name": view_name,
            "domain": spec["domain"],
            "data_origin": spec["data_origin"],
            "total_rows": int(total_rows),
            "labeled_rows": int(labeled_rows),
            "fraud_rows": int(fraud_rows),
            "fraud_rate": float(fraud_rate) if fraud_rate is not None else None,
            "entity_counts": entity_counts,
            "entity_summary": entity_summary,
            "parquet_path": pq_str,
            "file_size_bytes": pq_path.stat().st_size,
            "num_columns": len(columns),
            "columns": columns,
            "timestamp_col": ts_col,
            "timestamp_min": ts_min,
            "timestamp_max": ts_max,
            "null_timestamp_count": int(ts_nulls) if ts_nulls is not None else None,
            "chrono_quantiles_70_85": chrono_quantiles,
            "predefined_splits": splits,
        }
        registry_records.append(record)

    con.close()

    with registry_json_path.open("w", encoding="utf-8") as fh:
        json.dump({"duckdb_path": str(db_path), "datasets": registry_records}, fh, indent=2)
    print(f"[saved] DuckDB registry at {db_path}")
    print(f"[saved] JSON summary at {registry_json_path}")
    return registry_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest GraphGuard financial fraud & AML lakehouse.")
    parser.add_argument("--lakehouse-root", type=Path, default=LAKEHOUSE_ROOT)
    parser.add_argument("--registry-json", type=Path, default=DEFAULT_REGISTRY_JSON)
    parser.add_argument("--force", action="store_true", help="Force re-download and reconversion.")
    parser.add_argument("--keep-zips", action="store_true", help="Keep raw .zip archives after conversion.")
    args = parser.parse_args()

    raw_dir = args.lakehouse_root / "raw"
    parquet_dir = args.lakehouse_root / "parquet"
    db_path = args.lakehouse_root / "graphguard.duckdb"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    cleanup_zips = not args.keep_zips

    ingest_sparkov(parquet_dir, force=args.force)
    ingest_ieee_cis(raw_dir, parquet_dir, force=args.force, cleanup_zips=cleanup_zips)
    ingest_elliptic(raw_dir, parquet_dir, force=args.force, cleanup_zips=cleanup_zips)
    ingest_paysim(raw_dir, parquet_dir, force=args.force, cleanup_zips=cleanup_zips)
    ingest_ibm_aml(raw_dir, parquet_dir, force=args.force, cleanup_zips=cleanup_zips)

    records = build_duckdb_and_registry(parquet_dir, db_path, args.registry_json)
    print("\n=== Lakehouse Summary ===")
    for r in records:
        fr_str = f"{r['fraud_rate']*100:.4f}%" if r["fraud_rate"] is not None else "N/A"
        print(
            f"- {r['dataset_id']} ({r['view_name']}): "
            f"rows={r['total_rows']:,}, labeled={r['labeled_rows']:,}, "
            f"fraud={r['fraud_rows']:,} ({fr_str}), cols={r['num_columns']}, "
            f"entities=[{r['entity_summary']}]"
        )


if __name__ == "__main__":
    main()
