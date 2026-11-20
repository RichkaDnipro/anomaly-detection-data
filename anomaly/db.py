from pathlib import Path

import duckdb
import pandas as pd

from anomaly.config import RAW_DIR, RAW_TABLES, SQL_DIR


def _sql(name: str) -> str:
    return (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")


def connect(raw_dir: Path = RAW_DIR) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for table, file in RAW_TABLES.items():
        path = (raw_dir / file).as_posix()
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_csv_auto('{path}')")
    return con


def build_order_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(_sql("order_features")).df()


def run_rules(order_features: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("order_features", order_features)
    flags = con.execute(_sql("rules")).df().set_index("order_id")
    con.close()
    return flags.astype(bool)
