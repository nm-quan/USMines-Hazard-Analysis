"""Load the raw text files into one DuckDB database, exactly as they are.

Run from the project folder, after download.py:
    python3 src/load.py

Creates data/mine_safety.duckdb with one raw_* table per file. Every column is
loaded as text so nothing is changed on the way in; clean.py sets proper types.
Each load is written to the cleaning_log table: lines in the file against rows
loaded, the reader settings that worked, and any rows that could not be read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "mine_safety.duckdb"

# Folder in data/raw (named after the zip) -> table in the database.
TABLES = {
    "Accidents": "raw_accidents",
    "Violations": "raw_violations",
    "Inspections": "raw_inspections",
    "MinesProdQuarterly": "raw_mine_hours",
    "ContractorProdQuarterly": "raw_contractor_hours",
    "Mines": "raw_mines",
}

# Reader settings to try in order. The first that reads every row wins.
ATTEMPTS = [
    "encoding='utf-8'",
    "encoding='latin-1'",              # older files often use this encoding
    "encoding='latin-1', quote=''",    # treat quote marks as ordinary characters
]

LOG_DDL = """
CREATE TABLE IF NOT EXISTS cleaning_log (
    stage      VARCHAR,
    step       VARCHAR,
    table_name VARCHAR,
    rows_in    BIGINT,
    rows_out   BIGINT,
    note       VARCHAR,
    logged_at  TIMESTAMP DEFAULT current_timestamp
)
"""


def count_data_lines(path: Path) -> int:
    """Lines in the file minus the header, read in chunks so big files are fine."""
    lines, last = 0, b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        lines += 1  # the last line has no line break
    return max(lines - 1, 0)


def find_text_file(folder: Path) -> Path | None:
    """The biggest .txt file in the folder (each zip holds one data file)."""
    if not folder.exists():
        return None
    files = sorted(folder.glob("*.txt"), key=lambda p: p.stat().st_size, reverse=True)
    return files[0] if files else None


def read_sql(path: Path, table: str, opts: str) -> str:
    quoted = str(path).replace("'", "''")
    return (
        f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv('{quoted}', "
        f"delim='|', header=true, all_varchar=true, {opts})"
    )


def load_one(con: duckdb.DuckDBPyConnection, path: Path, table: str) -> None:
    lines = count_data_lines(path)
    last_error = ""
    for opts in ATTEMPTS:
        try:
            con.execute(read_sql(path, table, opts))
            note = f"read with {opts}"
            break
        except duckdb.Error as e:
            last_error = str(e).splitlines()[0]
    else:
        # Every setting hit a bad row. Load what can be read, and keep the bad
        # rows in their own table so they can be checked by hand.
        opts = (
            "encoding='latin-1', store_rejects=true, "
            f"rejects_table='tmp_rejects_{table}', rejects_scan='tmp_scan_{table}'"
        )
        con.execute(read_sql(path, table, opts))
        con.execute(
            f"CREATE OR REPLACE TABLE rejected_rows_{table} AS "
            f"SELECT * FROM tmp_rejects_{table}"
        )
        bad = con.execute(f"SELECT count(DISTINCT line) FROM rejected_rows_{table}").fetchone()[0]
        note = f"{bad:,} rows unreadable, kept in rejected_rows_{table}. First error: {last_error}"

    rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    cols = len(con.execute(f"DESCRIBE {table}").fetchall())
    if rows != lines:
        note += f". Lines and rows differ by {lines - rows:,}: check before cleaning"
    con.execute(
        "INSERT INTO cleaning_log (stage, step, table_name, rows_in, rows_out, note) "
        "VALUES ('load', ?, ?, ?, ?, ?)",
        [f"load {path.name} ({cols} columns)", table, lines, rows, note],
    )
    flag = "" if rows == lines else "   <- check"
    print(f"  {table:<22} {lines:>12,} lines {rows:>12,} rows{flag}")


def main() -> int:
    if not RAW_DIR.exists():
        print("No data/raw folder yet. Run: python src/download.py")
        return 1
    con = duckdb.connect(str(DB_PATH))
    con.execute(LOG_DDL)
    con.execute("DELETE FROM cleaning_log WHERE stage = 'load'")

    missing = []
    print("Loading into", DB_PATH.relative_to(ROOT))
    for folder, table in TABLES.items():
        path = find_text_file(RAW_DIR / folder)
        if path is None:
            missing.append(folder)
            continue
        load_one(con, path, table)
    con.close()

    if missing:
        print("\nNo text file found for:", ", ".join(missing))
        print("Run python src/download.py, or check the folders in data/raw.")
    print("\nNext: python src/clean.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
