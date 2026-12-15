"""Load the raw text files into one DuckDB database, exactly as they are.

Run from the project folder, after download.py:
    python3 src/load.py

Creates data/mine_safety.duckdb with one raw_* table per file. Every column is
loaded as text, with only the outer quote marks removed; clean.py sets proper types.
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

UTF8_DIR = ROOT / "data" / "utf8"   # repaired copies of files with mixed encodings

# MSHA wraps text in quote marks but does not escape quote marks inside a value,
# e.g. "PORTABLE PLANT "B"", which breaks a normal CSV reader. So quote marks are
# read as ordinary characters, and strip_quotes() removes the outer pair after.
READ_OPTS = "encoding='utf-8', quote=''"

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


def to_utf8(path: Path) -> tuple[Path, int]:
    """Most lines are UTF-8, but a few names hold Windows-1252 characters such as
    a curly apostrophe, and DuckDB drops those rows. Decode each such line as
    Windows-1252 and write a UTF-8 copy. Returns the file to read and the lines fixed."""
    UTF8_DIR.mkdir(parents=True, exist_ok=True)
    out = UTF8_DIR / path.name
    fixed = 0
    with open(path, "rb") as src, open(out, "w", encoding="utf-8", newline="") as dst:
        for line in src:
            try:
                dst.write(line.decode("utf-8"))
            except UnicodeDecodeError:
                dst.write(line.decode("cp1252", errors="replace"))
                fixed += 1
    if fixed == 0:
        out.unlink()
        return path, 0
    return out, fixed


def read_sql(path: Path, table: str, opts: str) -> str:
    quoted = str(path).replace("'", "''")
    return (
        f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv('{quoted}', "
        f"delim='|', header=true, all_varchar=true, {opts})"
    )


def strip_quotes(con: duckdb.DuckDBPyConnection, table: str) -> None:
    """Remove the outer quote marks from every value, and spaces around column names."""
    cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
    select = ", ".join(
        f"""CASE WHEN length("{c}") >= 2 AND "{c}" LIKE '"%"' THEN "{c}"[2:-2] """
        f"""ELSE "{c}" END AS "{c.strip()}\""""
        for c in (c.replace('"', '""') for c in cols)
    )
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT {select} FROM {table}")


def load_one(con: duckdb.DuckDBPyConnection, path: Path, table: str) -> None:
    con.execute(f"DROP TABLE IF EXISTS rejected_rows_{table}")
    lines = count_data_lines(path)
    src, fixed = to_utf8(path)
    note = f"{fixed:,} lines converted from Windows-1252 to UTF-8" if fixed else "read as UTF-8"
    try:
        con.execute(read_sql(src, table, READ_OPTS))
    except duckdb.Error as e:
        # A row did not split into the right columns. Load what can be read, and
        # keep the bad rows in their own table so they can be checked by hand.
        last_error = str(e).splitlines()[0]
        opts = (
            f"{READ_OPTS}, store_rejects=true, "
            f"rejects_table='tmp_rejects_{table}', rejects_scan='tmp_scan_{table}'"
        )
        con.execute(read_sql(src, table, opts))
        con.execute(
            f"CREATE OR REPLACE TABLE rejected_rows_{table} AS "
            f"SELECT * FROM tmp_rejects_{table}"
        )
        bad = con.execute(f"SELECT count(DISTINCT line) FROM rejected_rows_{table}").fetchone()[0]
        note += f". {bad:,} rows unreadable, kept in rejected_rows_{table}. First error: {last_error}"

    strip_quotes(con, table)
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
