"""Build clean tables for coal mines, 2015 to 2025, and log every rule.

Run from the project folder, after load.py:
    python src/clean.py

Each rule that removes rows is written to the cleaning_log table with the row
counts before and after, and the whole log is saved to reports/cleaning_log.md
for the README. Change a rule, run this again, and the log updates itself.

Tables it builds:
    mine_hours    one row per mine and quarter, with hours worked
    accidents     one row per injured mine employee, typed and trimmed
    violations    one row per danger an inspector cited
    inspections   one row per inspector visit
    mines         one row per coal mine: type, status and location
    mine_quarter  mine_hours plus injury, danger and inspection counts: the analysis table
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mine_safety.duckdb"
REPORT = ROOT / "reports" / "cleaning_log.md"
FIRST_YEAR, LAST_YEAR = 2015, 2025

# Degree of injury codes, from the accidents definition file:
#   01 fatality                          04 days away and restricted activity
#   02 permanent disability              05 restricted activity only
#   03 days away from work only          06 no days away, no restrictions
# Left out: 00 accident only, 07 occupational illness, 08 natural causes,
#   09 non-employees, 10 all other cases including first aid.
INJURY_CODES = "('01', '02', '03', '04', '05', '06')"
LOST_TIME_CODES = "('01', '02', '03', '04')"  # lost time injuries (LTI)
SERIOUS_CODES = "('01', '02')"                # death or permanent disability

YEARS = f"TRY_CAST(CAL_YR AS INTEGER) BETWEEN {FIRST_YEAR} AND {LAST_YEAR}"
COAL = "upper(trim(COAL_METAL_IND)) = 'C'"
DATE_FORMATS = "['%m/%d/%Y', '%Y-%m-%d', '%d-%b-%y']"

# A mine counts as coal when it reports its hours as coal. The other files carry
# their own coal/metal flag, which disagrees for some mines, so their rows are
# matched to this list by mine number instead.
COAL_MINE = f"""lpad(trim(MINE_ID), 7, '0') IN (
    SELECT lpad(trim(MINE_ID), 7, '0') FROM raw_mine_hours WHERE {COAL} AND {YEARS})"""
COAL_MINE_NOTE = ("Mines that report their hours as coal. This file's own coal/metal "
                  "flag disagrees for some mines, so rows are matched by mine number.")


def rows(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def log(con, step: str, table: str, rows_in: int, rows_out: int, note: str = "") -> None:
    con.execute(
        "INSERT INTO cleaning_log (stage, step, table_name, rows_in, rows_out, note) "
        "VALUES ('clean', ?, ?, ?, ?, ?)",
        [step, table, rows_in, rows_out, note],
    )
    print(f"  {table:<13} {step:<52} {rows_in:>10,} -> {rows_out:>10,}")


def rule(con, table: str, step: str, sql: str, note: str = "") -> None:
    """Replace `table` with `sql` (which reads from it) and log the row change."""
    before = rows(con, table)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS {sql}")
    log(con, step, table, before, rows(con, table), note)


def check(con, step: str, table: str, sql: str, note: str = "") -> int:
    """Count rows that need a look, without removing them."""
    n = con.execute(sql).fetchone()[0]
    con.execute(
        "INSERT INTO cleaning_log (stage, step, table_name, rows_in, rows_out, note) "
        "VALUES ('check', ?, ?, ?, NULL, ?)",
        [step, table, n, note],
    )
    print(f"  check: {step}: {n:,}")
    return n


def clean_accidents(con) -> None:
    con.execute("CREATE OR REPLACE TABLE accidents AS SELECT * FROM raw_accidents")
    rule(con, "accidents", "keep coal mines", f"SELECT * FROM accidents WHERE {COAL_MINE}",
         COAL_MINE_NOTE)
    rule(con, "accidents", f"keep {FIRST_YEAR} to {LAST_YEAR}",
         f"SELECT * FROM accidents WHERE {YEARS}")
    rule(con, "accidents", "keep mine employees, drop contractors",
         "SELECT * FROM accidents WHERE nullif(trim(CONTRACTOR_ID), '') IS NULL",
         "Contractor hours are reported by contractor company, not by mine, "
         "so contractor injuries cannot be matched to a mine's hours.")
    rule(con, "accidents", "keep injuries (degree codes 01 to 06)",
         f"SELECT * FROM accidents WHERE lpad(trim(DEGREE_INJURY_CD), 2, '0') IN {INJURY_CODES}",
         "Drops accidents with no injury, illnesses, natural causes, "
         "non-employees and first aid cases.")
    rule(con, "accidents", "set types and trim text", f"""
        SELECT
            lpad(trim(MINE_ID), 7, '0')                       AS mine_id,
            trim(DOCUMENT_NO)                                 AS document_no,
            try_strptime(trim(ACCIDENT_DT), {DATE_FORMATS})::DATE AS accident_date,
            CAST(CAL_YR AS INTEGER)                           AS cal_yr,
            CAST(CAL_QTR AS INTEGER)                          AS cal_qtr,
            lpad(trim(DEGREE_INJURY_CD), 2, '0')              AS degree_cd,
            trim(DEGREE_INJURY)                               AS degree,
            CASE WHEN lpad(trim(DEGREE_INJURY_CD), 2, '0') IN {LOST_TIME_CODES}
                 THEN 'lost time' ELSE 'minor' END            AS severity,
            lpad(trim(DEGREE_INJURY_CD), 2, '0') IN {SERIOUS_CODES} AS serious,
            trim(CLASSIFICATION)                              AS classification,
            trim(ACCIDENT_TYPE)                               AS accident_type,
            trim(NATURE_INJURY)                               AS nature_of_injury,
            trim(INJ_BODY_PART)                               AS body_part,
            trim(INJURY_SOURCE)                               AS injury_source,
            trim(OCCUPATION)                                  AS occupation,
            trim(ACTIVITY)                                    AS activity,
            trim(SUBUNIT)                                     AS subunit,
            TRY_CAST(TOT_EXPER AS DOUBLE)                     AS total_experience_yrs,
            TRY_CAST(MINE_EXPER AS DOUBLE)                    AS mine_experience_yrs,
            TRY_CAST(JOB_EXPER AS DOUBLE)                     AS job_experience_yrs,
            TRY_CAST(DAYS_LOST AS INTEGER)                    AS days_lost,
            TRY_CAST(DAYS_RESTRICT AS INTEGER)                AS days_restricted,
            TRY_CAST(ACCIDENT_TIME AS INTEGER)                AS accident_time,
            TRY_CAST(SHIFT_BEGIN_TIME AS INTEGER)             AS shift_begin_time,
            trim(NARRATIVE)                                   AS narrative
        FROM accidents""")
    check(con, "accident dates that could not be read", "accidents",
          "SELECT count(*) FROM accidents WHERE accident_date IS NULL")


def clean_violations(con) -> None:
    con.execute("CREATE OR REPLACE TABLE violations AS SELECT * FROM raw_violations")
    rule(con, "violations", "keep coal mines", f"SELECT * FROM violations WHERE {COAL_MINE}",
         COAL_MINE_NOTE)
    rule(con, "violations", f"keep {FIRST_YEAR} to {LAST_YEAR}",
         f"SELECT * FROM violations WHERE {YEARS}")
    rule(con, "violations", "set types and trim text", f"""
        SELECT
            trim(EVENT_NO)                                    AS event_no,
            trim(VIOLATION_NO)                                AS violation_no,
            lpad(trim(MINE_ID), 7, '0')                       AS mine_id,
            trim(VIOLATOR_TYPE_CD)                            AS violator_type,
            CAST(CAL_YR AS INTEGER)                           AS cal_yr,
            CAST(CAL_QTR AS INTEGER)                          AS cal_qtr,
            try_strptime(trim(VIOLATION_ISSUE_DT), {DATE_FORMATS})::DATE AS issue_date,
            coalesce(upper(trim(SIG_SUB)) = 'Y', false)       AS serious_danger,
            trim(LIKELIHOOD)                                  AS likelihood,
            trim(INJ_ILLNESS)                                 AS expected_injury,
            trim(NEGLIGENCE)                                  AS negligence,
            TRY_CAST(NO_AFFECTED AS INTEGER)                  AS people_affected,
            trim(PART_SECTION)                                AS rule_broken,
            TRY_CAST(PROPOSED_PENALTY AS DOUBLE)              AS proposed_penalty
        FROM violations""")


def clean_inspections(con) -> None:
    con.execute("CREATE OR REPLACE TABLE inspections AS SELECT * FROM raw_inspections")
    rule(con, "inspections", "keep coal mines", f"SELECT * FROM inspections WHERE {COAL_MINE}",
         COAL_MINE_NOTE)
    rule(con, "inspections", f"keep {FIRST_YEAR} to {LAST_YEAR}",
         f"SELECT * FROM inspections WHERE {YEARS}")
    rule(con, "inspections", "set types and trim text", f"""
        SELECT
            trim(EVENT_NO)                                    AS event_no,
            lpad(trim(MINE_ID), 7, '0')                       AS mine_id,
            CAST(CAL_YR AS INTEGER)                           AS cal_yr,
            CAST(CAL_QTR AS INTEGER)                          AS cal_qtr,
            try_strptime(trim(INSPECTION_BEGIN_DT), {DATE_FORMATS})::DATE AS begin_date,
            try_strptime(trim(INSPECTION_END_DT), {DATE_FORMATS})::DATE   AS end_date,
            trim(ACTIVITY_CODE)                               AS activity_code,
            trim(ACTIVITY)                                    AS activity,
            trim(ACTIVITY_CODE) = 'E01'                       AS regular_inspection,
            TRY_CAST(NBR_INSPECTOR AS INTEGER)                AS inspectors,
            coalesce(TRY_CAST("SUM(TOTAL_ON_SITE_HOURS)" AS DOUBLE), 0) AS on_site_hours
        FROM inspections""")


def clean_mines(con) -> None:
    con.execute("CREATE OR REPLACE TABLE mines AS SELECT * FROM raw_mines")
    rule(con, "mines", "keep coal mines", f"SELECT * FROM mines WHERE {COAL_MINE}",
         COAL_MINE_NOTE)
    rule(con, "mines", "set types and trim text", f"""
        SELECT
            lpad(trim(MINE_ID), 7, '0')                       AS mine_id,
            trim(CURRENT_MINE_NAME)                           AS mine_name,
            coalesce(nullif(trim(CURRENT_MINE_TYPE), ''), 'Unknown') AS mine_type,
            trim(CURRENT_MINE_STATUS)                         AS status,
            try_strptime(trim(CURRENT_STATUS_DT), {DATE_FORMATS})::DATE AS status_date,
            trim(STATE)                                       AS state,
            trim(FIPS_CNTY_NM)                                AS county,
            trim(CURRENT_CONTROLLER_NAME)                     AS controller,
            trim(CURRENT_OPERATOR_NAME)                       AS operator,
            trim(CURRENT_103I)                                AS methane_spot_checks,
            TRY_CAST(LATITUDE AS DOUBLE)                      AS latitude,
            TRY_CAST(LONGITUDE AS DOUBLE)                     AS longitude
        FROM mines""")


def clean_hours(con) -> None:
    con.execute("CREATE OR REPLACE TABLE mine_hours AS SELECT * FROM raw_mine_hours")
    rule(con, "mine_hours", "keep coal mines", f"SELECT * FROM mine_hours WHERE {COAL}")
    rule(con, "mine_hours", f"keep {FIRST_YEAR} to {LAST_YEAR}",
         f"SELECT * FROM mine_hours WHERE {YEARS}")
    rule(con, "mine_hours", "drop missing or negative hours",
         "SELECT * FROM mine_hours WHERE TRY_CAST(HOURS_WORKED AS DOUBLE) >= 0")
    rule(con, "mine_hours", "add up subunits into one row per mine and quarter", """
        SELECT
            lpad(trim(MINE_ID), 7, '0')                 AS mine_id,
            CAST(CAL_YR AS INTEGER)                     AS cal_yr,
            CAST(CAL_QTR AS INTEGER)                    AS cal_qtr,
            any_value(trim(CURR_MINE_NM))               AS mine_name,
            any_value(trim(STATE))                      AS state,
            sum(TRY_CAST(HOURS_WORKED AS DOUBLE))       AS hours_worked,
            sum(TRY_CAST(AVG_EMPLOYEE_CNT AS DOUBLE))   AS avg_employees
        FROM mine_hours
        GROUP BY 1, 2, 3""",
         "A mine reports hours separately for each part, such as underground and surface.")
    rule(con, "mine_hours", "drop quarters with no hours worked",
         "SELECT * FROM mine_hours WHERE hours_worked > 0",
         "No work means no injury rate for that quarter.")


def build_mine_quarter(con) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE mine_quarter AS
        WITH inj AS (
            SELECT mine_id, cal_yr, cal_qtr,
                   count(*)                                       AS injuries,
                   count(*) FILTER (WHERE severity = 'lost time') AS lost_time_injuries,
                   count(*) FILTER (WHERE severity = 'minor')     AS minor_injuries,
                   count(*) FILTER (WHERE serious)                AS serious_injuries
            FROM accidents GROUP BY 1, 2, 3
        ),
        dangers AS (
            SELECT mine_id, cal_yr, cal_qtr,
                   count(*)                                AS dangers_cited,
                   count(*) FILTER (WHERE serious_danger)  AS serious_dangers
            FROM violations GROUP BY 1, 2, 3
        ),
        insp AS (
            SELECT mine_id, cal_yr, cal_qtr,
                   count(*)                                   AS inspections,
                   count(*) FILTER (WHERE regular_inspection) AS regular_inspections,
                   sum(on_site_hours)                         AS inspector_hours
            FROM inspections GROUP BY 1, 2, 3
        )
        SELECT h.*,
               coalesce(m.mine_type, 'Unknown')   AS mine_type,
               coalesce(i.injuries, 0)            AS injuries,
               coalesce(i.lost_time_injuries, 0)  AS lost_time_injuries,
               coalesce(i.minor_injuries, 0)      AS minor_injuries,
               coalesce(i.serious_injuries, 0)    AS serious_injuries,
               coalesce(d.dangers_cited, 0)       AS dangers_cited,
               coalesce(d.serious_dangers, 0)     AS serious_dangers,
               coalesce(n.inspections, 0)         AS inspections,
               coalesce(n.regular_inspections, 0) AS regular_inspections,
               coalesce(n.inspector_hours, 0)     AS inspector_hours
        FROM mine_hours h
        LEFT JOIN mines m   USING (mine_id)
        LEFT JOIN inj i     USING (mine_id, cal_yr, cal_qtr)
        LEFT JOIN dangers d USING (mine_id, cal_yr, cal_qtr)
        LEFT JOIN insp n    USING (mine_id, cal_yr, cal_qtr)
        ORDER BY mine_id, cal_yr, cal_qtr""")
    n = rows(con, "mine_quarter")
    log(con, "join hours, mine type, injuries, dangers and inspections by mine and quarter",
        "mine_quarter", n, n)
    check(con, "injuries at a mine and quarter with no hours on record", "accidents", """
        SELECT count(*) FROM accidents a
        WHERE NOT EXISTS (SELECT 1 FROM mine_hours h
                          WHERE h.mine_id = a.mine_id AND h.cal_yr = a.cal_yr
                            AND h.cal_qtr = a.cal_qtr)""",
          "These injuries cannot count towards a rate. If there are many, "
          "look at why before going further.")


def write_report(con) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    log_rows = con.execute("""
        SELECT stage, table_name, step, rows_in, rows_out, coalesce(note, '')
        FROM cleaning_log ORDER BY logged_at, rowid""").fetchall()
    lines = ["# Cleaning log", "",
             "Written by src/clean.py. Every rule, with rows before and after.", "",
             "| Stage | Table | Step | Rows in | Rows out | Note |",
             "|---|---|---|---:|---:|---|"]
    for stage, table, step, rows_in, rows_out, note in log_rows:
        out = "" if rows_out is None else f"{rows_out:,}"
        lines.append(f"| {stage} | {table} | {step} | {rows_in:,} | {out} | {note} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nLog saved to {REPORT.relative_to(ROOT)}")


def main() -> int:
    if not DB_PATH.exists():
        print("No database yet. Run: python src/load.py")
        return 1
    con = duckdb.connect(str(DB_PATH))
    needed = {"raw_accidents", "raw_violations", "raw_mine_hours", "raw_inspections", "raw_mines"}
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if needed - have:
        print("Missing tables:", ", ".join(sorted(needed - have)), "- run src/load.py first")
        return 1

    con.execute("DELETE FROM cleaning_log WHERE stage IN ('clean', 'check')")
    print("Cleaning hours")
    clean_hours(con)
    print("Cleaning accidents")
    clean_accidents(con)
    print("Cleaning violations")
    clean_violations(con)
    print("Cleaning inspections")
    clean_inspections(con)
    print("Cleaning mines")
    clean_mines(con)
    print("Building the analysis table")
    build_mine_quarter(con)
    write_report(con)

    summary = con.execute("""
        SELECT cal_yr, count(DISTINCT mine_id) AS mines,
               round(sum(hours_worked) / 1e6, 1) AS million_hours,
               sum(injuries) AS injuries
        FROM mine_quarter GROUP BY 1 ORDER BY 1""").fetchall()
    print("\nYear   Mines   Million hours   Injuries")
    for yr, mines, mh, inj in summary:
        print(f"{yr}  {mines:>6,}  {mh:>14,}  {inj:>9,}")
    con.close()
    print("\nNext: open a notebook and run sql/rates_by_year.sql")
    return 0


if __name__ == "__main__":
    sys.exit(main())
