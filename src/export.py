"""Export everything the Power BI report needs, as one Excel workbook (one sheet per table)
and the same tables as CSV files.

Run from the project folder, after the analysis scripts:
    python src/export.py

Writes data/powerbi/mine_safety_powerbi.xlsx and data/powerbi/csv/*.csv.
The Power BI report (powerbi/) loads them; see the README for its data model.

Tables:
    dim_mine, dim_year          who and when, shared by every page
    mine_quarter                hours and counts per mine and quarter (injury rates)
    injuries                    one row per injury, with cause, severity, where, when, who
    inspections                 one row per inspector visit, with what it found
    violations                  one row per citation, with how fast it was fixed and whether it came back
    followups                   each roof fall, haulage or machinery injury, what inspectors did
                                in the 30 days after, and same-kind repeats in the 6 months after
    res_*                       results of the statistical models, ready to chart
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import follow_up
import limits
from common import RESULTS_DIR, ROOT, connect
from fixes import RULE_NAMES, family

OUT = ROOT / "data" / "powerbi"

CAUSE_NAMES = {
    "HANDLING OF MATERIALS": "Handling materials", "SLIP OR FALL OF PERSON": "Slips and falls",
    "MACHINERY": "Machinery", "HANDTOOLS (NONPOWERED)": "Hand tools", "POWERED HAULAGE": "Powered haulage",
    "FALL OF ROOF OR BACK": "Roof falls", "FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL": "Rib and face falls",
    "STEPPING OR KNEELING ON OBJECT": "Stepping on objects", "STRIKING OR BUMPING": "Striking or bumping",
    "EXPLODING VESSELS UNDER PRESSURE": "Pressure vessels", "ELECTRICAL": "Electrical",
    "FALLING/SLIDING/ROLLING MATERIALS": "Falling materials", "NONPOWERED HAULAGE": "Non-powered haulage",
}
HIGH_ENERGY = {"Machinery", "Powered haulage", "Roof falls", "Rib and face falls", "Electrical",
               "Falling materials", "Pressure vessels"}
LOW_ENERGY = {"Handling materials", "Slips and falls", "Hand tools", "Stepping on objects", "Striking or bumping"}


def visit_type(activity: pd.Series) -> pd.Series:
    a = activity.fillna("")
    return pd.Series(np.select(
        [a == "Regular Safety and Health Inspection", a == "103(i) Spot Inspections",
         a == "Spot Inspection", a == "Verbal Hazard Complaint Inspections", a.str.startswith("103 (g)"),
         a.str.contains("Accident", case=False), a.str.contains("Technical Investigation", case=False)],
        ["Full inspection", "Methane spot check", "Other spot check", "After a spoken complaint",
         "After a written complaint", "Accident investigation", "Technical investigation"],
        "Other visit"), index=activity.index)


def tables(con) -> dict[str, pd.DataFrame]:
    t = {}
    # Every mine any table mentions, else Power BI adds a (Blank) row to slicers for the unmatched ones
    t["dim_mine"] = con.sql("""
        SELECT mine_id, mine_name, mine_type, state, county, status, latitude, longitude, operator, controller
        FROM mines WHERE mine_id IN (SELECT mine_id FROM mine_quarter UNION SELECT mine_id FROM inspections
                                     UNION SELECT mine_id FROM violations UNION SELECT mine_id FROM accidents)""").df()
    t["dim_year"] = pd.DataFrame({"year": range(2015, 2026)})

    t["mine_quarter"] = con.sql("""
        SELECT mine_id, cal_yr AS year, cal_qtr AS quarter, make_date(cal_yr, 3 * cal_qtr - 2, 1) AS quarter_start,
               hours_worked AS hours, avg_employees AS employees, injuries, lost_time_injuries AS lost_time,
               minor_injuries AS minor, serious_injuries AS serious, dangers_cited AS dangers, serious_dangers,
               inspections, inspector_hours
        FROM mine_quarter""").df()

    inj = con.sql("""
        SELECT a.document_no, a.mine_id, a.accident_date AS date, a.cal_yr AS year, a.cal_qtr AS quarter,
               a.degree_cd, a.severity, a.serious, a.classification, a.nature_of_injury, a.body_part,
               a.occupation, a.activity, a.subunit AS part_of_mine, trim(r.UG_LOCATION) AS underground_location,
               trim(r.UG_MINING_METHOD) AS mining_method, a.mine_experience_yrs, a.job_experience_yrs,
               a.days_lost, a.accident_time, a.shift_begin_time, a.narrative,
               f.serious_potential, f.in_top_50
        FROM accidents a JOIN raw_accidents r ON r.DOCUMENT_NO = a.document_no
        LEFT JOIN flagged_reports f ON f.document_no = a.document_no""").df()
    inj["cause"] = inj.classification.map(CAUSE_NAMES).fillna("Other")
    inj["energy"] = np.where(inj.cause.isin(HIGH_ENERGY), "High energy (moving equipment, falling ground, electricity)",
                             np.where(inj.cause.isin(LOW_ENERGY), "Low energy (handling, slips, tools)", "Other"))
    inj["severity_tier"] = np.select([inj.degree_cd == "01", inj.degree_cd == "02", inj.severity == "lost time"],
                                     ["Death", "Permanent disability", "Lost time"], "Minor")
    inj["severity_group"] = np.where(inj.serious, "Death or permanent disability",
                                     np.where(inj.severity == "lost time", "Lost time", "Minor"))
    inj["month"] = pd.to_datetime(inj.date).dt.month
    inj["weekday"] = pd.to_datetime(inj.date).dt.day_name()
    ok = inj.accident_time.between(0, 2359) & inj.shift_begin_time.between(0, 2359)
    mins = lambda t: (t // 100) * 60 + t % 100  # noqa: E731
    inj["hours_into_shift"] = np.where(ok, ((mins(inj.accident_time) - mins(inj.shift_begin_time)) % 1440) / 60, np.nan)
    inj.loc[inj.hours_into_shift >= 16, "hours_into_shift"] = np.nan
    inj["hours_into_shift_band"] = pd.cut(inj.hours_into_shift, [-0.01, 2, 4, 6, 8, 10, 16],
                                          labels=["0-2", "2-4", "4-6", "6-8", "8-10", "10+"]).astype(object)
    inj["experience_at_mine"] = pd.cut(inj.mine_experience_yrs, [-0.01, 1, 5, 200],
                                       labels=["Under 1 year", "1-5 years", "Over 5 years"]).astype(object)
    act = inj.activity.fillna("")
    occ = inj.occupation.fillna("")
    falls = inj.cause.isin(["Roof falls", "Rib and face falls"])
    inj["fall_situation"] = np.where(falls, np.where(act.str.contains("bolt", case=False),
                                                     "During roof bolting", "Other work"), None)
    inj["machinery_situation"] = np.where(inj.cause == "Machinery", np.where(
        act.str.contains("maint|repair", case=False), "Maintenance or repair", "Other work"), None)
    inj["haulage_role"] = np.where(inj.cause == "Powered haulage", np.where(
        occ.str.contains("operator|driver|motorman", case=False), "Operating the vehicle", "On foot or nearby"), None)
    # Sort orders, so Power BI shows bands in order (Column tools > Sort by column)
    inj["hours_band_order"] = inj.hours_into_shift_band.map({"0-2": 1, "2-4": 2, "4-6": 3, "6-8": 4, "8-10": 5, "10+": 6})
    inj["weekday_order"] = pd.to_datetime(inj.date).dt.dayofweek + 1
    inj["experience_order"] = inj.experience_at_mine.map({"Under 1 year": 1, "1-5 years": 2, "Over 5 years": 3})
    hand = pd.read_csv(RESULTS_DIR / "hand_check.csv", dtype={"document_no": str})
    inj = inj.merge(hand[hand["sample"] == "model's top 50"][["document_no", "first_read", "why"]]
                    .rename(columns={"first_read": "hand_check", "why": "hand_check_reason"}),
                    how="left", on="document_no")
    t["injuries"] = inj.drop(columns=["degree_cd", "severity", "classification", "accident_time", "shift_begin_time"])

    ins = con.sql("""
        WITH found AS (SELECT event_no, count(*) AS violations, count(*) FILTER (WHERE serious_danger) AS serious_found
                       FROM violations GROUP BY 1),
             after AS (SELECT i.event_no, count(a.document_no) AS injuries_next_90_days,
                              count(a.document_no) FILTER (WHERE a.serious) AS serious_injuries_next_90_days
                       FROM inspections i JOIN accidents a ON a.mine_id = i.mine_id
                        AND a.accident_date > i.begin_date AND a.accident_date <= i.begin_date + 90
                       GROUP BY 1)
        SELECT i.event_no, i.mine_id, i.begin_date, i.end_date, i.cal_yr AS year, i.activity,
               date_diff('day', i.begin_date, i.end_date) + 1 AS days_open, i.inspectors, i.on_site_hours,
               coalesce(f.violations, 0) AS violations, coalesce(f.serious_found, 0) AS serious_found,
               coalesce(a.injuries_next_90_days, 0) AS injuries_next_90_days,
               coalesce(a.serious_injuries_next_90_days, 0) AS serious_injuries_next_90_days
        FROM inspections i LEFT JOIN found f USING (event_no) LEFT JOIN after a USING (event_no)""").df()
    ins["visit_type"] = visit_type(ins.activity)
    ins["complaint"] = ins.visit_type.str.startswith("After a").astype(int)
    ins["found_anything"] = (ins.violations > 0).astype(int)
    ins["found_serious"] = (ins.serious_found > 0).astype(int)
    ins["result"] = np.select([ins.found_serious == 1, ins.found_anything == 1],
                              ["Found a serious danger", "Found something, nothing serious"], "Wrote nothing")
    t["inspections"] = ins

    vio = con.sql(r"""
        WITH v AS (
            SELECT c.violation_no, c.event_no, c.mine_id, c.issue_date, c.cal_yr AS year, c.rule_broken AS rule,
                   c.serious_danger, c.likelihood, c.expected_injury, c.negligence, c.proposed_penalty,
                   trim(r.SECTION_OF_ACT_1) AS act,
                   try_strptime(trim(r.TERMINATION_DT), '%m/%d/%Y')::DATE AS fixed_date,
                   try_strptime(trim(r.ORIG_TERM_DUE_DT), '%m/%d/%Y')::DATE AS due_date
            FROM violations c JOIN raw_violations r ON trim(r.VIOLATION_NO) = c.violation_no),
        back AS (
            SELECT a.violation_no, count(b.violation_no) > 0 AS came_back
            FROM v a LEFT JOIN v b ON b.mine_id = a.mine_id AND b.rule = a.rule
                 AND b.issue_date > a.fixed_date AND b.issue_date <= a.fixed_date + 365
            WHERE a.fixed_date IS NOT NULL AND a.fixed_date <= DATE '2024-12-31' AND a.rule IS NOT NULL
            GROUP BY 1)
        SELECT v.*, date_diff('day', v.issue_date, v.fixed_date) AS days_to_fix,
               (v.fixed_date > v.due_date)::INT AS fixed_late, back.came_back::INT AS came_back,
               i.activity
        FROM v LEFT JOIN back USING (violation_no) LEFT JOIN inspections i USING (event_no)""").df()
    vio["rule_name"] = vio.rule.map(RULE_NAMES).fillna(vio.rule)
    vio["hazard"] = vio.rule.map(family)
    vio["serious"] = vio.serious_danger.astype(int)
    vio["action"] = np.select(
        [vio.act == "104(a)", vio.act == "104(b)", vio.act.isin(["104(d)(1)", "104(d)(2)"]), vio.act == "107(a)",
         vio.act == "103(k)"],
        ["Citation", "Order: not fixed in time", "Unwarrantable failure", "Imminent danger order",
         "Accident scene order"], "Other")
    vio["visit_type"] = visit_type(vio.activity)
    vio.loc[vio.days_to_fix < 0, "days_to_fix"] = np.nan
    vio["days_to_fix_band"] = pd.cut(vio.days_to_fix, [-1, 0, 7, 30, 100_000],
                                     labels=["Same day", "1-7 days", "8-30 days", "Over 30 days"]).astype(object)
    vio["fix_band_order"] = vio.days_to_fix_band.map({"Same day": 1, "1-7 days": 2, "8-30 days": 3, "Over 30 days": 4})
    t["violations"] = vio.drop(columns=["serious_danger", "act", "activity", "due_date"])

    con.execute(follow_up.SQL)
    fu = con.sql(follow_up.INDEX_SQL).df()
    fu = fu[fu.hours_after > 0]
    fu["kind"] = fu.kind.map({"roof": "Roof and rib falls", "haulage": "Powered haulage", "machinery": "Machinery"})
    fu = fu.rename(columns={"match_cite": "cited_matching_hazard", "match_serious": "cited_serious_matching",
                            "order": "stronger_order", "accident_visit": "accident_investigation",
                            "roof_tech": "roof_control_investigation", "repeat_same": "repeats_6_months",
                            "later_other": "other_injuries_6_months", "d": "date"})
    t["followups"] = fu.drop(columns=["year"])

    t["res_year_limits"] = con.sql("SELECT * FROM mine_year_limits").df()
    t["res_quarter_limits"] = con.sql("SELECT * FROM mine_limits").df()
    # Every mine's 2025 against the average for its type (the "compared with similar mines" view)
    peer = limits.funnel(limits.load(con), 2025)
    t["res_peer_2025"] = peer.drop(columns=["mine_name", "state", "mine_type"]).rename(
        columns={"ratio": "vs_similar_mines", "chance_high": "chance_by_luck"})
    # The watch list, with how each mine compares with similar mines and what it is cited for most
    watch = con.sql("SELECT * FROM watch_list").df().drop(columns=["mine_name", "state", "mine_type"])
    watch = watch.merge(t["res_peer_2025"][["mine_id", "vs_similar_mines", "above_limit"]], how="left", on="mine_id")
    cited = con.sql("""SELECT mine_id, rule_broken AS rule_cited_most_2025, count(*) AS times_cited_2025
                       FROM violations WHERE cal_yr = 2025 GROUP BY 1, 2
                       QUALIFY row_number() OVER (PARTITION BY mine_id ORDER BY count(*) DESC) = 1""").df()
    watch = watch.merge(cited, how="left", on="mine_id")
    watch["rule_cited_most_2025"] = watch.rule_cited_most_2025.map(RULE_NAMES).fillna(watch.rule_cited_most_2025)
    t["res_watch_list"] = watch.rename(columns={"rank_rule": "rank", "inj_4q": "injuries_last_12_months",
                                                "rate_4q": "injury_rate_last_12_months",
                                                "pred_rule": "expected_injuries_next_quarter"})
    return t


def results() -> dict[str, pd.DataFrame]:
    r = lambda name: json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    t = {}
    sev, lim, wl = r("severity"), r("limits"), r("watch_list")
    ws, ck, rp, fx = r("warning_signs"), r("visits"), r("follow_up"), r("fixes")

    yr = pd.DataFrame(sev["rates_by_year"])
    long = []
    for col, label in [("minor_injuries", "Minor"), ("lost_time_injuries", "Lost time"),
                       ("serious_injuries", "Death or permanent disability")]:
        long.append(pd.DataFrame({"year": yr.year, "kind": label, "rate": yr[f"{col}_rate"],
                                  "lower_95": yr[f"{col}_lo"], "upper_95": yr[f"{col}_hi"], "injuries": yr[col]}))
    t["res_rates_by_year"] = pd.concat(long)
    t["res_trend_per_year"] = pd.DataFrame([
        {"kind": k, "measure": m, "pct_per_year": v[m]["pct_per_year"], "lower_95": v[m]["lo"], "upper_95": v[m]["hi"]}
        for k, v in sev["trends"].items() for m in ["all_mines_pooled", "within_mine"]])

    nxt = []
    for name, label in [("quarters", "Judged on one quarter"), ("years", "Judged on 12 months")]:
        for row in lim[name]["what_happened_next"]:
            nxt.append({"judged_on": label, **row})
    t["res_what_happened_next"] = pd.DataFrame(nxt)

    t["res_watch_list_test"] = pd.DataFrame(wl["watch_list_scores"]).drop(columns="per_quarter")
    t["res_dangers_link"] = pd.DataFrame(wl["link_steps"])
    t["res_dangers_raw"] = pd.DataFrame(wl["raw_bands"])

    st = ws["forecast"]["explained_beyond_type_average"]
    t["res_forecast_stages"] = pd.DataFrame({"forecast": list(st), "explained": list(st.values())})
    t["res_warning_signs"] = pd.DataFrame(ws["same_mine"])

    t["res_visit_yield"] = pd.DataFrame(ck["visit_yield"])
    ev = []
    for study, label in [("complaints", "Visit after a complaint"), ("full_inspections", "Full inspection (surface)")]:
        ev.append({"visit": label, "order": 1, "level": "9-12 weeks before (reference)", "ratio": 1.0, "lo": 1.0,
                   "hi": 1.0, "p": None})
        for i, row in enumerate(ck[study]["windows"]):
            ev.append({"visit": label, "order": i + 2, **row})
    t["res_before_after"] = pd.DataFrame(ev).rename(columns={"level": "window", "lo": "lower_95", "hi": "upper_95"})
    # One order per window label, so Power BI can sort the label by it (Sort by column)
    window_order = {"9-12 weeks before (reference)": 1, "5-8 weeks before": 2, "1-4 weeks before": 3,
                    "During the inspection": 4, "1-4 weeks after": 5, "5-8 weeks after": 6, "9-12 weeks after": 7}
    t["res_before_after"]["order"] = t["res_before_after"].window.map(window_order)
    t["res_matching_hazards"] = pd.DataFrame(ck["matching_hazards"])

    rep = pd.DataFrame(rp["models"])
    rep = rep[rep.outcome == "repeat_same"].drop(columns="outcome")
    rep["injury"] = rep.kind.map({"roof": "Roof and rib falls", "haulage": "Powered haulage",
                                  "machinery": "Machinery", "all": "All three together"})
    rep["follow_up"] = rep.follow_up.map(follow_up.FOLLOW_UPS)
    rep["clear_result"] = (rep.lo > 1) | (rep.hi < 1)
    t["res_repeat_followup"] = rep.drop(columns="kind").rename(columns={"ratio": "repeat_ratio", "lo": "lower_95",
                                                                        "hi": "upper_95"})
    t["res_fixes_by_rule"] = pd.DataFrame(fx["by_rule"]).assign(rule_name=lambda d: d.rule.map(RULE_NAMES).fillna(d.rule))
    t["res_fixes_model"] = pd.DataFrame(fx["scores_first_time"])
    t["res_hand_check"] = pd.read_csv(RESULTS_DIR / "hand_check.csv", dtype={"document_no": str})
    return t


def key_numbers(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One headline number per line, for the report's cards and reports/results/key_numbers.csv."""
    r = lambda name: json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    inj, ins, vio, mq = t["injuries"], t["inspections"], t["violations"], t["mine_quarter"]
    y25 = mq[mq.year == 2025]
    by_mine = mq.groupby("mine_id").injuries.sum().sort_values(ascending=False)
    high = inj.energy.str.startswith("High")
    low = inj.energy.str.startswith("Low")
    deaths = inj.severity_tier == "Death"
    harm = inj.severity_group == "Death or permanent disability"
    good = ins.found_serious == 1
    comp = ins[ins.complaint == 1]
    vfix = vio[vio.came_back.notna()]
    swings = r("limits")["quarters"]["swings_2017_2025"]
    roof = next(m for m in r("follow_up")["models"]
                if (m["kind"], m["follow_up"], m["outcome"]) == ("roof", "match_cite", "repeat_same"))
    falls = inj[inj.cause.isin(["Roof falls", "Rib and face falls"])].groupby("cause")
    death_rate = falls.severity_tier.apply(lambda s: (s == "Death").mean())
    serious_rate = lambda col, a, b: harm[inj[col] == a].mean() / harm[inj[col] == b].mean()  # noqa: E731
    # How much recording practice differs: share of injuries recorded as minor, at underground
    # mines with at least 50 injuries over the whole period
    per = mq.groupby("mine_id")[["injuries", "minor"]].sum().join(t["dim_mine"].set_index("mine_id").mine_type)
    per = per[(per.mine_type == "Underground") & (per.injuries >= 50)]
    minor_share = per.minor / per.injuries
    rows = [
        ("Overview", "Injuries in 2025", y25.injuries.sum(), "{:,.0f}"),
        ("Overview", "Total injury rate 2025 (per million hours)", y25.injuries.sum() / y25.hours.sum() * 1e6, "{:.1f}"),
        ("Overview", "Lost time injury rate 2025 (per million hours)", y25.lost_time.sum() / y25.hours.sum() * 1e6, "{:.1f}"),
        ("Overview", "Mines working in 2025", y25.mine_id.nunique(), "{:,.0f}"),
        ("Overview", "Deaths 2015-2025", deaths.sum(), "{:,.0f}"),
        ("Overview", "Share of injuries at the 30 mines with most injuries", by_mine.head(30).sum() / by_mine.sum(), "{:.0%}"),
        ("Overview", "Share of quarters that looked worse but were luck",
         swings["looked_worse_within_limit"] / swings["looked_worse"], "{:.0%}"),
        ("Injuries", "Share of injuries from low-energy causes", low.mean(), "{:.0%}"),
        ("Injuries", "Deaths from low-energy causes", (low & deaths).sum(), "{:,.0f}"),
        ("Injuries", "Share of deaths from high-energy causes", (high & deaths).sum() / deaths.sum(), "{:.0%}"),
        ("Injuries", "Serious harm, machinery maintenance against other machinery work",
         serious_rate("machinery_situation", "Maintenance or repair", "Other work"), "{:.1f}x"),
        ("Injuries", "Serious harm, on foot near vehicles against operating them",
         serious_rate("haulage_role", "On foot or nearby", "Operating the vehicle"), "{:.1f}x"),
        ("Injuries", "Deaths per injury, rib falls against roof falls",
         death_rate["Rib and face falls"] / death_rate["Roof falls"], "{:.1f}x"),
        ("Injuries", "Share recorded as minor, lowest of the big underground mines", minor_share.min(), "{:.0%}"),
        ("Injuries", "Share recorded as minor, highest of the big underground mines", minor_share.max(), "{:.0%}"),
        ("Inspections", "Visits that wrote nothing", 1 - ins.found_anything.mean(), "{:.0%}"),
        ("Inspections", "Share of inspector hours on full inspections",
         ins[ins.visit_type == "Full inspection"].on_site_hours.sum() / ins.on_site_hours.sum(), "{:.0%}"),
        ("Inspections", "Average inspector hours, visits that found a serious danger", ins[good].on_site_hours.mean(), "{:.0f}"),
        ("Inspections", "Average inspector hours, visits that did not", ins[~good].on_site_hours.mean(), "{:.0f}"),
        ("Inspections", "Complaint visits that wrote nothing", 1 - comp.found_anything.mean(), "{:.0%}"),
        ("Inspections", "Citations fixed the same day", (vio.days_to_fix == 0).mean(), "{:.0%}"),
        ("Inspections", "Fixes where the same rule was broken again within a year", vfix.came_back.mean(), "{:.0%}"),
        ("Inspections", "Fewer repeat roof falls after a roof-control citation", 1 - roof["ratio"], "{:.0%}"),
    ]
    return pd.DataFrame([{"page": p, "label": lbl, "value": float(v), "display": f.format(v)} for p, lbl, v, f in rows])


def main() -> int:
    con = connect()
    t = tables(con)
    con.close()
    t.update(results())
    t["res_key_numbers"] = key_numbers(t)
    t["res_key_numbers"].to_csv(RESULTS_DIR / "key_numbers.csv", index=False)
    print(t["res_key_numbers"][["label", "display"]].to_string(index=False))

    (OUT / "csv").mkdir(parents=True, exist_ok=True)
    for name, df in t.items():
        df.to_csv(OUT / "csv" / f"{name}.csv", index=False)
    path = OUT / "mine_safety_powerbi.xlsx"
    # Write to a temporary file and swap it in at the end, so an interrupted run never
    # leaves Power BI an empty or half-written workbook.
    tmp = OUT / "mine_safety_powerbi.writing.xlsx"
    with pd.ExcelWriter(tmp, engine="xlsxwriter", datetime_format="yyyy-mm-dd", date_format="yyyy-mm-dd") as xl:
        for name, df in t.items():
            df = df.copy()
            for c in df.columns:
                # Write every date column as real Excel dates. Text dates (for example from a
                # CSV, in mixed formats) show as errors in Power BI.
                if df[c].dtype == object and ("date" in c or df[c].map(type).eq(pd.Timestamp).any()):
                    df[c] = pd.to_datetime(df[c], format="mixed", errors="coerce").dt.normalize()
            df.to_excel(xl, sheet_name=name[:31], index=False)
            print(f"  {name:<24} {len(df):>9,} rows")
    try:
        tmp.replace(path)
    except PermissionError:
        print(f"Could not replace {path.name}: it is open in another program (Excel?). "
              f"Close it and run this again. The new workbook is in {tmp.name}.")
        return 1
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.0f} MB) and {len(t)} CSV files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
