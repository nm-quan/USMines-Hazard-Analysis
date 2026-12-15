"""Which safety checks work? What visits find, and how injuries move around them.

Run from the project folder, after clean.py:
    python src/visits.py

1. Matching hazards. Does a kind of danger found this quarter come before the
   matching kind of injury next quarter, at the same mine? Roof control citations
   before roof falls, haulage before haulage, machinery before machinery, and
   coal dust, fire and ventilation citations before fires, ignitions and floods.
   One negative binomial regression per kind of injury, with every kind of danger
   in it, a level per mine and per quarter, inspector hours allowed for, and
   errors clustered by mine. Slips and handling injuries are the comparison: no
   kind of danger should be specific to them.
2. Miners' complaints. What do inspectors find on a visit after a complaint,
   against other visits? And how do injuries move in the 12 weeks before and
   after one?
3. Full inspections. At surface mines and plants a full inspection takes about a
   month and happens twice a year. How do injuries move before, during and after
   one? (Underground mines are inspected almost all the time, so they have no
   clear before and after.)
Parts 2 and 3 use exact dates and compare each mine with itself within about six
months around each visit: a Poisson model with a level per visit, errors
clustered by mine.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from common import (AXIS, BLUE, INK, INK_2, conditional_poisson, connect, ratio_ci, save,
                    save_results, style)
from warning_signs import build

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
FIRST_DAY, END_DAY = pd.Timestamp("2015-01-01"), pd.Timestamp("2026-01-01")

INJURY_GROUPS = {
    "Roof and rib falls": ["FALL OF ROOF OR BACK", "FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL"],
    "Powered haulage": ["POWERED HAULAGE"],
    "Machinery": ["MACHINERY"],
    "Fires, ignitions\nand floods": None,   # any accident, injury or not
    "Slips and falls\n(comparison)": ["SLIP OR FALL OF PERSON"],
    "Handling materials\n(comparison)": ["HANDLING OF MATERIALS"],
}
HAZARDS = {
    "v_roof": "Roof and ground control", "v_haul": "Haulage", "v_mach": "Machinery and guarding",
    "v_fire": "Coal dust and fire", "v_vent": "Ventilation", "v_elec": "Electrical", "v_other": "Other rules",
}
MATCHES = {("v_roof", "Roof and rib falls"), ("v_haul", "Powered haulage"), ("v_mach", "Machinery"),
           ("v_fire", "Fires, ignitions\nand floods"), ("v_vent", "Fires, ignitions\nand floods")}


# ---------------------------------------------------------------- 1. matching hazards

def outcome_counts(con) -> pd.DataFrame:
    """Injuries by cause, and fires, ignitions and floods of any kind, per mine and quarter."""
    parts = []
    for name, causes in INJURY_GROUPS.items():
        if causes is None:
            sql = """SELECT MINE_ID AS mine_id, TRY_CAST(CAL_YR AS INT) AS cal_yr, TRY_CAST(CAL_QTR AS INT) AS cal_qtr,
                            count(*) AS n
                     FROM raw_accidents
                     WHERE trim(CLASSIFICATION) IN ('FIRE', 'IGNITION OR EXPLOSION OF GAS OR DUST', 'INUNDATION')
                       AND MINE_ID IN (SELECT mine_id FROM mines)
                     GROUP BY 1, 2, 3"""
        else:
            causes_sql = ", ".join(f"'{c}'" for c in causes)
            sql = f"""SELECT mine_id, cal_yr, cal_qtr, count(*) AS n FROM accidents
                      WHERE classification IN ({causes_sql}) GROUP BY 1, 2, 3"""
        parts.append(con.sql(sql).df().assign(outcome=name))
    out = pd.concat(parts).pivot_table(index=["mine_id", "cal_yr", "cal_qtr"], columns="outcome",
                                       values="n", fill_value=0).reset_index()
    out["qi"] = out.cal_yr * 4 + out.cal_qtr - 1
    return out


def matching(rows: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    d = rows.copy()
    d["v_other"] = (d.dangers_cited - d[["v_roof", "v_vent", "v_fire", "v_elec", "v_haul", "v_mach"]].sum(axis=1)
                    ).clip(lower=0)
    nxt = counts.drop(columns=["cal_yr", "cal_qtr"]).rename(columns={"qi": "qi_next"})
    d["qi_next"] = d.qi + 1
    d = d.merge(nxt, how="left", on=["mine_id", "qi_next"])
    outcomes = list(INJURY_GROUPS)
    d[outcomes] = d[outcomes].fillna(0)
    for h in HAZARDS:
        d[f"x_{h}"] = np.log2(1 + d[h])
    d["x_insp"] = np.log2(1 + d.inspector_hours)
    d = d.rename(columns={o: f"y{i}" for i, o in enumerate(outcomes)})

    results = []
    rhs = " + ".join(f"x_{h}" for h in HAZARDS) + " + x_insp + C(qi) + C(mine_id)"
    for i, name in enumerate(outcomes):
        y = f"y{i}"
        s = d[d.groupby("mine_id")[y].transform("sum") > 0]
        off = np.log(s.hours_next)
        pois = smf.glm(f"{y} ~ {rhs}", s, family=sm.families.Poisson(), offset=off).fit()
        alpha = max(float(((s[y] - pois.mu) ** 2 - s[y]).sum() / (pois.mu ** 2).sum()), 1e-4)
        nb = smf.glm(f"{y} ~ {rhs}", s, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(s.mine_id)[0]})
        for h in HAZARDS:
            rr, lo, hi, p = ratio_ci(nb, f"x_{h}")
            results.append({"injury": name, "hazard": h, "ratio": rr, "lo": lo, "hi": hi, "p": p,
                            "events": int(s[y].sum()), "mines": int(s.mine_id.nunique()),
                            "matched": (h, name) in MATCHES})
        print(f"  {name.replace(chr(10), ' '):<34} {int(s[y].sum()):>6,} events at {s.mine_id.nunique():,} mines")
    return pd.DataFrame(results)


# ---------------------------------------------------------------- 2 and 3. before and after a visit

def window_counts(con, events: pd.DataFrame) -> pd.DataFrame:
    """Hours and injuries in each window. `events` has event_id, mine_id, bin, a, b (b exclusive).
    A window's hours are the mine's quarterly hours spread evenly over the days of the quarter."""
    con.register("ev", events)
    hours = con.sql("""
        WITH q AS (
            SELECT mine_id, hours_worked,
                   make_date(cal_yr, 3 * cal_qtr - 2, 1) AS qs,
                   (make_date(cal_yr, 3 * cal_qtr - 2, 1) + INTERVAL 3 MONTH)::DATE AS qe
            FROM mine_quarter)
        SELECT e.event_id, e.bin,
               sum(q.hours_worked * date_diff('day', greatest(e.a::DATE, q.qs), least(e.b::DATE, q.qe))
                   / date_diff('day', q.qs, q.qe)) AS hours
        FROM ev e JOIN q ON q.mine_id = e.mine_id AND q.qs < e.b::DATE AND q.qe > e.a::DATE
        GROUP BY ALL""").df()
    injuries = con.sql("""
        SELECT e.event_id, e.bin, count(a.document_no) AS injuries
        FROM ev e LEFT JOIN accidents a
          ON a.mine_id = e.mine_id AND a.accident_date >= e.a::DATE AND a.accident_date < e.b::DATE
        GROUP BY ALL""").df()
    con.unregister("ev")
    out = events.merge(hours, how="left", on=["event_id", "bin"]).merge(injuries, how="left", on=["event_id", "bin"])
    out[["hours", "injuries"]] = out[["hours", "injuries"]].fillna(0)
    return out


def windows(ev: pd.DataFrame, spec: list[tuple[str, str, int, str, int]]) -> pd.DataFrame:
    """One row per event and window. spec: (bin, start anchor, start offset, end anchor, end offset),
    anchors 'B' (visit start) or 'E' (visit end), offsets in days."""
    parts = []
    for name, a_anchor, a_off, b_anchor, b_off in spec:
        parts.append(pd.DataFrame({
            "event_id": ev.event_id, "mine_id": ev.mine_id, "bin": name,
            "a": ev[a_anchor] + pd.to_timedelta(a_off, unit="D"),
            "b": ev[b_anchor] + pd.to_timedelta(b_off, unit="D")}))
    return pd.concat(parts, ignore_index=True)


COMPLAINT_BINS = [("9-12 weeks before", "B", -84, "B", -56), ("5-8 weeks before", "B", -56, "B", -28),
                  ("1-4 weeks before", "B", -28, "B", 0), ("1-4 weeks after", "B", 0, "B", 28),
                  ("5-8 weeks after", "B", 28, "B", 56), ("9-12 weeks after", "B", 56, "B", 84)]
INSPECTION_BINS = [("9-12 weeks before", "B", -84, "B", -56), ("5-8 weeks before", "B", -56, "B", -28),
                   ("1-4 weeks before", "B", -28, "B", 0), ("During the inspection", "B", 0, "E", 1),
                   ("1-4 weeks after", "E", 1, "E", 29), ("5-8 weeks after", "E", 29, "E", 57),
                   ("9-12 weeks after", "E", 57, "E", 85)]


def visit_yield(con) -> pd.DataFrame:
    return con.sql("""
        WITH vis AS (
            SELECT event_no, on_site_hours,
                   CASE WHEN activity = 'Regular Safety and Health Inspection' THEN 'Full inspection'
                        WHEN activity = '103(i) Spot Inspections' THEN 'Methane spot check'
                        WHEN activity = 'Spot Inspection' THEN 'Other spot check'
                        WHEN activity = 'Verbal Hazard Complaint Inspections' THEN 'After a spoken complaint'
                        WHEN activity ILIKE '103 (g)%' THEN 'After a written complaint'
                   END AS kind
            FROM inspections),
        found AS (SELECT event_no, count(*) AS n, count(*) FILTER (WHERE serious_danger) AS ss
                  FROM violations GROUP BY 1)
        SELECT kind, count(*) AS visits, sum(on_site_hours) AS on_site,
               sum(coalesce(n, 0)) AS dangers, sum(coalesce(ss, 0)) AS serious,
               avg((coalesce(n, 0) > 0)::INT) AS share_any_danger,
               avg((coalesce(ss, 0) > 0)::INT) AS share_any_serious
        FROM vis LEFT JOIN found USING (event_no)
        WHERE kind IS NOT NULL GROUP BY 1""").df().assign(
        serious_per_10_hours=lambda d: d.serious / d.on_site * 10,
        dangers_per_10_hours=lambda d: d.dangers / d.on_site * 10,
        serious_share_of_dangers=lambda d: d.serious / d.dangers)


def complaint_study(con) -> tuple[pd.DataFrame, dict]:
    ev = con.sql("""SELECT event_no AS event_id, mine_id, begin_date AS B, end_date AS E
                    FROM inspections WHERE activity ILIKE '%complaint%'""").df()
    ev["B"], ev["E"] = pd.to_datetime(ev.B), pd.to_datetime(ev.E)
    ev = ev[(ev.B - pd.Timedelta(days=84) >= FIRST_DAY) & (ev.B + pd.Timedelta(days=84) <= END_DAY)]
    counts = window_counts(con, windows(ev, COMPLAINT_BINS))
    res = conditional_poisson(counts, "injuries", "hours", "event_id", "mine_id", "bin", "9-12 weeks before")
    info = {"visits": len(ev), "visits_with_an_injury_in_window": res.attrs["strata"],
            "mines": res.attrs["clusters"], "injuries": res.attrs["events"]}
    return res, info


def inspection_study(con) -> tuple[pd.DataFrame, dict]:
    ev = con.sql("""SELECT i.event_no AS event_id, i.mine_id, i.begin_date AS B, i.end_date AS E, m.mine_type
                    FROM inspections i JOIN mines m USING (mine_id)
                    WHERE i.regular_inspection AND m.mine_type IN ('Surface', 'Facility')""").df()
    ev["B"], ev["E"] = pd.to_datetime(ev.B), pd.to_datetime(ev.E)
    ev = ev[((ev.E - ev.B).dt.days.between(0, 60))
            & (ev.B - pd.Timedelta(days=84) >= FIRST_DAY) & (ev.E + pd.Timedelta(days=85) <= END_DAY)]
    counts = window_counts(con, windows(ev, INSPECTION_BINS))
    res = conditional_poisson(counts, "injuries", "hours", "event_id", "mine_id", "bin", "9-12 weeks before")
    info = {"inspections": len(ev), "median_days": float((ev.E - ev.B).dt.days.median()),
            "inspections_with_an_injury_in_window": res.attrs["strata"], "mines": res.attrs["clusters"],
            "injuries": res.attrs["events"]}
    by_type = {}
    for mtype, sub in ev.groupby("mine_type"):
        r = conditional_poisson(counts[counts.event_id.isin(sub.event_id)], "injuries", "hours", "event_id",
                                "mine_id", "bin", "9-12 weeks before")
        by_type[mtype] = r.round(4).to_dict(orient="records")
    return res, info, by_type


# ---------------------------------------------------------------- figures

def plot_matching(m: pd.DataFrame) -> None:
    hz, inj = list(HAZARDS), list(INJURY_GROUPS)
    grid = m.pivot(index="hazard", columns="injury", values="ratio").loc[hz, inj]
    clear = m.assign(clear=(m.lo > 1) | (m.hi < 1)).pivot(index="hazard", columns="injury",
                                                           values="clear").loc[hz, inj]
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.imshow(grid.values, cmap=cmap, norm=LogNorm(vmin=1 / 1.25, vmax=1.25), aspect="auto")
    for i, h in enumerate(hz):
        for j, o in enumerate(inj):
            v = grid.loc[h, o]
            ax.text(j, i, f"{v:.2f}" + ("*" if clear.loc[h, o] else ""), ha="center", va="center",
                    fontsize=10, color=INK, fontweight="bold" if clear.loc[h, o] else "normal")
            if (h, o) in MATCHES:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.8))
    ax.set_xticks(range(len(inj)), inj, fontsize=9)
    ax.set_yticks(range(len(hz)), [f"{HAZARDS[h]} dangers" for h in hz], fontsize=9.5)
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Did a kind of danger come before the matching kind of injury at the same mine?\n"
                 "Next quarter's events, × per doubling of that danger this quarter. Boxes: matching pairs. "
                 "* = clear link (95% range excludes 1). Red = more, blue = fewer.",
                 loc="left", fontsize=10.5, pad=48)
    fig.tight_layout()
    save(fig, "matching_hazards")


def plot_event(ax, res: pd.DataFrame, order: list[str], title: str, ref: str) -> None:
    res = res.set_index("level")
    xs = np.arange(len(order))
    vals, los, his = [], [], []
    for b in order:
        if b == ref:
            vals.append(1.0), los.append(1.0), his.append(1.0)
        else:
            vals.append(res.loc[b, "ratio"]), los.append(res.loc[b, "lo"]), his.append(res.loc[b, "hi"])
    ax.axhline(1, color=AXIS, lw=1)
    ax.fill_between(xs, los, his, color=BLUE, alpha=0.12, linewidth=0)
    ax.plot(xs, vals, color=BLUE, marker="o", ms=6, lw=2)
    for x, v, b in zip(xs, vals, order):
        ax.annotate("reference" if b == ref else f"{v:.2f}", (x, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK_2 if b == ref else INK)
    ax.set_xticks(xs, [o.replace(" ", "\n", 1) if len(o) > 12 else o for o in order], fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_ylim(min(los) * 0.92, max(his) * 1.08)


def plot_yield(y: pd.DataFrame) -> None:
    order = ["Full inspection", "Methane spot check", "Other spot check", "After a spoken complaint",
             "After a written complaint"]
    y = y.set_index("kind").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, col, label, fmt in [
        (axes[0], "share_any_serious", "Visits that found at least one serious danger", "{:.0%}"),
        (axes[1], "serious_per_10_hours", "Serious dangers found per 10 inspector hours", "{:.2f}"),
    ]:
        yy = np.arange(len(y))[::-1]
        ax.barh(yy, y[col], color=BLUE, height=0.6, edgecolor="white", linewidth=2)
        for yi, v in zip(yy, y[col]):
            ax.text(v + y[col].max() * 0.02, yi, fmt.format(v), va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, y[col].max() * 1.25)
        ax.grid(axis="x"), ax.grid(axis="y", visible=False)
        ax.set_title(label, loc="left", fontsize=10.5)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_yticks(np.arange(len(y))[::-1], [f"{k} ({n:,})" for k, n in zip(y.index, y.visits)])
    fig.suptitle("Visits after a miner's complaint find serious dangers more often than routine spot checks",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "visit_finds")


def main() -> int:
    style()
    con = connect()
    print("1. Matching hazards")
    rows = build(con)
    m = matching(rows, outcome_counts(con))
    for _, r in m[m.matched].iterrows():
        print(f"    {HAZARDS[r.hazard]:<26} -> {r.injury.replace(chr(10), ' '):<28} "
              f"{r.ratio:.2f} ({r.lo:.2f} to {r.hi:.2f}) p={r.p:.3f}")
    clear = m[(m.lo > 1) | (m.hi < 1)]
    print("  all clear links:")
    for _, r in clear.iterrows():
        print(f"    {HAZARDS[r.hazard]:<26} -> {r.injury.replace(chr(10), ' '):<28} {r.ratio:.2f} ({r.lo:.2f} to {r.hi:.2f})")

    print("2. Complaints")
    y = visit_yield(con)
    print(y.round(3).to_string(index=False))
    comp, comp_info = complaint_study(con)
    print(comp_info)
    print(comp.round(3).to_string(index=False))

    print("3. Full inspections at surface mines and plants")
    insp, insp_info, insp_by_type = inspection_study(con)
    print(insp_info)
    print(insp.round(3).to_string(index=False))
    for k, v in insp_by_type.items():
        print(" ", k, [(r["level"], round(r["ratio"], 2), round(r["lo"], 2), round(r["hi"], 2)) for r in v])
    con.close()

    plot_matching(m)
    plot_yield(y)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [6, 7]})
    plot_event(axes[0], comp, [b[0] for b in COMPLAINT_BINS],
               f"Around a visit after a miner's complaint ({comp_info['visits']:,} visits)", "9-12 weeks before")
    plot_event(axes[1], insp, [b[0] for b in INSPECTION_BINS],
               f"Around a full inspection, surface mines and plants ({insp_info['inspections']:,})",
               "9-12 weeks before")
    axes[0].set_ylabel("Injury rate compared with\n9-12 weeks before (same mine)")
    fig.suptitle("Injuries before and after a visit, compared with the same mine three months earlier",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "before_after")

    save_results("visits", {
        "matching_hazards": m.round(4).to_dict(orient="records"),
        "visit_yield": y.round(4).to_dict(orient="records"),
        "complaints": {"info": comp_info, "windows": comp.round(4).to_dict(orient="records")},
        "full_inspections": {"info": insp_info, "windows": insp.round(4).to_dict(orient="records"),
                             "by_mine_type": insp_by_type},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
