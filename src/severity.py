"""Do fewer minor injuries mean fewer serious ones? Injury rates and trends by severity.

Run from the project folder, after clean.py:
    python src/severity.py

Three kinds of injury, each per million hours worked:
    minor      the worker came back for the next shift (degree codes 05, 06)
    lost time  the worker missed at least one full shift (01 to 04)
    serious    death or permanent disability (01, 02), a part of lost time

Four checks:
1. Industry rates by year.
2. The trend within each mine: a Poisson regression with a separate starting level
   for every mine, so mines opening and closing cannot create or hide a trend.
3. Whether the minor and lost time trends differ (one model for both).
4. Whether a mine's bad years for minor injuries are also bad years for lost time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import (AXIS, BLUE, INK, INK_2, ORANGE, connect, poisson_ci,
                    ratio_ci, save, save_results, style)

import matplotlib.pyplot as plt  # noqa: E402  (after common sets the backend)

TYPES = {
    "minor_injuries": "Minor",
    "lost_time_injuries": "Lost time",
    "serious_injuries": "Serious",
}
SUBTITLES = {
    "minor_injuries": "back for the next shift",
    "lost_time_injuries": "missed at least one shift",
    "serious_injuries": "death or permanent disability",
}


def mine_years(con) -> pd.DataFrame:
    return con.sql("""
        SELECT mine_id, cal_yr AS year, any_value(mine_type) AS mine_type,
               sum(hours_worked)               AS hours,
               sum(injuries)::BIGINT           AS injuries,
               sum(minor_injuries)::BIGINT     AS minor_injuries,
               sum(lost_time_injuries)::BIGINT AS lost_time_injuries,
               sum(serious_injuries)::BIGINT   AS serious_injuries
        FROM mine_quarter GROUP BY 1, 2
    """).df()


def industry_rates(my: pd.DataFrame) -> pd.DataFrame:
    yr = my.groupby("year")[["hours", *TYPES]].sum().reset_index()
    for col in TYPES:
        lo, hi = poisson_ci(yr[col])
        yr[f"{col}_rate"] = yr[col] / yr.hours * 1e6
        yr[f"{col}_lo"] = lo / yr.hours * 1e6
        yr[f"{col}_hi"] = hi / yr.hours * 1e6
    return yr


def poisson_fit(formula: str, d: pd.DataFrame, cluster: pd.Series):
    """Poisson regression with hours as the exposure and mine-clustered errors.
    Poisson with clustered errors stays valid when counts vary more than Poisson."""
    return smf.glm(formula, d, family=sm.families.Poisson(), offset=np.log(d.hours)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(cluster)[0]})


def pct(rr_lo_hi_p) -> dict:
    rr, lo, hi, p = rr_lo_hi_p
    return {"pct_per_year": 100 * (rr - 1), "lo": 100 * (lo - 1), "hi": 100 * (hi - 1), "p": p}


def trends(my: pd.DataFrame) -> dict:
    """Yearly % change in each rate: all mines pooled, and within each mine."""
    out = {}
    d0 = my.assign(year_c=my.year - 2020)
    for col in TYPES:
        pooled = poisson_fit(f"{col} ~ year_c", d0, d0.mine_id)
        # A mine with none of this injury type says nothing about its trend.
        d = d0[d0.groupby("mine_id")[col].transform("sum") > 0]
        within = poisson_fit(f"{col} ~ year_c + C(mine_id)", d, d.mine_id)
        out[col] = {
            "all_mines_pooled": pct(ratio_ci(pooled, "year_c")),
            "within_mine": pct(ratio_ci(within, "year_c")),
            "mines_in_within_model": int(d.mine_id.nunique()),
            "injuries": int(d[col].sum()),
        }
    return out


def trend_difference(my: pd.DataFrame, other: str) -> dict:
    """Does `other` fall at a different pace from minor injuries, within the same mines?"""
    long = my.melt(id_vars=["mine_id", "year", "hours"], value_vars=["minor_injuries", other],
                   var_name="kind", value_name="n")
    long["year_c"] = long.year - 2020
    long["is_minor"] = (long.kind == "minor_injuries").astype(int)
    long["grp"] = long.mine_id + "|" + long.kind
    long = long[long.groupby("grp").n.transform("sum") > 0]
    fit = poisson_fit("n ~ year_c + year_c:is_minor + C(grp)", long, long.mine_id)
    rr, lo, hi, p = ratio_ci(fit, "year_c:is_minor")
    return {"minor_minus_other_pct_points_per_year": 100 * np.log(rr),
            "lo": 100 * np.log(lo), "hi": 100 * np.log(hi), "p": p}


def co_movement(my: pd.DataFrame) -> dict:
    """In a year when a mine's minor rate is high for that mine, is its lost time rate high too?
    Small mines give noisy yearly rates, which hides a link, so bigger mines are checked too."""
    out = {}
    for min_hours in [100_000, 1_000_000]:  # about 50 and 500 full-time workers
        d0 = my[my.hours >= min_hours].copy()
        d0["log2_minor_rate"] = np.log2((d0.minor_injuries + 0.5) / d0.hours * 1e6)
        for col in ["lost_time_injuries", "serious_injuries"]:
            d = d0[d0.groupby("mine_id")[col].transform("sum") > 0]
            if d[col].sum() < 30:
                continue
            fit = poisson_fit(f"{col} ~ log2_minor_rate + C(year) + C(mine_id)", d, d.mine_id)
            rr, lo, hi, p = ratio_ci(fit, "log2_minor_rate")
            out[f"{col}_mine_years_over_{min_hours}_hours"] = {
                "pct_higher_when_minor_rate_doubles": 100 * (rr - 1),
                "lo": 100 * (lo - 1), "hi": 100 * (hi - 1), "p": p,
                "mine_years": len(d), "mines": int(d.mine_id.nunique())}
    return out


def long_run_mines(my: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Large mines (1 million hours or more in both 2015-17 and 2023-25): did the ones that
    cut minor injuries also cut lost time injuries?"""
    cols = ["hours", *TYPES]
    early = my[my.year.between(2015, 2017)].groupby("mine_id")[cols].sum().add_suffix("_early")
    late = my[my.year.between(2023, 2025)].groupby("mine_id")[cols].sum().add_suffix("_late")
    both = early.join(late, how="inner")
    both = both[(both.hours_early >= 1e6) & (both.hours_late >= 1e6)].copy()
    for kind in ["minor_injuries", "lost_time_injuries"]:
        # +0.5 keeps a mine with no injuries in one period on the chart
        both[f"{kind}_ratio"] = (((both[f"{kind}_late"] + 0.5) / both.hours_late)
                                 / ((both[f"{kind}_early"] + 0.5) / both.hours_early))
    minor_down = both.minor_injuries_ratio < 1
    lost_down = both.lost_time_injuries_ratio < 1
    summary = {
        "mines": len(both),
        "minor_fell": int(minor_down.sum()),
        "minor_fell_and_lost_time_fell": int((minor_down & lost_down).sum()),
        "minor_fell_and_lost_time_rose": int((minor_down & ~lost_down).sum()),
        "minor_rose_and_lost_time_rose": int((~minor_down & ~lost_down).sum()),
        "minor_rose_and_lost_time_fell": int((~minor_down & lost_down).sum()),
        "rank_correlation": float(both.minor_injuries_ratio.corr(both.lost_time_injuries_ratio,
                                                                 method="spearman")),
    }
    return both.reset_index(), summary


def plot_rates(yr: pd.DataFrame, tr: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, col in zip(axes, TYPES):
        rate, lo, hi = yr[f"{col}_rate"], yr[f"{col}_lo"], yr[f"{col}_hi"]
        ax.fill_between(yr.year, lo, hi, color=BLUE, alpha=0.12, linewidth=0)
        ax.plot(yr.year, rate, color=BLUE, marker="o", ms=5)
        ax.set_ylim(0, max(hi) * 1.15)
        ax.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
        w = tr[col]["within_mine"]
        ax.set_title(f"{TYPES[col]}: {SUBTITLES[col]}", fontsize=10.5, pad=22)
        ax.text(0, 1.03, f"Within the same mines: {w['pct_per_year']:+.1f}% a year "
                         f"({w['lo']:+.1f} to {w['hi']:+.1f})",
                transform=ax.transAxes, fontsize=9, color=INK_2, va="bottom")
        for x, v in [(yr.year.iloc[0], rate.iloc[0]), (yr.year.iloc[-1], rate.iloc[-1])]:
            ax.annotate(f"{v:.2f}" if v < 1 else f"{v:.1f}", (x, v), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
    axes[0].set_ylabel("Injuries per million hours worked")
    fig.suptitle("Minor injuries fell. Lost time injuries did not. Serious injuries show no clear trend.",
                 x=0.01, ha="left", y=1.06)
    fig.text(0.01, 0.985, "US coal mines, mine employees, 2015 to 2025. Shaded band: 95% range "
                          "for the yearly rate. Each panel has its own scale.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout()
    save(fig, "rates_by_year")


def plot_trends(tr: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = [f"{TYPES[c]} ({SUBTITLES[c]})" for c in TYPES]
    ys = np.arange(len(TYPES))[::-1]
    for y, col in zip(ys, TYPES):
        for key, color, marker, off, name in [
            ("all_mines_pooled", ORANGE, "s", 0.14, "All mines pooled"),
            ("within_mine", BLUE, "o", -0.14, "Within the same mines"),
        ]:
            t = tr[col][key]
            ax.plot([t["lo"], t["hi"]], [y + off] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(t["pct_per_year"], y + off, marker=marker, color=color, ms=7, ls="none",
                    label=name if col == "minor_injuries" else None)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(ys, labels)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in the injury rate per year, % (with 95% range)")
    ax.set_title("Only minor injuries have a clear downward trend", loc="left")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, -0.42))
    fig.tight_layout()
    save(fig, "trend_within_mines")


def plot_long_run(both: pd.DataFrame, s: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.axhline(1, color=AXIS, lw=1), ax.axvline(1, color=AXIS, lw=1)
    ax.scatter(both.minor_injuries_ratio, both.lost_time_injuries_ratio, s=46, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xscale("log"), ax.set_yscale("log")
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8]
    labels = ["÷8", "÷4", "÷2", "same", "×2", "×4", "×8"]
    ax.set_xticks(ticks, labels), ax.set_yticks(ticks, labels)
    ax.minorticks_off()
    ax.set_xlim(0.09, 11), ax.set_ylim(0.09, 11)
    ax.grid(axis="both")
    ax.set_xlabel("Change in the minor injury rate, 2015-17 to 2023-25")
    ax.set_ylabel("Change in the lost time injury rate")
    corners = [
        (0.03, 0.04, "left", "bottom", f"Minor down, lost time down: {s['minor_fell_and_lost_time_fell']} mines"),
        (0.03, 0.96, "left", "top", f"Minor down, lost time up: {s['minor_fell_and_lost_time_rose']} mines"),
        (0.97, 0.96, "right", "top", f"Minor up, lost time up: {s['minor_rose_and_lost_time_rose']} mines"),
        (0.97, 0.04, "right", "bottom", f"Minor up, lost time down: {s['minor_rose_and_lost_time_fell']} mines"),
    ]
    for x, y, ha, va, text in corners:
        ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=9, color=INK_2)
    ax.set_title(f"Cutting minor injuries did not mean cutting lost time injuries\n"
                 f"(each dot is one of the {s['mines']} largest mines)", loc="left")
    fig.tight_layout()
    save(fig, "large_mines")


def main() -> int:
    style()
    con = connect()
    my = mine_years(con)
    con.close()

    yr = industry_rates(my)
    print(yr[["year", "hours", *[f"{c}_rate" for c in TYPES], *TYPES]].round(2).to_string(index=False))
    tr = trends(my)
    diff = {other: trend_difference(my, other) for other in ["lost_time_injuries", "serious_injuries"]}
    co = co_movement(my)
    large, large_summary = long_run_mines(my)
    print(large_summary)

    first, last = yr.iloc[:3], yr.iloc[-3:]
    share_lost = {f"{a}_{b}": float(d.lost_time_injuries.sum() / (d.lost_time_injuries.sum() + d.minor_injuries.sum()))
                  for (a, b), d in [((2015, 2017), first), ((2023, 2025), last)]}
    results = {
        "rates_by_year": yr.round(4).to_dict(orient="records"),
        "rate_2015_17_vs_2023_25": {
            col: {"early": float(first[col].sum() / first.hours.sum() * 1e6),
                  "late": float(last[col].sum() / last.hours.sum() * 1e6)} for col in TYPES},
        "share_of_injuries_that_are_lost_time": share_lost,
        "trends": tr, "trend_difference_vs_minor": diff, "co_movement": co,
        "large_mines_long_run": large_summary,
    }
    for k, v in tr.items():
        print(k, {kk: (round(vv["pct_per_year"], 2), round(vv["lo"], 2), round(vv["hi"], 2)) for kk, vv in v.items() if isinstance(vv, dict)})
    print("difference vs minor:", {k: round(v["minor_minus_other_pct_points_per_year"], 2) for k, v in diff.items()}, diff)
    print("co-movement:", co)
    save_results("severity", results)

    plot_rates(yr, tr)
    plot_trends(tr)
    plot_long_run(large, large_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
