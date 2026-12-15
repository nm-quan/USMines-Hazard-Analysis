"""Is a mine really getting worse, or was it just a bad quarter? Limits for each mine.

Run from the project folder, after clean.py:
    python src/limits.py

Every mine gets a limit: the most injuries we would expect from luck alone, given
the hours worked and the mine's own record. It is checked two ways: each quarter,
and each 12 months.

How the limit is set (a Gamma-Poisson, or "empirical Bayes", model):
- A mine's normal rate is its injury rate over the previous two years, pulled
  towards the average for its mine type (underground, surface or facility). A
  mine with few hours on record is pulled a lot, a big mine hardly at all. How
  strongly is estimated from how much mines of the same type really differ.
- Injuries in a period then follow a negative binomial distribution. It allows
  for chance, and for not knowing a small mine's true rate exactly.
- A period is above the limit when that many injuries would happen by luck less
  than 1 time in 1,000.

Checks that the limits work:
- About as many periods cross the line as chance predicts.
- What happened over the next 12 months: did the mine go back to normal?

Writes the tables mine_limits (quarters) and mine_year_limits (years) to the
database for the dashboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import optimize, stats

from common import (AXIS, BLUE, BLUE_LIGHT, CRITICAL, INK, INK_2, connect, poisson_ci, save,
                    save_results, style)

import matplotlib.pyplot as plt  # noqa: E402

HISTORY = 8                # quarters of history behind each mine's normal rate
ALARM = 0.001              # above the limit: less than 1 in 1,000 by luck
FIRST_CHECKED = 2017       # first year with two full years of history behind it
MIN_QUARTER_HOURS = 2_000  # about one full-time worker; below this a rate means nothing
MIN_YEAR_HOURS = 10_000    # about five full-time workers for a year


def load(con) -> pd.DataFrame:
    mq = con.sql("""
        SELECT mine_id, mine_name, state, mine_type, cal_yr, cal_qtr,
               hours_worked AS hours, injuries::BIGINT AS injuries
        FROM mine_quarter
    """).df()
    mq["qi"] = mq.cal_yr * 4 + mq.cal_qtr - 1
    return mq


def prior_strength(mq: pd.DataFrame) -> float:
    """How much mines of the same type really differ, from two-year totals.
    Fits the negative binomial spread (alpha) by maximum likelihood and returns the
    Gamma shape a = 1 / alpha: the type average counts as a injuries' worth of evidence."""
    win = mq[mq.cal_yr <= 2024].assign(window=lambda d: (d.cal_yr - 2015) // 2)
    win = win.groupby(["mine_id", "mine_type", "window"])[["hours", "injuries"]].sum().reset_index()

    def neg_loglik(log_alpha: float) -> float:
        fit = smf.glm("injuries ~ C(mine_type):C(window)", win, offset=np.log(win.hours),
                      family=sm.families.NegativeBinomial(alpha=np.exp(log_alpha))).fit()
        return -fit.llf

    best = optimize.minimize_scalar(neg_loglik, bounds=(np.log(0.01), np.log(10)), method="bounded")
    return float(1 / np.exp(best.x))


def rolling_past(s: pd.Series, n: int) -> pd.Series:
    """Sum of the previous n values, not counting this one."""
    return s.rolling(n, min_periods=1).sum().shift(1).fillna(0)


def rolling_next(s: pd.Series, n: int) -> pd.Series:
    """Sum of the next n values, not counting this one."""
    return s.iloc[::-1].rolling(n, min_periods=1).sum().iloc[::-1].shift(-1).fillna(0)


def judge(d: pd.DataFrame, a: float, hours: str, injuries: str) -> pd.DataFrame:
    """Add the expected count, the limit and the chance of this many injuries by luck.
    Needs hist_hours, hist_injuries and type_rate (injuries per hour) on each row."""
    r = a + d.hist_injuries
    b = a / d.type_rate + d.hist_hours        # Gamma(shape r, rate b) for the true rate per hour
    p = b / (b + d[hours])
    d["normal_rate"] = r / b * 1e6            # per million hours
    d["expected"] = r / b * d[hours]
    d["upper_limit"] = stats.nbinom.ppf(1 - ALARM, r, p)
    d["chance"] = stats.nbinom.sf(d[injuries] - 1, r, p)
    d["above_limit"] = d.chance < ALARM
    own_rate = d.hist_injuries / d.hist_hours.where(d.hist_hours > 0)
    # What a manager comparing with the last two years would call a bad period.
    d["looked_worse"] = ((d[injuries] >= 2) & (d.hist_hours > 0)
                         & (d[injuries] / d[hours] >= 1.5 * own_rate))
    d["next_expected"] = r / b * d.next_hours
    return d


def quarter_limits(mq: pd.DataFrame, a: float) -> pd.DataFrame:
    # A full grid of quarters per mine, so "previous two years" means calendar quarters.
    mines = mq[["mine_id", "mine_type"]].drop_duplicates("mine_id")
    grid = mines.merge(pd.DataFrame({"qi": np.arange(mq.qi.min(), mq.qi.max() + 1)}), how="cross")
    grid = grid.merge(mq[["mine_id", "qi", "hours", "injuries"]], on=["mine_id", "qi"], how="left")
    grid[["hours", "injuries"]] = grid[["hours", "injuries"]].fillna(0)
    grid = grid.sort_values(["mine_id", "qi"])
    g = grid.groupby("mine_id")
    grid["hist_hours"] = g.hours.transform(rolling_past, HISTORY)
    grid["hist_injuries"] = g.injuries.transform(rolling_past, HISTORY)
    grid["next_hours"] = g.hours.transform(rolling_next, 4)
    grid["next_injuries"] = g.injuries.transform(rolling_next, 4)

    typ = grid.groupby(["mine_type", "qi"])[["hours", "injuries"]].sum().reset_index()
    tg = typ.groupby("mine_type")
    typ["type_rate"] = (tg.injuries.transform(rolling_past, HISTORY)
                        / tg.hours.transform(rolling_past, HISTORY))
    grid = grid.merge(typ[["mine_type", "qi", "type_rate"]], on=["mine_type", "qi"])

    d = mq.merge(grid.drop(columns=["mine_type", "hours", "injuries"]), on=["mine_id", "qi"])
    d = d[(d.cal_yr >= FIRST_CHECKED) & (d.hours >= MIN_QUARTER_HOURS)].copy()
    d["rate"] = d.injuries / d.hours * 1e6
    return judge(d, a, "hours", "injuries")


def year_limits(mq: pd.DataFrame, a: float) -> pd.DataFrame:
    """Each calendar year against the two years before it."""
    yr = mq.groupby(["mine_id", "mine_name", "state", "mine_type", "cal_yr"])[["hours", "injuries"]]
    yr = yr.sum().reset_index()
    years = range(yr.cal_yr.min(), yr.cal_yr.max() + 1)
    grid = yr[["mine_id", "mine_name", "state", "mine_type"]].drop_duplicates("mine_id").merge(
        pd.DataFrame({"cal_yr": years}), how="cross")
    grid = grid.merge(yr[["mine_id", "cal_yr", "hours", "injuries"]], on=["mine_id", "cal_yr"], how="left")
    grid[["hours", "injuries"]] = grid[["hours", "injuries"]].fillna(0)
    grid = grid.sort_values(["mine_id", "cal_yr"])
    g = grid.groupby("mine_id")
    grid["hist_hours"] = g.hours.transform(rolling_past, 2)
    grid["hist_injuries"] = g.injuries.transform(rolling_past, 2)
    grid["next_hours"] = g.hours.shift(-1).fillna(0)
    grid["next_injuries"] = g.injuries.shift(-1).fillna(0)
    typ = grid.groupby(["mine_type", "cal_yr"])[["hours", "injuries"]].sum().reset_index()
    tg = typ.groupby("mine_type")
    typ["type_rate"] = tg.injuries.transform(rolling_past, 2) / tg.hours.transform(rolling_past, 2)
    grid = grid.merge(typ[["mine_type", "cal_yr", "type_rate"]], on=["mine_type", "cal_yr"])
    d = grid[(grid.cal_yr >= FIRST_CHECKED) & (grid.hours >= MIN_YEAR_HOURS)].copy()
    d["rate"] = d.injuries / d.hours * 1e6
    return judge(d, a, "hours", "injuries")


def calibration(d: pd.DataFrame) -> dict:
    return {f"share_beyond_{lvl}": float((d.chance < lvl).mean()) for lvl in [0.05, 0.01, 0.001]}


def swings_vs_real(d: pd.DataFrame, years: tuple[int, int]) -> dict:
    w = d[d.cal_yr.between(*years)]
    bad = w[w.looked_worse]
    out = {"periods": len(w), "looked_worse": int(len(bad)),
           "looked_worse_within_limit": int((~bad.above_limit).sum()),
           "looked_worse_above_limit": int(bad.above_limit.sum()),
           "above_limit_total": int(w.above_limit.sum())}
    out["share_normal_swings"] = out["looked_worse_within_limit"] / max(out["looked_worse"], 1)
    return out


def what_happened_next(d: pd.DataFrame, last_full: pd.Series) -> pd.DataFrame:
    """Injuries over the next 12 months compared with the mine's normal rate,
    for periods that looked worse, split by the limit, and for all periods."""
    d = d[last_full & (d.next_hours > 0)]
    bad = d[d.looked_worse]
    rows = []
    for label, grp in [("All periods", d), ("Looked worse, inside the limit", bad[~bad.above_limit]),
                       ("Above the limit", bad[bad.above_limit])]:
        o_next, e_next = grp.next_injuries.sum(), grp.next_expected.sum()
        lo, hi = poisson_ci(o_next)
        rows.append({"group": label, "periods": len(grp),
                     "ratio_in_period": grp.injuries.sum() / grp.expected.sum(),
                     "ratio_next_year": o_next / e_next,
                     "ratio_next_year_lo": lo / e_next, "ratio_next_year_hi": hi / e_next})
    return pd.DataFrame(rows)


def funnel(mq: pd.DataFrame, year: int) -> pd.DataFrame:
    """Each mine's year against the average for its mine type that year."""
    y = mq[mq.cal_yr == year].groupby(["mine_id", "mine_name", "state", "mine_type"])[["hours", "injuries"]]
    y = y.sum().reset_index()
    type_rate = y.groupby("mine_type").injuries.transform("sum") / y.groupby("mine_type").hours.transform("sum")
    y["expected"] = type_rate * y.hours
    y["ratio"] = y.injuries / y.expected
    y["chance_high"] = stats.poisson.sf(y.injuries - 1, y.expected)
    y["above_limit"] = y.chance_high < ALARM
    return y[y.hours >= MIN_YEAR_HOURS]   # too few hours to judge a year below this


def poisson_limit(e: np.ndarray, prob: float) -> np.ndarray:
    """Smooth Poisson limit for a funnel plot (Spiegelhalter 2005)."""
    q = stats.poisson.ppf(prob, e)
    adj = (stats.poisson.cdf(q, e) - prob) / stats.poisson.pmf(q, e)
    return np.maximum(q - adj, 0) / e


def pick_example(d: pd.DataFrame) -> str:
    """A mid-sized mine with both kinds of bad quarter since 2021, to show the idea."""
    w = d[d.cal_yr >= 2021]
    s = w.groupby("mine_id").agg(quarters=("qi", "size"), hours=("hours", "mean"),
                                 above=("above_limit", "sum"))
    s["normal_swings"] = (w[w.looked_worse & ~w.above_limit].groupby("mine_id").size()
                          .reindex(s.index).fillna(0))
    s = s[(s.quarters >= 20) & s.hours.between(40_000, 250_000) & (s.above >= 1) & (s.normal_swings >= 2)]
    return s.sort_values(["normal_swings", "hours"], ascending=False).index[0]


def plot_example(d: pd.DataFrame, mine_id: str) -> None:
    m = d[(d.mine_id == mine_id) & (d.cal_yr >= 2021)].sort_values("qi")
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.fill_between(x, 0, m.upper_limit, step="mid", color=BLUE_LIGHT, alpha=0.8, linewidth=0)
    ax.bar(x, m.injuries, width=0.62, color=np.where(m.above_limit, CRITICAL, BLUE),
           edgecolor="white", linewidth=1, zorder=3)
    ax.plot(x, m.expected, color=INK_2, lw=1.5, zorder=4)
    swing = m.looked_worse & ~m.above_limit
    ax.plot(x[swing], m.injuries[swing] + 0.8, "v", color=INK_2, ms=7, zorder=5)
    for xi, (_, r) in zip(x, m.iterrows()):
        if r.above_limit:
            ax.annotate("Above limit", (xi, r.injuries), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=9, color=CRITICAL, fontweight="bold")
    ax.set_xticks(x[::4], [f"{y} Q{q}" for y, q in zip(m.cal_yr.iloc[::4], m.cal_qtr.iloc[::4])])
    ax.set_xlim(-0.7, len(m) - 0.3)
    ax.set_ylim(0, max(m.upper_limit.max(), m.injuries.max()) * 1.35)
    ax.set_ylabel("Injuries in the quarter")
    name, mtype, state = m.mine_name.iloc[0], m.mine_type.iloc[0], m.state.iloc[0]
    ax.set_title(f"One mine's quarters against its limit: {name} ({mtype.lower()}, {state})", loc="left")
    handles = [Patch(color=BLUE, label="Injuries in the quarter"),
               Patch(color=CRITICAL, label="Above the limit"),
               Line2D([], [], color=INK_2, lw=1.5, label="Expected from the mine's record"),
               Patch(color=BLUE_LIGHT, label="Normal range: swings luck alone can cause"),
               Line2D([], [], color=INK_2, marker="v", ls="none", ms=7,
                      label="Looked worse than the last two years, but inside the limit")]
    ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    save(fig, "limits_example")


def plot_next(quarters: pd.DataFrame, years: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    top = max(quarters.ratio_in_period.max(), years.ratio_in_period.max()) * 1.12
    for ax, nxt, title, period in [
        (axes[0], quarters, "Judged on one quarter", "The bad quarter"),
        (axes[1], years, "Judged on 12 months", "The bad year"),
    ]:
        for _, r in nxt[nxt.group != "All periods"].iterrows():
            color = CRITICAL if r.group == "Above the limit" else BLUE
            ax.annotate("", xy=(1, r.ratio_next_year), xytext=(0, r.ratio_in_period),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=14,
                                        shrinkA=4, shrinkB=4))
            ax.plot([0], [r.ratio_in_period], "o", color=color, ms=8)
            ax.plot([1, 1], [r.ratio_next_year_lo, r.ratio_next_year_hi], color=color, lw=3,
                    solid_capstyle="round")
            ax.text(-0.07, r.ratio_in_period, f"{r.group}\n({r.periods:,}): {r.ratio_in_period:.1f}×",
                    ha="right", va="center", fontsize=9, color=INK)
            ax.text(1.07, r.ratio_next_year, f"{r.ratio_next_year:.1f}×", ha="left", va="center",
                    fontsize=10, color=INK, fontweight="bold")
        base = nxt[nxt.group == "All periods"].iloc[0]
        ax.axhline(1, color=AXIS, lw=1)
        ax.text(1.07, base.ratio_next_year - 0.12, f"all mines: {base.ratio_next_year:.1f}×",
                ha="left", va="top", fontsize=8.5, color=INK_2)
        ax.set_xlim(-1.45, 1.5)
        ax.set_xticks([0, 1], [period, "The next 12 months"])
        ax.set_ylim(0, top)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[0].set_ylabel("Injuries compared with the\nmine's normal rate (1 = normal)")
    fig.suptitle("One bad quarter says little about the next year. A year above the limit does.",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "limits_next_year")


def plot_funnel(f: pd.DataFrame, year: int) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    e = np.geomspace(f.expected.min() * 0.9, f.expected.max() * 1.2, 300)
    ax.fill_between(e, poisson_limit(e, ALARM), poisson_limit(e, 1 - ALARM), color=BLUE_LIGHT,
                    alpha=0.8, linewidth=0, label="Normal range for a mine this size")
    ax.axhline(1, color=INK_2, lw=1.2, label="Average for the mine type")
    normal = f[~f.above_limit]
    ax.scatter(normal.expected, normal.ratio, s=22, color=BLUE, edgecolor="white", linewidth=1,
               zorder=3, label="Mine")
    high = f[f.above_limit]
    ax.scatter(high.expected, high.ratio, s=34, color=CRITICAL, edgecolor="white", linewidth=1,
               zorder=4, label=f"Above the limit ({len(high)} mines)")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel(f"Injuries expected in {year} for a mine of its type and hours (bigger mines to the right)\n"
                  f"Mines with at least {MIN_YEAR_HOURS:,} hours worked in the year")
    ax.set_ylabel("Injuries compared with the\naverage for its type (1 = average)")
    ax.set_ylim(0, min(f.ratio.max() * 1.05, 12))
    above_avg = int((f.ratio > 1).sum())
    ax.set_title(f"{year}: {above_avg} mines were above their type's average; "
                 f"{len(high)} were above it by more than luck explains", loc="left")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, f"funnel_{year}")


def main() -> int:
    style()
    con = connect()
    mq = load(con)
    con.close()
    last_year = int(mq.cal_yr.max())

    a = prior_strength(mq)
    print(f"prior strength a = {a:.2f} injuries' worth")

    q = quarter_limits(mq, a)
    y = year_limits(mq, a)
    results = {"prior_strength_injuries": a, "alarm_level": ALARM, "history_quarters": HISTORY,
               "min_quarter_hours": MIN_QUARTER_HOURS, "min_year_hours": MIN_YEAR_HOURS}
    nexts = {}
    for name, d, last_full in [("quarters", q, q.qi <= q.qi.max() - 4),
                               ("years", y, y.cal_yr <= last_year - 1)]:
        results[name] = {
            "calibration": calibration(d),
            "swings_2023_2025": swings_vs_real(d, (2023, last_year)),
            "swings_2017_2025": swings_vs_real(d, (FIRST_CHECKED, last_year)),
        }
        nexts[name] = what_happened_next(d, last_full)
        results[name]["what_happened_next"] = nexts[name].round(3).to_dict(orient="records")
        print(name, results[name]["calibration"])
        print(" 2023-25:", results[name]["swings_2023_2025"])
        print(" 2017-25:", results[name]["swings_2017_2025"])
        print(nexts[name].round(2).to_string(index=False))

    alerts = y[(y.cal_yr == last_year) & y.above_limit].sort_values("chance")
    cols = ["mine_id", "mine_name", "state", "mine_type", "hours", "injuries", "rate", "normal_rate",
            "expected", "upper_limit", "chance"]
    print(f"\nMines above their 12-month limit in {last_year}:")
    print(alerts[cols].round(3).to_string(index=False))
    results[f"mines_above_year_limit_{last_year}"] = alerts[cols].round(4).to_dict(orient="records")

    f = funnel(mq, last_year)
    results["funnel"] = {"year": last_year, "mines": len(f), "above_average": int((f.ratio > 1).sum()),
                         "above_limit": int(f.above_limit.sum()),
                         "above_limit_mines": f[f.above_limit][["mine_name", "state", "mine_type",
                                                                "injuries", "expected", "ratio"]]
                         .round(2).to_dict(orient="records")}

    example = pick_example(q)
    results["example_mine"] = example
    plot_example(q, example)
    plot_next(nexts["quarters"], nexts["years"])
    plot_funnel(f, last_year)
    save_results("limits", results)

    keep = ["mine_id", "mine_name", "state", "mine_type", "cal_yr", "hours", "injuries", "rate",
            "normal_rate", "expected", "upper_limit", "chance", "above_limit", "looked_worse"]
    quarters_out, years_out = q[keep[:5] + ["cal_qtr"] + keep[5:]], y[keep]  # noqa: F841
    con = connect(read_only=False)
    con.execute("CREATE OR REPLACE TABLE mine_limits AS "
                "SELECT * FROM quarters_out ORDER BY mine_id, cal_yr, cal_qtr")
    con.execute("CREATE OR REPLACE TABLE mine_year_limits AS "
                "SELECT * FROM years_out ORDER BY mine_id, cal_yr")
    con.close()
    print(f"  tables: mine_limits ({len(q):,} rows), mine_year_limits ({len(y):,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
