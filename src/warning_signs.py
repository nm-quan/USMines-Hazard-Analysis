"""Warning signs: what comes before injuries at a mine?

Part of the overarching question: can safety data warn us before people get hurt,
and show which safety checks actually work?

Run from the project folder, after clean.py:
    python src/warning_signs.py

Everything known at the end of a quarter becomes a possible warning sign for the
next quarter, in seven groups:
    own injury record      injuries over 3, 12 and 36 months, lost time, serious
    accidents, no injury   roof falls, fires, ignitions, floods where nobody was hurt
                           (the closest this data gets to near misses)
    what inspectors found  all dangers, serious ones, ones that could be fatal or
                           permanent, high negligence, stronger orders, repeat
                           breaches of the same rule, and the kind of hazard
    inspection effort      inspector hours and visits, visits after complaints
    size and operations    hours, workforce and its growth, tons per hour,
                           share of hours underground
    mine and conditions    mine type, seam height, methane history, shift pattern
    time of year

Two ways of asking what matters:
1. Forecast. LightGBM predicts next quarter's injury rate (next quarter's hours are
   the exposure, so size alone cannot carry the forecast). Trained on 2016-22,
   tested on 2023-25. Each group is dropped in turn to see how much of the
   forecast's edge is lost without it; SHAP shows the direction.
2. Same mine over time. For each warning sign, a negative binomial regression with
   a level per mine and per quarter asks whether a mine had more injuries after
   quarters with that sign than in its other quarters. It allows for inspector
   hours and this quarter's injuries. Errors are clustered by mine.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_poisson_deviance

from common import AXIS, BLUE, INK, INK_2, connect, ratio_ci, save, save_results, style

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
TRAIN_LAST, TEST_FIRST, SEED = 2022, 2023, 7
PRIOR_STRENGTH = 2.24   # from limits.py: the type average counts as about 2 injuries

FEATURES_SQL = r"""
WITH v AS (
    SELECT c.mine_id, c.cal_yr, c.cal_qtr, c.issue_date, c.rule_broken,
           trim(r.INJ_ILLNESS) AS severity, trim(r.NEGLIGENCE) AS negligence,
           trim(r.SECTION_OF_ACT_1) AS action,
           TRY_CAST(regexp_extract(c.rule_broken, '^(\d+)\.', 1) AS INT) AS part,
           TRY_CAST(regexp_extract(c.rule_broken, '^\d+\.(\d+)', 1) AS INT) AS sec
    FROM violations c JOIN raw_violations r ON trim(r.VIOLATION_NO) = c.violation_no
), v2 AS (
    SELECT *,
           date_diff('day', lag(issue_date) OVER (PARTITION BY mine_id, rule_broken ORDER BY issue_date),
                     issue_date) AS days_since_same_rule,
           CASE WHEN (part = 75 AND sec BETWEEN 200 AND 299) OR (part = 77 AND sec BETWEEN 1000 AND 1099)
                     THEN 'roof'
                WHEN part = 75 AND sec BETWEEN 300 AND 399 THEN 'ventilation'
                WHEN (part = 75 AND sec BETWEEN 400 AND 499) OR (part IN (75, 77) AND sec BETWEEN 1100 AND 1199)
                     THEN 'fire'
                WHEN (part = 75 AND sec BETWEEN 500 AND 1099) OR (part = 77 AND sec BETWEEN 500 AND 999)
                     THEN 'electrical'
                WHEN (part = 75 AND sec BETWEEN 1400 AND 1499) OR (part = 77 AND sec BETWEEN 1600 AND 1699)
                     THEN 'haulage'
                WHEN (part = 75 AND sec BETWEEN 1700 AND 1799) OR (part = 77 AND sec BETWEEN 400 AND 499)
                     THEN 'machinery'
                ELSE 'other' END AS hazard
    FROM v
)
SELECT mine_id, cal_yr, cal_qtr,
       count(*) FILTER (WHERE severity IN ('Fatal', 'Permanent'))                AS fatal_perm,
       count(*) FILTER (WHERE negligence IN ('HighNegligence', 'Reckless'))      AS high_neg,
       count(*) FILTER (WHERE action IN ('104(b)', '104(d)(1)', '104(d)(2)', '107(a)',
                                         '104(e)(1)', '104(e)(2)'))             AS orders,
       count(*) FILTER (WHERE days_since_same_rule <= 365)                       AS repeats,
       count(*) FILTER (WHERE hazard = 'roof')        AS v_roof,
       count(*) FILTER (WHERE hazard = 'ventilation') AS v_vent,
       count(*) FILTER (WHERE hazard = 'fire')        AS v_fire,
       count(*) FILTER (WHERE hazard = 'electrical')  AS v_elec,
       count(*) FILTER (WHERE hazard = 'haulage')     AS v_haul,
       count(*) FILTER (WHERE hazard = 'machinery')   AS v_mach
FROM v2 GROUP BY 1, 2, 3
"""

NO_INJURY_SQL = """
SELECT MINE_ID AS mine_id, TRY_CAST(CAL_YR AS INT) AS cal_yr, TRY_CAST(CAL_QTR AS INT) AS cal_qtr,
       count(*)                                                   AS no_injury,
       count(*) FILTER (WHERE trim(CLASSIFICATION) LIKE 'FALL OF %') AS no_injury_falls
FROM raw_accidents
WHERE DEGREE_INJURY_CD = '00' AND MINE_ID IN (SELECT mine_id FROM mines)
GROUP BY 1, 2, 3
"""

PRODUCTION_SQL = """
SELECT lpad(trim(MINE_ID), 7, '0') AS mine_id, CAST(CAL_YR AS INT) AS cal_yr, CAST(CAL_QTR AS INT) AS cal_qtr,
       sum(TRY_CAST(COAL_PRODUCTION AS DOUBLE))                                  AS tons,
       coalesce(sum(TRY_CAST(HOURS_WORKED AS DOUBLE)) FILTER (WHERE trim(SUBUNIT_CD) = '01'), 0) AS ug_hours
FROM raw_mine_hours
WHERE upper(trim(COAL_METAL_IND)) = 'C' AND TRY_CAST(CAL_YR AS INT) BETWEEN 2015 AND 2025
GROUP BY 1, 2, 3
"""

VISITS_SQL = """
SELECT mine_id, cal_yr, cal_qtr,
       count(*) FILTER (WHERE activity ILIKE '%complaint%') AS complaint_visits,
       count(*) FILTER (WHERE activity ILIKE '%accident%')  AS accident_visits
FROM inspections GROUP BY 1, 2, 3
"""

MINES_SQL = """
SELECT m.mine_id,
       CASE WHEN TRY_CAST(r.AVG_MINE_HEIGHT AS DOUBLE) > 0 THEN TRY_CAST(r.AVG_MINE_HEIGHT AS DOUBLE) END AS seam_height,
       (trim(r.CURRENT_103I) <> 'Never Had 103I Status')::INT AS gassy,
       TRY_CAST(r.HOURS_PER_SHIFT AS DOUBLE)     AS shift_hours,
       TRY_CAST(r.PROD_SHIFTS_PER_DAY AS DOUBLE) AS shifts_per_day,
       TRY_CAST(r.DAYS_PER_WEEK AS DOUBLE)       AS days_per_week
FROM mines m JOIN raw_mines r ON r.MINE_ID = m.mine_id
"""

FAMILIES = {
    "Own injury record": ["injuries", "lost_time_injuries", "inj_4q", "rate_4q", "inj_12q", "rate_12q",
                          "lost_4q", "serious_12q"],
    "Accidents with no injury": ["no_injury", "no_injury_4q", "no_injury_falls_4q"],
    "What inspectors found": ["dangers_cited", "serious_dangers", "ss_4q", "fatal_perm", "fatal_perm_4q",
                              "high_neg_4q", "orders_4q", "repeats_4q", "v_roof_4q", "v_vent_4q",
                              "v_fire_4q", "v_elec_4q", "v_haul_4q", "v_mach_4q"],
    "Inspection effort": ["inspector_hours", "insp_hours_4q", "inspections", "regular_inspections",
                          "complaint_visits_4q", "accident_visits_4q"],
    "Size and operations": ["hours_worked", "avg_employees", "hours_4q", "emp_growth", "tons_per_hour",
                            "tph_change", "ug_share", "active_12q"],
    "Mine and conditions": ["mine_type_code", "seam_height", "gassy", "shift_hours", "shifts_per_day",
                            "days_per_week"],
    "Time of year": ["qtr_next"],
}
LABELS = {
    "injuries": "Injuries this quarter", "lost_time_injuries": "Lost time injuries this quarter",
    "inj_4q": "Injuries, last 12 months", "rate_4q": "Injury rate, last 12 months",
    "inj_12q": "Injuries, last 3 years", "rate_12q": "Injury rate, last 3 years",
    "lost_4q": "Lost time injuries, last 12 months", "serious_12q": "Serious injuries, last 3 years",
    "no_injury": "Accidents with no injury this quarter", "no_injury_4q": "Accidents with no injury, last 12 months",
    "no_injury_falls_4q": "Roof or rib falls with no injury, last 12 months",
    "dangers_cited": "Dangers found this quarter", "serious_dangers": "Serious dangers this quarter",
    "ss_4q": "Serious dangers, last 12 months", "fatal_perm": "Could-be-fatal dangers this quarter",
    "fatal_perm_4q": "Could-be-fatal dangers, last 12 months", "high_neg_4q": "High negligence findings, last 12 months",
    "orders_4q": "Stronger orders, last 12 months", "repeats_4q": "Repeat breaches of a rule, last 12 months",
    "v_roof_4q": "Roof and ground dangers, last 12 months", "v_vent_4q": "Ventilation dangers, last 12 months",
    "v_fire_4q": "Coal dust and fire dangers, last 12 months", "v_elec_4q": "Electrical dangers, last 12 months",
    "v_haul_4q": "Haulage dangers, last 12 months", "v_mach_4q": "Machinery dangers, last 12 months",
    "inspector_hours": "Inspector hours this quarter", "insp_hours_4q": "Inspector hours, last 12 months",
    "inspections": "Inspector visits this quarter", "regular_inspections": "Full inspections this quarter",
    "complaint_visits_4q": "Visits after complaints, last 12 months",
    "accident_visits_4q": "Accident investigations, last 12 months",
    "hours_worked": "Hours worked this quarter", "avg_employees": "Employees this quarter",
    "hours_4q": "Hours worked, last 12 months", "emp_growth": "Workforce growth on a year ago",
    "tons_per_hour": "Tons of coal per hour worked", "tph_change": "Tons per hour against the last year",
    "ug_share": "Share of hours underground", "active_12q": "Quarters worked in the last 3 years",
    "mine_type_code": "Mine type", "seam_height": "Seam height", "gassy": "Methane spot checks (ever)",
    "shift_hours": "Hours per shift", "shifts_per_day": "Production shifts per day",
    "days_per_week": "Days worked per week", "qtr_next": "Quarter of the year",
}


# ---------------------------------------------------------------- data

def rolling_sum(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).sum()


def build(con) -> pd.DataFrame:
    mq = con.sql("SELECT * FROM mine_quarter").df()
    extra = [con.sql(sql).df() for sql in (FEATURES_SQL, NO_INJURY_SQL, PRODUCTION_SQL, VISITS_SQL)]
    static = con.sql(MINES_SQL).df()

    mq["qi"] = mq.cal_yr * 4 + mq.cal_qtr - 1
    mines = mq[["mine_id", "mine_name", "mine_type"]].drop_duplicates("mine_id")
    grid = mines.merge(pd.DataFrame({"qi": np.arange(mq.qi.min(), mq.qi.max() + 1)}), how="cross")
    grid["cal_yr"], grid["cal_qtr"] = grid.qi // 4, grid.qi % 4 + 1
    grid = grid.merge(mq.drop(columns=["mine_name", "mine_type", "state"]), how="left",
                      on=["mine_id", "cal_yr", "cal_qtr", "qi"])
    for e in extra:
        grid = grid.merge(e, how="left", on=["mine_id", "cal_yr", "cal_qtr"])
    counts = [c for c in grid.columns if c not in ("mine_id", "mine_name", "mine_type", "qi", "cal_yr", "cal_qtr")]
    grid[counts] = grid[counts].fillna(0)
    grid = grid.sort_values(["mine_id", "qi"]).reset_index(drop=True)
    g = grid.groupby("mine_id")

    def past(col: str, n: int) -> pd.Series:
        return g[col].transform(rolling_sum, n)

    grid["inj_4q"], grid["inj_12q"] = past("injuries", 4), past("injuries", 12)
    grid["hours_4q"], grid["hours_12q"] = past("hours_worked", 4), past("hours_worked", 12)
    grid["rate_4q"] = grid.inj_4q / grid.hours_4q.where(grid.hours_4q > 0) * 1e6
    grid["rate_12q"] = grid.inj_12q / grid.hours_12q.where(grid.hours_12q > 0) * 1e6
    grid["lost_4q"], grid["serious_12q"] = past("lost_time_injuries", 4), past("serious_injuries", 12)
    grid["no_injury_4q"], grid["no_injury_falls_4q"] = past("no_injury", 4), past("no_injury_falls", 4)
    for col in ["fatal_perm", "high_neg", "orders", "repeats", "v_roof", "v_vent", "v_fire", "v_elec",
                "v_haul", "v_mach", "complaint_visits", "accident_visits"]:
        grid[f"{col}_4q"] = past(col, 4)
    grid["ss_4q"], grid["insp_hours_4q"] = past("serious_dangers", 4), past("inspector_hours", 4)
    grid["active_12q"] = g.hours_worked.transform(lambda s: rolling_sum((s > 0).astype(int), 12))

    prev_emp = g.avg_employees.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    grid["emp_growth"] = grid.avg_employees / prev_emp.where(prev_emp > 0)
    grid["tons_per_hour"] = grid.tons / grid.hours_worked.where(grid.hours_worked > 0)
    prev_tph = g.tons_per_hour.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    grid["tph_change"] = grid.tons_per_hour / prev_tph.where(prev_tph > 0)
    grid["ug_share"] = grid.ug_hours / grid.hours_worked.where(grid.hours_worked > 0)
    grid = grid.merge(static, how="left", on="mine_id")
    grid["mine_type_code"] = grid.mine_type.map({"Underground": 0, "Surface": 1, "Facility": 2})

    grid["y_next"] = g.injuries.shift(-1)
    grid["hours_next"] = g.hours_worked.shift(-1)
    grid["year_next"] = (grid.qi + 1) // 4
    grid["qtr_next"] = (grid.qi + 1) % 4 + 1
    rows = grid[(grid.hours_worked > 0) & (grid.hours_next > 0) & (grid.year_next <= 2025)
                & (grid.qi >= mq.qi.min() + 3)].copy()
    return rows


# ---------------------------------------------------------------- 1. forecast

PARAMS = {"objective": "poisson", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "seed": SEED, "verbose": -1, "deterministic": True, "num_threads": 4}


def dataset(d: pd.DataFrame, cols: list[str]) -> lgb.Dataset:
    """The model starts every mine at the average rate times its hours (the offset)
    and learns how far each one sits above or below it."""
    cat = ["mine_type_code"] if "mine_type_code" in cols else []
    return lgb.Dataset(d[cols], d.y_next, init_score=d.offset, categorical_feature=cat,
                       free_raw_data=False)


def fit(train: pd.DataFrame, cols: list[str]) -> lgb.Booster:
    """Choose the number of trees on 2021-22 (trained on the years before), then refit."""
    early, late = train[train.year_next <= TRAIN_LAST - 2], train[train.year_next > TRAIN_LAST - 2]
    probe = lgb.train(PARAMS, dataset(early, cols), num_boost_round=3000, valid_sets=[dataset(late, cols)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.train(PARAMS, dataset(train, cols), num_boost_round=max(probe.best_iteration, 1))


def predict(model: lgb.Booster, d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.exp(model.predict(d[cols], raw_score=True) + d.offset)


def forecast(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = rows.copy()
    train_mask = rows.year_next <= TRAIN_LAST
    base_rate = rows[train_mask].y_next.sum() / rows[train_mask].hours_next.sum()
    rows["offset"] = np.log(rows.hours_next * base_rate)
    train, test = rows[train_mask], rows[rows.year_next >= TEST_FIRST].copy()
    type_rate = train.groupby("mine_type").apply(lambda d: d.y_next.sum() / d.hours_next.sum())
    mu = test.mine_type.map(type_rate)
    base = mean_poisson_deviance(test.y_next, mu * test.hours_next)

    def explained(pred) -> float:
        return 1 - mean_poisson_deviance(test.y_next, np.clip(pred, 1e-9, None)) / base

    own = (PRIOR_STRENGTH + test.inj_12q) / (PRIOR_STRENGTH / mu + test.hours_12q) * test.hours_next
    all_cols = [c for cols in FAMILIES.values() for c in cols]
    record_cols = FAMILIES["Own injury record"] + ["mine_type_code"]
    full = fit(train, all_cols)
    test["pred_full"] = predict(full, test, all_cols)
    record = fit(train, record_cols)
    stages = {
        "Average for the mine type": 0.0,
        "The mine's own record (smoothed)": explained(own),
        "Model: own record and mine type": explained(predict(record, test, record_cols)),
        "Model: every warning sign": explained(test.pred_full),
    }
    print("  share of the variation explained beyond the mine-type average (2023-25):")
    for k, v in stages.items():
        print(f"    {k:<36} {v:.1%}")

    drops = []
    for fam, cols in FAMILIES.items():
        keep = [c for c in all_cols if c not in cols]
        m = fit(train, keep)
        lost = stages["Model: every warning sign"] - explained(predict(m, test, keep))
        drops.append({"family": fam, "explained_without": stages["Model: every warning sign"] - lost,
                      "share_of_edge_lost": lost / stages["Model: every warning sign"]})
        print(f"    without {fam:<26} edge lost {lost / stages['Model: every warning sign']:.1%}")
    drops = pd.DataFrame(drops).sort_values("share_of_edge_lost", ascending=False)

    # Size-neutral check: among mines with 10+ workers, how risky is the model's top tenth?
    big = test[test.hours_worked >= 20_000].copy()
    big["pred_rate"] = big.pred_full / big.hours_next
    big["rank"] = big.groupby("qi").pred_rate.rank(ascending=False, pct=True)
    top = big[big["rank"] <= 0.10]
    lift = (top.y_next.sum() / top.hours_next.sum()) / (big.y_next.sum() / big.hours_next.sum())

    sample = test[all_cols].sample(min(6000, len(test)), random_state=SEED)
    values = shap.TreeExplainer(full).shap_values(sample)
    imp = pd.DataFrame({"feature": all_cols, "mean_abs_shap": np.abs(values).mean(axis=0)})
    imp["direction"] = [
        np.sign(np.corrcoef(sample[f].fillna(sample[f].median()), values[:, i])[0, 1])
        if sample[f].nunique() > 1 else 0 for i, f in enumerate(all_cols)]
    imp["family"] = imp.feature.map({c: fam for fam, cols in FAMILIES.items() for c in cols})
    imp["label"] = imp.feature.map(LABELS)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    fam_share = (imp.groupby("family").mean_abs_shap.sum() / imp.mean_abs_shap.sum()).sort_values(ascending=False)
    out = {"explained_beyond_type_average": stages, "top_tenth_rate_lift_mines_over_20k_hours": float(lift),
           "train_rows": len(train), "test_rows": len(test), "trees": full.num_trees(),
           "shap_share_by_family": fam_share.round(4).to_dict()}
    return out, drops, imp


# ---------------------------------------------------------------- 2. same mine over time

SIGNS = [
    ("Accident with no injury", "any_no_injury", "yes/no"),
    ("Roof or rib fall with no injury", "any_no_injury_fall", "yes/no"),
    ("Serious (S&S) dangers", "x_ss", "per doubling"),
    ("Dangers that could be fatal or permanent", "x_fatal", "per doubling"),
    ("High negligence or reckless finding", "any_high_neg", "yes/no"),
    ("Stronger order (not fixed, unwarrantable, imminent danger)", "any_order", "yes/no"),
    ("Repeat breaches of the same rule", "x_repeat", "per doubling"),
    ("Visit after a complaint", "any_complaint", "yes/no"),
    ("Workforce up 25% or more on a year ago", "grew_fast", "yes/no"),
    ("Tons of coal per hour worked", "x_tph", "per doubling"),
]


def same_mine(rows: pd.DataFrame) -> pd.DataFrame:
    d = rows.copy()
    d["any_no_injury"] = (d.no_injury > 0).astype(int)
    d["any_no_injury_fall"] = (d.no_injury_falls > 0).astype(int)
    d["x_ss"] = np.log2(1 + d.serious_dangers)
    d["x_fatal"] = np.log2(1 + d.fatal_perm)
    d["any_high_neg"] = (d.high_neg > 0).astype(int)
    d["any_order"] = (d.orders > 0).astype(int)
    d["x_repeat"] = np.log2(1 + d.repeats)
    d["any_complaint"] = (d.complaint_visits > 0).astype(int)
    d["grew_fast"] = (d.emp_growth >= 1.25).astype(int)
    d["x_tph"] = np.log2(1 + d.tons_per_hour.fillna(0))
    d["x_insp"] = np.log2(1 + d.inspector_hours)
    d["x_inj"] = np.log2(1 + d.injuries)
    d = d[d.groupby("mine_id").y_next.transform("sum") > 0]
    off = np.log(d.hours_next)
    groups = {"groups": pd.factorize(d.mine_id)[0]}
    out = []
    for label, var, unit in SIGNS:
        formula = f"y_next ~ {var} + x_insp + x_inj + C(qi) + C(mine_id)"
        pois = smf.glm(formula, d, family=sm.families.Poisson(), offset=off).fit()
        alpha = max(float(((d.y_next - pois.mu) ** 2 - d.y_next).sum() / (pois.mu ** 2).sum()), 1e-4)
        nb = smf.glm(formula, d, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(
            cov_type="cluster", cov_kwds=groups)
        rr, lo, hi, p = ratio_ci(nb, var)
        share = float((d[var] > 0).mean())
        out.append({"sign": label, "unit": unit, "ratio": rr, "lo": lo, "hi": hi, "p": p,
                    "share_of_quarters_with_it": share})
        print(f"    {label:<58} {rr:.2f} ({lo:.2f} to {hi:.2f}) p={p:.3f}")
    res = pd.DataFrame(out)
    res.attrs["rows"], res.attrs["mines"] = len(d), int(d.mine_id.nunique())
    return res


# ---------------------------------------------------------------- figures

def plot_stages(stages: dict) -> None:
    names = list(stages)[1:][::-1]
    vals = [stages[n] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(names))
    ax.barh(y, vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.4, yi, f"{v:.1f}%", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of the differences in next quarter's injury rates explained,\n"
                  "beyond the average for each mine type (tested on 2023-2025)")
    ax.set_title("A mine's own record carries most of the warning", loc="left")
    fig.tight_layout()
    save(fig, "signs_forecast")


def plot_drops(drops: pd.DataFrame) -> None:
    d = drops.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(d))
    vals = d.share_of_edge_lost.clip(lower=0) * 100
    ax.barh(y, vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.5, yi, f"{v:.0f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, d.family)
    ax.set_xlim(0, max(vals.max() * 1.25, 5))
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("How much of the forecast's edge is lost when this group is left out (%)")
    ax.set_title("Leave out the injury record and the forecast loses most; other groups overlap", loc="left")
    fig.tight_layout()
    save(fig, "signs_groups")


def plot_shap(imp: pd.DataFrame) -> None:
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(top))
    ax.barh(y, top.mean_abs_shap, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    for yi, (_, r) in zip(y, top.iterrows()):
        if r.feature == "mine_type_code":
            text = "underground → higher"
        else:
            text = "higher → more injuries" if r.direction > 0 else "higher → fewer injuries"
        ax.text(r.mean_abs_shap + top.mean_abs_shap.max() * 0.02, yi, f"{text}  ({r.family.lower()})",
                va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, top.label, fontsize=9)
    ax.set_xlim(0, top.mean_abs_shap.max() * 2.0)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average push on the forecast injury rate (SHAP, log scale)")
    ax.set_title("The single strongest signs, in the forecast of next quarter's injury rate", loc="left")
    fig.tight_layout()
    save(fig, "signs_top")


def plot_same_mine(res: pd.DataFrame) -> None:
    d = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows()):
        clear = r.lo > 1 or r.hi < 1
        color = BLUE if clear else "#9ec5f4"
        ax.plot([r.lo, r.hi], [yi, yi], color=color, lw=2.5, solid_capstyle="round")
        ax.plot(r.ratio, yi, "o", color=color, ms=8)
        ax.text(r.hi + 0.015, yi, f"{r.ratio:.2f}" + ("" if clear else "  (no clear link)"),
                va="center", fontsize=9, color=INK if clear else INK_2)
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_yticks(y, [f"{s} ({u})" for s, u in zip(d.sign, d.unit)], fontsize=9)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Injuries next quarter, compared with the same mine's other quarters (95% range)")
    ax.set_title("Which signs came before more injuries at the same mine?\n"
                 "Allowing for inspector hours and this quarter's injuries", loc="left")
    fig.tight_layout()
    save(fig, "signs_same_mine")


def main() -> int:
    style()
    con = connect()
    rows = build(con)
    con.close()
    print(f"{len(rows):,} mine-quarters, {rows.mine_id.nunique():,} mines")

    print("1. Forecast")
    fc, drops, imp = forecast(rows)
    print(imp.head(15)[["label", "family", "mean_abs_shap", "direction"]].round(4).to_string(index=False))
    print("  SHAP share by group:", fc["shap_share_by_family"])
    print(f"  top tenth by forecast rate had {fc['top_tenth_rate_lift_mines_over_20k_hours']:.2f}x the average rate")

    print("2. Same mine over time")
    sm_res = same_mine(rows)

    plot_stages(fc["explained_beyond_type_average"])
    plot_drops(drops)
    plot_shap(imp)
    plot_same_mine(sm_res)
    save_results("warning_signs", {
        "forecast": fc,
        "forecast_groups_dropped": drops.round(4).to_dict(orient="records"),
        "top_signs": imp.head(20).round(4).to_dict(orient="records"),
        "same_mine": sm_res.round(4).to_dict(orient="records"),
        "same_mine_sample": {"rows": sm_res.attrs["rows"], "mines": sm_res.attrs["mines"]},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
