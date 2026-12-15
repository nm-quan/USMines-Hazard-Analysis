"""Do dangers found come before injuries, and which mines should be checked first?

Run from the project folder, after clean.py:
    python src/watch_list.py

Part A: do mines where inspectors found more serious dangers this quarter have
more injuries next quarter? A negative binomial regression of next quarter's
injuries, with hours worked next quarter as the exposure, built up one step at a
time so the effect of each allowance is visible:
    1. no allowances
    2. + mine type and the quarter (industry-wide ups and downs)
    3. + a separate level for every mine, so each mine is compared with itself
    4. + inspector hours this quarter (more looking finds more dangers)   <- main
    5. + this quarter's injuries
    6. the main model on underground mines only
Errors are clustered by mine. It shows a link, not proof of cause.

Part B: rank mines by expected injuries next quarter. Train on 2015 to 2022,
test on 2023 to 2025, and compare a simple rule (last year's injury rate), the
regression and LightGBM, by the share of next quarter's injuries at the mines in
the top tenth of each list. SHAP shows what pushes a mine up the list.

Writes the table watch_list to the database for the dashboard.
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

from common import (AXIS, BLUE, INK, INK_2, MUTED, ORANGE, AQUA, connect, poisson_ci,
                    ratio_ci, save, save_results, style)

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
TRAIN_LAST, TEST_FIRST = 2022, 2023
TOP_SHARE = 0.10
SEED = 7


# ---------------------------------------------------------------- data

def load(con) -> pd.DataFrame:
    mq = con.sql("SELECT * FROM mine_quarter").df()
    mq["qi"] = mq.cal_yr * 4 + mq.cal_qtr - 1
    return mq


def rolling_sum(s: pd.Series, n: int) -> pd.Series:
    """Sum of this value and the n - 1 before it."""
    return s.rolling(n, min_periods=1).sum()


def panel(mq: pd.DataFrame) -> pd.DataFrame:
    """One row per mine and quarter t, with what was known at the end of t and the
    injuries in t + 1. Quarters a mine did not work count as zero hours."""
    cols = ["hours_worked", "avg_employees", "injuries", "lost_time_injuries", "dangers_cited",
            "serious_dangers", "inspections", "regular_inspections", "inspector_hours"]
    mines = mq[["mine_id", "mine_name", "state", "mine_type"]].drop_duplicates("mine_id")
    grid = mines.merge(pd.DataFrame({"qi": np.arange(mq.qi.min(), mq.qi.max() + 1)}), how="cross")
    grid = grid.merge(mq[["mine_id", "qi", *cols]], on=["mine_id", "qi"], how="left")
    grid[cols] = grid[cols].fillna(0)
    grid = grid.sort_values(["mine_id", "qi"]).reset_index(drop=True)
    g = grid.groupby("mine_id")
    for col, short in [("hours_worked", "hours"), ("injuries", "inj"), ("serious_dangers", "ss"),
                       ("dangers_cited", "dangers"), ("inspector_hours", "insp_hours")]:
        grid[f"{short}_4q"] = g[col].transform(rolling_sum, 4)
        if short in ("hours", "inj"):
            grid[f"{short}_12q"] = g[col].transform(rolling_sum, 12)
    grid["active_12q"] = g.hours_worked.transform(lambda s: rolling_sum((s > 0).astype(int), 12))
    grid["rate_4q"] = np.where(grid.hours_4q > 0, grid.inj_4q / grid.hours_4q.where(grid.hours_4q > 0) * 1e6, np.nan)
    grid["rate_12q"] = np.where(grid.hours_12q > 0, grid.inj_12q / grid.hours_12q.where(grid.hours_12q > 0) * 1e6, np.nan)
    grid["y_next"] = g.injuries.shift(-1)
    grid["hours_next"] = g.hours_worked.shift(-1)
    grid["qi_next"] = grid.qi + 1
    grid["year_next"] = grid.qi_next // 4
    grid["qtr_next"] = grid.qi_next % 4 + 1
    grid["cal_yr"], grid["cal_qtr"] = grid.qi // 4, grid.qi % 4 + 1
    # Rows where the mine worked this quarter. The target needs it to work next quarter too.
    return grid[grid.hours_worked > 0].rename(columns={
        "hours_worked": "hours", "avg_employees": "employees", "lost_time_injuries": "lost_time",
        "serious_dangers": "ss", "dangers_cited": "dangers", "inspector_hours": "insp_hours"})


# ---------------------------------------------------------------- part A: the link

def nb_fit(formula: str, d: pd.DataFrame):
    """Negative binomial regression. The spread (alpha) comes from a Poisson fit by the
    method of moments; errors are clustered by mine, so they stay valid either way."""
    off = np.log(d.hours_next)
    groups = {"groups": pd.factorize(d.mine_id)[0]}
    pois = smf.glm(formula, d, family=sm.families.Poisson(), offset=off).fit()
    y, mu = d.y_next, pois.mu
    alpha = max(float(((y - mu) ** 2 - y).sum() / (mu ** 2).sum()), 1e-4)
    fit = smf.glm(formula, d, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(
        cov_type="cluster", cov_kwds=groups)
    return fit, alpha


def link(p: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    d = p[(p.hours_next > 0) & (p.year_next <= 2025)].copy()
    d["x"] = np.log2(1 + d.ss)                       # +1 per doubling of serious dangers
    d["other"] = np.log2(1 + d.dangers - d.ss)
    d["insp"] = np.log2(1 + d.insp_hours)
    d["inj_now"] = np.log2(1 + d.injuries)
    d["band"] = pd.cut(d.ss, [-1, 0, 2, 5, 10, np.inf],
                       labels=["none", "1-2", "3-5", "6-10", "more than 10"])
    # The same mines in every step: a mine with no injuries next quarter, ever, says
    # nothing once it is compared with itself.
    d = d[d.groupby("mine_id").y_next.transform("sum") > 0]

    steps = [
        ("1. No allowances", "y_next ~ x", d),
        ("2. + mine type and quarter", "y_next ~ x + C(mine_type) + C(qi)", d),
        ("3. + each mine compared with itself", "y_next ~ x + C(qi) + C(mine_id)", d),
        ("4. + inspector hours (main model)", "y_next ~ x + insp + C(qi) + C(mine_id)", d),
        ("5. + this quarter's injuries", "y_next ~ x + insp + inj_now + C(qi) + C(mine_id)", d),
        ("6. Main model, underground mines only", "y_next ~ x + insp + C(qi) + C(mine_id)",
         d[d.mine_type == "Underground"]),
    ]
    rows = []
    for label, formula, data in steps:
        fit, alpha = nb_fit(formula, data)
        rr, lo, hi, pval = ratio_ci(fit, "x")
        rows.append({"step": label, "ratio_per_doubling": rr, "lo": lo, "hi": hi, "p": pval,
                     "alpha": alpha, "rows": len(data), "mines": int(data.mine_id.nunique())})
        print(f"  {label:<42} {rr:.3f} ({lo:.3f} to {hi:.3f}) p={pval:.3g}")
    ladder = pd.DataFrame(rows)

    extra = {}
    fit, _ = nb_fit("y_next ~ x + other + insp + C(qi) + C(mine_id)", d)
    extra["serious_and_other_dangers"] = {
        "serious_per_doubling": ratio_ci(fit, "x"), "other_per_doubling": ratio_ci(fit, "other")}
    fit, _ = nb_fit("y_next ~ C(band) + insp + C(qi) + C(mine_id)", d)
    bands = []
    for b in ["1-2", "3-5", "6-10", "more than 10"]:
        rr, lo, hi, pval = ratio_ci(fit, f"C(band)[T.{b}]")
        bands.append({"band": b, "ratio_vs_none": rr, "lo": lo, "hi": hi, "p": pval,
                      "mine_quarters": int((d.band == b).sum())})
    bands = pd.DataFrame(bands)
    print(bands.round(3).to_string(index=False))
    rr, lo, hi, pval = extra["serious_and_other_dangers"]["other_per_doubling"]
    print(f"  other dangers per doubling: {rr:.3f} ({lo:.3f} to {hi:.3f})")
    extra["sample"] = {"rows": len(d), "mines": int(d.mine_id.nunique())}
    return ladder, extra, bands


def raw_bands(p: pd.DataFrame) -> pd.DataFrame:
    d = p[(p.hours_next > 0) & (p.year_next <= 2025)].copy()
    d["band"] = pd.cut(d.ss, [-1, 0, 2, 5, 10, np.inf],
                       labels=["None", "1-2", "3-5", "6-10", "More than 10"])
    out = d.groupby("band", observed=True).agg(mine_quarters=("y_next", "size"),
                                               injuries=("y_next", "sum"),
                                               hours=("hours_next", "sum")).reset_index()
    lo, hi = poisson_ci(out.injuries)
    out["rate"] = out.injuries / out.hours * 1e6
    out["lo"], out["hi"] = lo / out.hours * 1e6, hi / out.hours * 1e6
    out["underground_share"] = d.groupby("band", observed=True).apply(
        lambda g: np.average(g.mine_type == "Underground", weights=g.hours_next)).values
    return out


# ---------------------------------------------------------------- part B: the watch list

FEATURES = {
    "hours": "Hours worked this quarter",
    "employees": "Employees this quarter",
    "injuries": "Injuries this quarter",
    "lost_time": "Lost time injuries this quarter",
    "inj_4q": "Injuries in the last 12 months",
    "hours_4q": "Hours worked in the last 12 months",
    "rate_4q": "Injury rate, last 12 months",
    "inj_12q": "Injuries in the last 3 years",
    "rate_12q": "Injury rate, last 3 years",
    "active_12q": "Quarters worked in the last 3 years",
    "ss": "Serious dangers found this quarter",
    "ss_4q": "Serious dangers found, last 12 months",
    "dangers_4q": "All dangers found, last 12 months",
    "insp_hours": "Inspector hours this quarter",
    "insp_hours_4q": "Inspector hours, last 12 months",
    "mine_type_code": "Mine type",
    "qtr_next": "Quarter of the year",
}


def add_model_columns(d: pd.DataFrame, type_rate: pd.Series) -> pd.DataFrame:
    d = d.copy()
    d["mine_type_code"] = d.mine_type.map({"Underground": 0, "Surface": 1, "Facility": 2}).fillna(3)
    # Simple rule: last year's injury rate x this quarter's hours. A mine with no
    # hours last year gets the average rate for its type.
    fallback = d.mine_type.map(type_rate).fillna(type_rate.mean())
    rate = d.rate_4q.fillna(fallback * 1e6)
    d["pred_rule"] = rate / 1e6 * d.hours
    d["lh"] = np.log(d.hours)
    d["l_inj4"], d["l_h4"] = np.log1p(d.inj_4q), np.log1p(d.hours_4q / 1e4)
    d["l_inj12"], d["l_h12"] = np.log1p(d.inj_12q), np.log1p(d.hours_12q / 1e4)
    d["l_ss"], d["l_ss4"] = np.log2(1 + d.ss), np.log2(1 + d.ss_4q)
    d["l_insp"] = np.log2(1 + d.insp_hours)
    return d


GLM_FORMULA = ("y_next ~ lh + l_inj4 + l_h4 + l_inj12 + l_h12 + l_ss + l_ss4 + l_insp"
               " + C(mine_type) + C(qtr_next)")


def fit_glm(train: pd.DataFrame):
    pois = smf.glm(GLM_FORMULA, train, family=sm.families.Poisson()).fit()
    y, mu = train.y_next, pois.mu
    alpha = max(float(((y - mu) ** 2 - y).sum() / (mu ** 2).sum()), 1e-4)
    return smf.glm(GLM_FORMULA, train, family=sm.families.NegativeBinomial(alpha=alpha)).fit()


def fit_lgbm(train: pd.DataFrame) -> lgb.Booster:
    params = {"objective": "poisson", "learning_rate": 0.03, "num_leaves": 15,
              "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambda_l2": 1.0, "seed": SEED, "verbose": -1,
              "deterministic": True, "num_threads": 4}
    cols = list(FEATURES)
    # Pick the number of trees on 2021-22, trained on the years before, then refit on all.
    early, late = train[train.year_next <= TRAIN_LAST - 2], train[train.year_next > TRAIN_LAST - 2]
    probe = lgb.train(params, lgb.Dataset(early[cols], early.y_next, categorical_feature=["mine_type_code"]),
                      num_boost_round=3000,
                      valid_sets=[lgb.Dataset(late[cols], late.y_next, categorical_feature=["mine_type_code"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = probe.best_iteration
    return lgb.train(params, lgb.Dataset(train[cols], train.y_next, categorical_feature=["mine_type_code"]),
                     num_boost_round=rounds)


def ranks(test: pd.DataFrame, col: str) -> pd.Series:
    """Share of mines ranked above each mine in its quarter (0 = top of the list).
    Ties go to the mine with more hours, then to the mine number."""
    order = test.sort_values([col, "hours", "mine_id"], ascending=[False, False, True])
    pos = order.groupby("qi_next").cumcount()
    size = order.groupby("qi_next").mine_id.transform("size")
    return (pos / size).reindex(test.index)


def evaluate(test: pd.DataFrame, cols: dict) -> tuple[pd.DataFrame, dict]:
    rows, curves = [], {}
    for name, col in cols.items():
        r = ranks(test, col)
        top = r < TOP_SHARE
        per_q = test.assign(top=top).groupby("qi_next").apply(
            lambda g: g.y_next[g.top].sum() / g.y_next.sum())
        hit = test.y_next > 0
        big = test.hours >= 20_000
        # Size aside: among mines with 10+ workers, is the top tenth by predicted rate riskier?
        rate_pred = test[col] / test.hours
        rb = ranks(test[big].assign(rp=rate_pred[big]), "rp") < TOP_SHARE
        tb = test[big]
        lift = ((tb.y_next[rb].sum() / tb.hours_next[rb].sum())
                / (tb.y_next.sum() / tb.hours_next.sum()))
        row = {"approach": name,
               "injuries_caught_top10": float(test.y_next[top].sum() / test.y_next.sum()),
               "injured_mines_caught_top10": float((top & hit).sum() / hit.sum()),
               "quarter_min": float(per_q.min()), "quarter_max": float(per_q.max()),
               "rate_lift_top10_mines_over_20k_hours": float(lift)}
        if col != "pred_size":
            row["poisson_deviance"] = float(mean_poisson_deviance(test.y_next, np.clip(test[col], 1e-6, None)))
        rows.append(row)
        share = np.linspace(0, 1, 101)
        curves[name] = [float(test.y_next[r < s].sum() / test.y_next.sum()) for s in share]
        test[f"top_{col}"] = top
        rows[-1]["per_quarter"] = per_q.round(4).tolist()
    return pd.DataFrame(rows), curves


def shap_importance(model: lgb.Booster, test: pd.DataFrame) -> pd.DataFrame:
    sample = test[list(FEATURES)].sample(min(6000, len(test)), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    imp = pd.DataFrame({"feature": list(FEATURES), "mean_abs_shap": np.abs(values).mean(axis=0)})
    # Direction: does a higher value of the feature push the prediction up or down?
    imp["direction"] = [np.sign(np.corrcoef(sample[f].fillna(sample[f].median()), values[:, i])[0, 1])
                        if sample[f].nunique() > 1 else 0 for i, f in enumerate(FEATURES)]
    imp["label"] = imp.feature.map(FEATURES)
    return imp.sort_values("mean_abs_shap", ascending=False)


# ---------------------------------------------------------------- figures

def plot_raw(rb: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.9))
    x = np.arange(len(rb))
    ax.bar(x, rb.rate, width=0.6, color=BLUE, edgecolor="white", linewidth=2)
    ax.errorbar(x, rb.rate, yerr=[rb.rate - rb.lo, rb.hi - rb.rate], fmt="none", ecolor=INK_2,
                elinewidth=1.2, capsize=0)
    for xi, (_, r) in zip(x, rb.iterrows()):
        ax.text(xi, r.hi + 0.6, f"{r.rate:.1f}", ha="center", fontsize=10, color=INK, fontweight="bold")
        ax.text(xi, -3.2, f"{r.mine_quarters:,} mine-quarters\n{r.underground_share:.0%} underground",
                ha="center", va="top", fontsize=8, color=INK_2)
    ax.set_xticks(x, rb.band)
    ax.set_xlabel("Serious dangers inspectors found in a quarter", labelpad=34)
    ax.set_ylabel("Injuries per million hours,\nthe next quarter")
    ax.set_ylim(0, rb.hi.max() * 1.2)
    ax.set_title("Looked at across all mines, more serious dangers came before more injuries", loc="left")
    fig.tight_layout()
    save(fig, "dangers_raw")


def plot_ladder(ladder: pd.DataFrame, bands: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ys = np.arange(len(ladder))[::-1]
    for y, (_, r) in zip(ys, ladder.iterrows()):
        main = "main" in r.step
        color = BLUE
        ax.plot([r.lo, r.hi], [y, y], color=color, lw=3 if main else 2, solid_capstyle="round")
        ax.plot(r.ratio_per_doubling, y, "o", color=color, ms=9 if main else 7)
        ax.text(r.hi + 0.01, y, f"{r.ratio_per_doubling:.2f}", va="center", fontsize=9, color=INK,
                fontweight="bold" if main else "normal")
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_yticks(ys, ladder.step)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Injuries next quarter, × per doubling of serious dangers (95% range)")
    ax.set_title("The link shrinks as each allowance is added", loc="left", fontsize=10.5)

    ax = axes[1]
    ys = np.arange(len(bands))[::-1]
    for y, (_, r) in zip(ys, bands.iterrows()):
        ax.plot([r.lo, r.hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r.ratio_vs_none, y, "o", color=BLUE, ms=7)
        ax.text(r.hi + 0.01, y, f"{r.ratio_vs_none:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_yticks(ys, [f"{b} ({n:,})" for b, n in zip(bands.band, bands.mine_quarters)])
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Injuries next quarter, × a quarter with none (95% range)")
    ax.set_title("Main model: serious dangers found in a quarter", loc="left", fontsize=10.5)
    fig.suptitle("Compared with itself, a mine had only slightly more injuries after quarters with more serious dangers",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "dangers_link")


def plot_capture(curves: dict, scores: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    share = np.linspace(0, 100, 101)
    styles = {"Simple rule": (BLUE, "-"), "Regression": (ORANGE, "-"), "LightGBM": (AQUA, "-"),
              "Biggest mines first": (INK_2, "--")}
    for name, (color, ls) in styles.items():
        cap = scores.set_index("approach").loc[name, "injuries_caught_top10"]
        ax.plot(share, np.array(curves[name]) * 100, color=color, ls=ls, lw=2 if ls == "-" else 1.5,
                label=f"{name}: {cap:.0%} in the top tenth")
    ax.plot([0, 100], [0, 100], color=AXIS, lw=1, label="Picking mines at random")
    ax.axvline(TOP_SHARE * 100, color=MUTED, lw=1)
    ax.text(TOP_SHARE * 100 + 1, 4, "top tenth\nof the list", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, 60), ax.set_ylim(0, 100)
    ax.set_xlabel("Share of mines checked, starting from the top of the list (%)")
    ax.set_ylabel("Share of next quarter's injuries at those mines (%)")
    ax.grid(axis="both")
    ax.set_title("Every list finds most injuries by checking a few mines;\n"
                 "the simple rule does about as well as the models (tested on 2023-2025)", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "watch_list_capture")


def plot_shap(imp: pd.DataFrame) -> None:
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = np.arange(len(top))
    ax.barh(y, top.mean_abs_shap, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    for yi, (_, r) in zip(y, top.iterrows()):
        if r.feature == "mine_type_code":
            arrow = "underground → more injuries"
        else:
            arrow = "higher → more injuries" if r.direction > 0 else "higher → fewer injuries"
        ax.text(r.mean_abs_shap + top.mean_abs_shap.max() * 0.02, yi, arrow, va="center",
                fontsize=8.5, color=INK_2)
    ax.set_yticks(y, top.label)
    ax.set_xlim(0, top.mean_abs_shap.max() * 1.45)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average push on the prediction (SHAP, log scale)")
    ax.set_title("What moves a mine up the LightGBM list: its size and its own injury record",
                 loc="left")
    fig.tight_layout()
    save(fig, "watch_list_drivers")


# ---------------------------------------------------------------- main

def main() -> int:
    style()
    con = connect()
    mq = load(con)
    con.close()
    p = panel(mq)

    print("Part A: the link between serious dangers and next quarter's injuries")
    ladder, extra, bands = link(p)
    rb = raw_bands(p)
    print(rb.round(2).to_string(index=False))

    print("Part B: the watch list")
    hist = p[p.year_next <= TRAIN_LAST]
    type_rate = hist.groupby("mine_type").apply(lambda g: g.injuries.sum() / g.hours.sum())
    usable = p[(p.hours_next > 0)]
    data = add_model_columns(usable, type_rate)
    train = data[(data.year_next <= TRAIN_LAST) & (data.qi >= mq.qi.min() + 3)]
    test = data[data.year_next.between(TEST_FIRST, 2025)].copy()
    print(f"  train rows {len(train):,}, test rows {len(test):,}")

    glm = fit_glm(train)
    test["pred_glm"] = glm.predict(test)
    model = fit_lgbm(train)
    test["pred_lgbm"] = model.predict(test[list(FEATURES)])
    test["pred_size"] = test.hours
    scores, curves = evaluate(test, {"Simple rule": "pred_rule", "Regression": "pred_glm",
                                     "LightGBM": "pred_lgbm", "Biggest mines first": "pred_size"})
    print(scores.drop(columns="per_quarter").round(3).to_string(index=False))
    pq = scores.set_index("approach").per_quarter
    diffs = {}
    for other in ["Regression", "LightGBM"]:
        dq = np.array(pq[other]) - np.array(pq["Simple rule"])
        se = dq.std(ddof=1) / np.sqrt(len(dq))
        diffs[other] = {"mean_diff_vs_rule": float(dq.mean()), "lo": float(dq.mean() - 2.2 * se),
                        "hi": float(dq.mean() + 2.2 * se), "quarters_better": int((dq > 0).sum()),
                        "quarters": len(dq)}
    print("  difference in share caught, per quarter, vs the simple rule:", diffs)
    imp = shap_importance(model, test)
    print(imp[["label", "mean_abs_shap", "direction"]].round(4).to_string(index=False))

    plot_raw(rb)
    plot_ladder(ladder, bands)
    plot_capture(curves, scores)
    plot_shap(imp)

    # The watch list for the quarter after the data ends, from each mine's last quarter.
    last = data_last = add_model_columns(p[p.qi == p.qi.max()], type_rate)
    data_last["pred_glm"] = glm.predict(data_last)
    data_last["pred_lgbm"] = model.predict(data_last[list(FEATURES)])
    data_last["rank_rule"] = data_last.pred_rule.rank(ascending=False, method="first").astype(int)
    data_last["top_tenth"] = data_last.rank_rule <= int(np.ceil(TOP_SHARE * len(data_last)))
    watch = last[["mine_id", "mine_name", "state", "mine_type", "cal_yr", "cal_qtr", "hours", "inj_4q",
                  "rate_4q", "ss_4q", "pred_rule", "pred_glm", "pred_lgbm", "rank_rule", "top_tenth"]]
    watch = watch.sort_values("rank_rule")
    print(watch.head(12).round(2).to_string(index=False))

    save_results("watch_list", {
        "link_steps": ladder.round(4).to_dict(orient="records"),
        "link_bands": bands.round(4).to_dict(orient="records"),
        "link_extra": extra,
        "raw_bands": rb.round(3).to_dict(orient="records"),
        "watch_list_scores": scores.round(4).to_dict(orient="records"),
        "watch_list_vs_simple_rule": diffs,
        "train_rows": len(train), "test_rows": len(test),
        "lightgbm_trees": model.num_trees(),
        "shap": imp.round(4).to_dict(orient="records"),
        "watch_list_from": f"{int(last.cal_yr.iloc[0])} Q{int(last.cal_qtr.iloc[0])}",
        "watch_list_top": watch.head(int(np.ceil(TOP_SHARE * len(watch))))[
            ["mine_name", "state", "mine_type", "inj_4q", "pred_rule"]].round(2).to_dict(orient="records"),
    })
    con = connect(read_only=False)
    con.execute("CREATE OR REPLACE TABLE watch_list AS SELECT * FROM watch ORDER BY rank_rule")
    con.close()
    print(f"  table: watch_list ({len(watch):,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
