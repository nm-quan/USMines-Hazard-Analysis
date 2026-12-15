"""Which fixes won't stick? Predicting which cited problems come back.

Run from the project folder, after clean.py:
    python src/fixes.py

One row is one violation that was fixed by the end of 2024. It "came back" when the
same rule was cited again at the same mine within 365 days after the fix date.
Everything used to predict that is known on the day of the fix: the rule broken,
how serious and how careless the inspector judged it, how fast it was fixed and
whether that was late, the fine, the kind of visit that found it, and the mine's
citation history and size.

Trained on violations issued 2015 to 2021, tested on 2022 to 2024. Three ways of
ranking which fixes to re-check are compared:
    simple rule    the same rule was already cited at this mine in the last year
    rule history   how often this rule came back, across all mines, in the training years
    LightGBM       a machine learning model with every input
SHAP shows what pushes a fix towards "won't stick".

Note: "came back" means the same rule broken again at the same mine. For some rules,
such as coal dust building up, the condition naturally returns; that is part of the
answer, not an error.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (BLUE, INK, INK_2, ORANGE, AQUA, connect, save, save_results, style)

import matplotlib.pyplot as plt  # noqa: E402

SEED, TOP_RULES = 7, 60

SQL = r"""
WITH v AS (
    SELECT c.violation_no, c.mine_id, c.issue_date, c.rule_broken AS rule, c.serious_danger,
           c.cal_yr, c.cal_qtr, c.violator_type, c.proposed_penalty, c.people_affected,
           c.likelihood, c.expected_injury, c.negligence,
           try_strptime(trim(r.TERMINATION_DT), '%m/%d/%Y')::DATE AS fixed_date,
           try_strptime(trim(r.ORIG_TERM_DUE_DT), '%m/%d/%Y')::DATE AS due_date,
           trim(r.SECTION_OF_ACT_1) AS action, trim(r.CIT_ORD_SAFE) AS paper,
           i.activity, m.mine_type
    FROM violations c
    JOIN raw_violations r ON trim(r.VIOLATION_NO) = c.violation_no
    LEFT JOIN inspections i ON i.event_no = c.event_no
    LEFT JOIN mines m ON m.mine_id = c.mine_id
    WHERE c.rule_broken IS NOT NULL
), hist AS (
    SELECT *,
        count(*) OVER (PARTITION BY mine_id, rule ORDER BY issue_date
                       RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING) AS same_rule_last_year,
        count(*) OVER (PARTITION BY mine_id ORDER BY issue_date
                       RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING) AS all_cites_last_year,
        count(*) FILTER (WHERE serious_danger) OVER (PARTITION BY mine_id ORDER BY issue_date
                       RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING) AS serious_cites_last_year
    FROM v
), nxt AS (
    -- the first time the same rule is cited at the same mine after the fix
    SELECT h.violation_no, min(o.issue_date) AS next_same_rule
    FROM hist h JOIN v o ON o.mine_id = h.mine_id AND o.rule = h.rule
                        AND o.issue_date > h.fixed_date AND o.issue_date <= h.fixed_date + 365
    GROUP BY 1
), size AS (
    SELECT mine_id, cal_yr, cal_qtr,
           sum(hours_worked) OVER w AS hours_last_year,
           sum(inspector_hours) OVER w AS inspector_hours_last_year,
           sum(injuries) OVER w AS injuries_last_year
    FROM mine_quarter
    WINDOW w AS (PARTITION BY mine_id ORDER BY cal_yr * 4 + cal_qtr RANGE BETWEEN 3 PRECEDING AND CURRENT ROW)
)
SELECT h.*, (n.next_same_rule IS NOT NULL)::INT AS came_back,
       s.hours_last_year, s.inspector_hours_last_year, s.injuries_last_year
FROM hist h
LEFT JOIN nxt n USING (violation_no)
LEFT JOIN size s USING (mine_id, cal_yr, cal_qtr)
WHERE h.fixed_date IS NOT NULL AND h.fixed_date >= h.issue_date AND h.fixed_date <= DATE '2024-12-31'
"""

FAMILY = [  # (label, part, first section, last section)
    ("Roof and ground", 75, 200, 299), ("Roof and ground", 77, 1000, 1099),
    ("Ventilation and exams", 75, 300, 399),
    ("Coal dust and fire", 75, 400, 499), ("Coal dust and fire", 75, 1100, 1199), ("Coal dust and fire", 77, 1100, 1199),
    ("Electrical", 75, 500, 1099), ("Electrical", 77, 500, 999),
    ("Haulage", 75, 1400, 1499), ("Haulage", 77, 1600, 1699),
    ("Machinery and guarding", 75, 1700, 1799), ("Machinery and guarding", 77, 400, 499),
]
LABELS = {
    "rule_cat": "Which rule was broken", "family": "Kind of hazard", "same_rule_last_year": "Same rule cited here in the last year",
    "all_cites_last_year": "All citations here in the last year", "serious_cites_last_year": "Serious citations here in the last year",
    "days_to_fix": "Days taken to fix", "fixed_late": "Fixed after the deadline", "serious": "Marked serious (S&S)",
    "likelihood_code": "How likely an injury (inspector)", "severity_code": "How bad an injury (inspector)",
    "negligence_code": "How careless (inspector)", "log_penalty": "Proposed fine", "people_affected": "People exposed",
    "is_order": "A stronger order, not a citation", "contractor": "Cited to a contractor", "visit": "Kind of visit",
    "mine_type_code": "Mine type", "log_hours": "Hours worked at the mine, last year",
    "log_inspector_hours": "Inspector hours at the mine, last year", "injuries_last_year": "Injuries at the mine, last year",
}


def family(rule: str) -> str:
    try:
        part, rest = rule.split(".", 1)
        sec = int("".join(ch for ch in rest.split("(")[0].split("-")[0] if ch.isdigit()))
        part = int(part)
    except (ValueError, AttributeError):
        return "Other"
    for label, p, lo, hi in FAMILY:
        if part == p and lo <= sec <= hi:
            return label
    return "Other"


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["family"] = d.rule.map(family)
    train_rules = d[d.issue_date.dt.year <= 2021].rule.value_counts().index[:TOP_RULES]
    d["rule_cat"] = np.where(d.rule.isin(train_rules), d.rule, "other " + d.family)
    d["days_to_fix"] = (d.fixed_date - d.issue_date).dt.days
    d["fixed_late"] = ((d.due_date.notna()) & (d.fixed_date > d.due_date)).astype(int)
    d["serious"] = d.serious_danger.astype(int)
    d["likelihood_code"] = d.likelihood.map({"NoLikelihood": 0, "Unlikely": 1, "Reasonably": 2, "Highly": 3, "Occurred": 4})
    d["severity_code"] = d.expected_injury.map({"NoLostDays": 0, "LostDays": 1, "Permanent": 2, "Fatal": 3})
    d["negligence_code"] = d.negligence.map({"NoNegligence": 0, "LowNegligence": 1, "ModNegligence": 2,
                                             "HighNegligence": 3, "Reckless": 4})
    d["log_penalty"] = np.log1p(d.proposed_penalty)
    d["is_order"] = (d.paper == "Order").astype(int)
    d["contractor"] = (d.violator_type == "Contractor").astype(int)
    d["visit"] = np.select(
        [d.activity == "Regular Safety and Health Inspection", d.activity == "103(i) Spot Inspections",
         d.activity.fillna("").str.contains("complaint", case=False),
         d.activity.fillna("").str.contains("Spot", case=False)],
        ["Full inspection", "Methane spot check", "Complaint", "Other spot check"], "Other visit")
    d["mine_type_code"] = d.mine_type.map({"Underground": 0, "Surface": 1, "Facility": 2})
    d["log_hours"] = np.log1p(d.hours_last_year)
    d["log_inspector_hours"] = np.log1p(d.inspector_hours_last_year)
    for c in ["rule_cat", "family", "visit"]:
        d[c] = d[c].astype("category")
    return d


FEATURES = list(LABELS)
CATEGORICAL = ["rule_cat", "family", "visit"]


def top_share(y, score, share=0.10) -> float:
    cut = np.quantile(score, 1 - share)
    top = score >= cut
    return float(y[top].mean())


def main() -> int:
    style()
    con = connect()
    d = con.sql(SQL).df()
    con.close()
    d["issue_date"], d["fixed_date"] = pd.to_datetime(d.issue_date), pd.to_datetime(d.fixed_date)
    d["due_date"] = pd.to_datetime(d.due_date)
    d = prepare(d)
    print(f"{len(d):,} fixed violations, {d.came_back.mean():.1%} came back within a year")

    train, test = d[d.issue_date.dt.year <= 2021], d[d.issue_date.dt.year >= 2022].copy()
    base = test.came_back.mean()

    # Plain patterns first
    by_rule = (d.groupby("rule").agg(cited=("came_back", "size"), came_back=("came_back", "mean"))
               .query("cited >= 2000").sort_values("came_back", ascending=False))
    by_family = d.groupby("family", observed=True).came_back.agg(["size", "mean"]).sort_values("mean", ascending=False)
    by_speed = d.assign(speed=pd.cut(d.days_to_fix, [-1, 0, 7, 30, 10_000],
                                     labels=["same day", "1-7 days", "8-30 days", "over 30 days"])) \
        .groupby("speed", observed=True).came_back.agg(["size", "mean"])
    by_history = d.assign(h=pd.cut(d.same_rule_last_year, [-1, 0, 2, 9, 10_000],
                                   labels=["never", "1-2 times", "3-9 times", "10+ times"])) \
        .groupby("h", observed=True).came_back.agg(["size", "mean"])
    by_visit = d.groupby("visit", observed=True).came_back.agg(["size", "mean"])
    for name, t in [("rule", by_rule.head(12)), ("family", by_family), ("speed", by_speed),
                    ("same rule cited here in the last year", by_history), ("visit", by_visit)]:
        print(f"\n-- came back, by {name}\n{t.round(3).to_string()}")

    print(f"\nAll fixes, test 2022-24: {len(test):,} fixes, {base:.1%} came back")
    scores_all, imp_all = compare(train, test)

    # The useful question: a problem cited here for the first time in a year. Will it become a repeat?
    first_train, first_test = train[train.same_rule_last_year == 0], test[test.same_rule_last_year == 0].copy()
    first_base = first_test.came_back.mean()
    print(f"\nFirst-time problems, test 2022-24: {len(first_test):,} fixes, {first_base:.1%} came back")
    scores_first, imp_first = compare(first_train, first_test)

    plot_patterns(by_rule, by_speed, by_history, d.came_back.mean())
    plot_model(scores_first, imp_first, first_base)
    save_results("fixes", {
        "first_time_test_rows": len(first_test), "first_time_came_back_share": float(first_base),
        "scores_first_time": scores_first.round(4).to_dict(orient="records"),
        "shap_first_time": imp_first.round(4).to_dict(orient="records"),
        "fixed_violations": len(d), "came_back_share": float(d.came_back.mean()),
        "test_rows": len(test), "test_came_back_share": float(base),
        "by_rule": by_rule.head(20).round(4).reset_index().to_dict(orient="records"),
        "by_family": by_family.round(4).reset_index().to_dict(orient="records"),
        "by_days_to_fix": by_speed.round(4).reset_index().astype({"speed": str}).to_dict(orient="records"),
        "by_same_rule_history": by_history.round(4).reset_index().astype({"h": str}).to_dict(orient="records"),
        "by_visit": by_visit.round(4).reset_index().to_dict(orient="records"),
        "scores_all": scores_all.round(4).to_dict(orient="records"),
        "shap_all": imp_all.round(4).to_dict(orient="records"),
    })
    return 0


def compare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the simple rules and LightGBM on the test fixes; SHAP for LightGBM."""
    test = test.copy()
    test["score_simple"] = test.same_rule_last_year + 0.001 * test.all_cites_last_year
    rule_rate = train.groupby("rule").came_back.mean()
    test["score_rule"] = test.rule.map(rule_rate).fillna(train.came_back.mean())

    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": SEED,
              "verbose": -1, "deterministic": True, "num_threads": 4}
    early, late = train[train.issue_date.dt.year <= 2019], train[train.issue_date.dt.year > 2019]
    probe = lgb.train(params, lgb.Dataset(early[FEATURES], early.came_back, categorical_feature=CATEGORICAL),
                      2000, valid_sets=[lgb.Dataset(late[FEATURES], late.came_back, categorical_feature=CATEGORICAL)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    model = lgb.train(params, lgb.Dataset(train[FEATURES], train.came_back, categorical_feature=CATEGORICAL),
                      probe.best_iteration)
    test["score_lgbm"] = model.predict(test[FEATURES])

    rows = []
    for name, col in [("Same rule cited here last year", "score_simple"),
                      ("How often the rule came back before", "score_rule"), ("LightGBM", "score_lgbm")]:
        rows.append({"approach": name, "auc": roc_auc_score(test.came_back, test[col]),
                     "avg_precision": average_precision_score(test.came_back, test[col]),
                     "came_back_in_top_tenth": top_share(test.came_back.to_numpy(), test[col].to_numpy())})
    scores = pd.DataFrame(rows)
    print(scores.round(3).to_string(index=False))

    sample = test[FEATURES].sample(min(8000, len(test)), random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp["direction"] = [np.sign(np.corrcoef(pd.to_numeric(sample[f], errors="coerce").fillna(0), sv[:, i])[0, 1])
                        if f not in CATEGORICAL and sample[f].nunique() > 1 else 0 for i, f in enumerate(FEATURES)]
    imp["label"] = imp.feature.map(LABELS)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    print(imp.head(12).round(4).to_string(index=False))
    return scores, imp


RULE_NAMES = {
    "75.400": "Coal dust and loose coal left to build up", "75.370(a)(1)": "Ventilation plan not followed",
    "75.202(a)": "Roof or ribs not supported", "75.503": "Face electrical equipment not kept spark-proof",
    "75.1403": "Haulage safety rule for this mine broken", "75.512": "Electrical equipment not examined",
    "75.220(a)(1)": "Roof control plan not followed", "77.1606(c)": "Surface vehicle defects not fixed before use",
    "75.403": "Not enough stone dust", "75.517": "Power cables not protected",
    "75.1731(a)": "Damaged conveyor rollers", "75.1731(b)": "Conveyor belt rubbing the structure",
    "75.342(a)(4)": "Methane monitor not maintained", "77.1104": "Combustibles left to build up (surface)",
    "77.404(a)": "Surface machinery not kept safe", "75.1725(a)": "Machinery not kept safe",
    "75.360(b)(3)": "Pre-shift exam missed a hazard", "75.364(b)(2)": "Weekly exam missed a hazard",
    "75.1722(a)": "Moving machine parts not guarded", "77.400(a)": "Moving machine parts not guarded (surface)",
    "75.380(d)(7)(iv)": "Escapeway problem", "75.333(h)": "Ventilation controls not maintained",
    "75.604(b)": "Trailing cable splice not right", "75.360(a)(1)": "Pre-shift exam not done properly",
    "75.1100-3": "Fire equipment not maintained", "77.1605(b)": "Vehicle brakes not adequate",
    "77.205(a)": "Travelway not kept safe (surface)", "75.364(a)(1)": "Weekly exam not done properly",
}


def plot_patterns(by_rule: pd.DataFrame, by_speed: pd.DataFrame, by_history: pd.DataFrame, overall: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axes[0]
    r = by_rule.head(12).iloc[::-1]
    y = np.arange(len(r))
    ax.barh(y, r.came_back * 100, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, r.came_back * 100):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{RULE_NAMES.get(k, k)} ({k})" for k in r.index], fontsize=8.5)
    ax.axvline(overall * 100, color=INK_2, lw=1)
    ax.text(overall * 100 + 1, len(r) - 0.4, f"all fixes: {overall:.0%}", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, 100)
    ax.set_title("Rules most likely to be broken again\n(rules cited 2,000+ times)", loc="left", fontsize=10.5)
    for ax, t, title in [(axes[1], by_speed, "By days taken to fix"),
                         (axes[2], by_history, "By times the same rule was\ncited here in the year before")]:
        x = np.arange(len(t))
        ax.bar(x, t["mean"] * 100, color=BLUE, width=0.6, edgecolor="white", linewidth=2)
        for xi, v in zip(x, t["mean"] * 100):
            ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [str(i).replace(" ", "\n", 1) for i in t.index], fontsize=8.5)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[1].set_ylabel("Share cited again at the same mine within a year of the fix (%)")
    fig.suptitle("Which fixes didn't stick: the same rule broken again at the same mine within a year",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fixes_came_back")


def plot_model(scores: pd.DataFrame, imp: pd.DataFrame, base: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    y = np.arange(len(scores))[::-1]
    ax.barh(y, scores.came_back_in_top_tenth * 100, color=[BLUE, ORANGE, AQUA], height=0.55,
            edgecolor="white", linewidth=2)
    for yi, v in zip(y, scores.came_back_in_top_tenth * 100):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, scores.approach, fontsize=9)
    ax.axvline(base * 100, color=INK_2, lw=1)
    ax.text(base * 100 + 1, len(scores) - 0.45, f"all fixes: {base:.0%}", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, 100)
    ax.set_title("Share that came back among the top tenth flagged\n(first-time problems, fixed 2022-2024)",
                 loc="left", fontsize=10.5)
    ax = axes[1]
    top = imp.head(10).iloc[::-1]
    yy = np.arange(len(top))
    ax.barh(yy, top.mean_abs_shap, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(yy, top.label, fontsize=9)
    ax.set_xlabel("Average push on the prediction (SHAP)")
    ax.set_title("What the model uses most", loc="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fixes_model")


if __name__ == "__main__":
    raise SystemExit(main())
