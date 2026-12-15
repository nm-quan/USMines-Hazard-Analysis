"""What the written injury reports say: a cause classifier and a serious-potential model.

Run from the project folder, after clean.py:
    python src/text_models.py

Two text models, both trained on 2015 to 2022 and tested on 2023 to 2025:

1. Cause classifier: reads a report and picks MSHA's cause category (for
   example HANDLING OF MATERIALS). Words and letter groups (TF-IDF) feed a
   logistic regression. Categories with under 30 training reports are merged
   into OTHER.
2. Serious potential: learns how reports of deaths and permanent disabilities
   read, then scores every minor injury. A minor injury whose report reads like
   a serious one is the closest this data gets to a serious injury or
   fatality (SIF) potential event. Outcome words such as "amputated" or "fatal" are
   removed first, so the model has to judge from what happened, not how it ended.

The 50 highest-scoring minor injuries from 2023 to 2025 are saved for a check
by hand: reports/results/flagged_reports.csv.
Writes the table flagged_reports to the database for the dashboard.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             f1_score, roc_auc_score)
from sklearn.pipeline import FeatureUnion, make_pipeline

from common import (BLUE, INK, ORANGE, RESULTS_DIR, connect, save, save_results, style)

import matplotlib.pyplot as plt  # noqa: E402

TRAIN_LAST, TEST_FIRST = 2022, 2023
MIN_TRAIN = 30
TOP_N = 50
SEED = 7

# Words that give away how an injury ended rather than what happened.
OUTCOME_WORDS = re.compile(
    r"\b(fatal\w*|died|dies|death|deceased|killed|pronounced|coroner|autops\w*|amput\w*|"
    r"permanent\w*|disab\w*|surg\w*|enucleat\w*|life ?flight|air ?lift\w*|airlift\w*|helicopter)\b",
    re.IGNORECASE)

# MSHA cause categories where a lot of energy is released: the kind of event that kills.
HIGH_ENERGY = {"FALL OF ROOF OR BACK", "FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL", "POWERED HAULAGE",
               "MACHINERY", "ELECTRICAL", "EXPLODING VESSELS UNDER PRESSURE",
               "FALLING/SLIDING/ROLLING MATERIALS", "HOISTING", "IGNITION OR EXPLOSION OF GAS OR DUST",
               "EXPLOSIVES AND BREAKING AGENTS", "INUNDATION", "FIRE"}


def load(con) -> pd.DataFrame:
    return con.sql("""
        SELECT a.document_no, a.mine_id, m.mine_name, a.accident_date, a.cal_yr, a.degree_cd,
               a.degree, a.severity, a.serious, a.classification, a.accident_type,
               a.nature_of_injury, a.days_lost, a.narrative
        FROM accidents a LEFT JOIN mines m USING (mine_id)
        WHERE coalesce(a.narrative, '') <> ''
    """).df()


def text_features() -> FeatureUnion:
    """Whole words and pairs of words, plus groups of 3 to 5 letters, which cope
    with the abbreviations and typos in the reports (EE, emp, rt, lft)."""
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                    sublinear_tf=True, max_features=60000)),
    ])


def cause_classifier(acc: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train = acc[acc.cal_yr <= TRAIN_LAST]
    counts = train.classification.value_counts()
    keep = set(counts[counts >= MIN_TRAIN].index)
    acc = acc.assign(cause=acc.classification.where(acc.classification.isin(keep), "OTHER"))
    train, test = acc[acc.cal_yr <= TRAIN_LAST], acc[acc.cal_yr >= TEST_FIRST]

    # Choose the regularisation on 2021-22, training on the years before.
    early, late = train[train.cal_yr <= TRAIN_LAST - 2], train[train.cal_yr > TRAIN_LAST - 2]
    best_c, best_f1 = None, -1
    for c in [3, 10, 30, 100]:
        m = make_pipeline(text_features(), LogisticRegression(C=c, max_iter=3000))
        m.fit(early.narrative, early.cause)
        f1 = f1_score(late.cause, m.predict(late.narrative), average="macro")
        print(f"  cause classifier C={c}: macro F1 on 2021-22 = {f1:.3f}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    model = make_pipeline(text_features(), LogisticRegression(C=best_c, max_iter=3000))
    model.fit(train.narrative, train.cause)
    pred = model.predict(test.narrative)

    report = classification_report(test.cause, pred, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([
        {"cause": k, "f1": v["f1-score"], "precision": v["precision"], "recall": v["recall"],
         "test_reports": int(v["support"])}
        for k, v in report.items() if k not in ("accuracy", "macro avg", "weighted avg")
    ]).sort_values("test_reports", ascending=False)
    majority = train.cause.value_counts().index[0]
    summary = {
        "C": best_c, "classes": len(per_class), "train_reports": len(train), "test_reports": len(test),
        "accuracy": accuracy_score(test.cause, pred),
        "macro_f1": f1_score(test.cause, pred, average="macro"),
        "weighted_f1": f1_score(test.cause, pred, average="weighted"),
        "majority_class": majority,
        "majority_class_accuracy": float((test.cause == majority).mean()),
    }
    confused = (pd.DataFrame({"true": test.cause, "pred": pred}).query("true != pred")
                .value_counts().head(8).reset_index(name="reports"))
    summary["most_confused"] = confused.to_dict(orient="records")
    print(f"  accuracy {summary['accuracy']:.3f} (always guessing {majority}: "
          f"{summary['majority_class_accuracy']:.3f}), macro F1 {summary['macro_f1']:.3f}")
    return per_class, summary


def serious_potential(acc: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    acc = acc.assign(text=acc.narrative.str.replace(OUTCOME_WORDS, " ", regex=True))
    train, test = acc[acc.cal_yr <= TRAIN_LAST], acc[acc.cal_yr >= TEST_FIRST]
    early, late = train[train.cal_yr <= TRAIN_LAST - 2], train[train.cal_yr > TRAIN_LAST - 2]
    best_c, best_ap = None, -1
    for c in [0.3, 1, 3, 10]:
        m = make_pipeline(text_features(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))
        m.fit(early.text, early.serious)
        ap = average_precision_score(late.serious, m.predict_proba(late.text)[:, 1])
        print(f"  serious potential C={c}: average precision on 2021-22 = {ap:.3f}")
        if ap > best_ap:
            best_c, best_ap = c, ap
    model = make_pipeline(text_features(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000))
    model.fit(train.text, train.serious)
    acc["serious_potential"] = model.predict_proba(acc.text)[:, 1]
    test = acc[acc.cal_yr >= TEST_FIRST]
    summary = {
        "C": best_c, "train_serious": int(train.serious.sum()), "test_serious": int(test.serious.sum()),
        "test_auc": roc_auc_score(test.serious, test.serious_potential),
        "test_average_precision": average_precision_score(test.serious, test.serious_potential),
        "test_base_rate": float(test.serious.mean()),
    }
    # How well does the score rank the real serious injuries among all 2023-25 injuries?
    top_share = test.serious_potential.rank(ascending=False, pct=True)
    summary["serious_in_top_5pct"] = float(test.serious[top_share <= 0.05].sum() / test.serious.sum())
    print(f"  serious potential: AUC {summary['test_auc']:.3f}, top 5% of reports hold "
          f"{summary['serious_in_top_5pct']:.0%} of the serious injuries")
    return acc, summary


def flagged(acc: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    minor = acc[(acc.severity == "minor") & (acc.cal_yr >= TEST_FIRST)]
    top = minor.nlargest(TOP_N, "serious_potential")
    out = {
        "minor_injuries_2023_2025": len(minor),
        "top_n": TOP_N,
        "high_energy_share_top": float(top.classification.isin(HIGH_ENERGY).mean()),
        "high_energy_share_all_minor": float(minor.classification.isin(HIGH_ENERGY).mean()),
        "top_causes": top.classification.value_counts().to_dict(),
        "score_cutoff_top_n": float(top.serious_potential.min()),
    }
    out["minor_at_or_above_cutoff_all_years"] = int(
        ((acc.severity == "minor") & (acc.serious_potential >= out["score_cutoff_top_n"])).sum())
    cause_share = pd.DataFrame({
        "flagged": top.classification.value_counts(normalize=True),
        "all_minor": minor.classification.value_counts(normalize=True),
    }).fillna(0).sort_values("flagged", ascending=False)
    return top, out, cause_share


def plot_causes(per_class: pd.DataFrame, s: dict) -> None:
    d = per_class.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(d))
    ax.barh(y, d.f1 * 100, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(r.f1 * 100 + 1, yi, f"{r.f1:.0%}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{c.title()} ({n:,})" for c, n in zip(d.cause, d.test_reports)], fontsize=9)
    ax.set_xlim(0, 105)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("How well the classifier matches MSHA's cause (F1 score, %). "
                  "In brackets: test reports, 2023-2025")
    ax.set_title(f"The classifier picked MSHA's cause for {s['accuracy']:.0%} of 2023-2025 reports\n"
                 f"(always guessing the most common cause: {s['majority_class_accuracy']:.0%})", loc="left")
    fig.tight_layout()
    save(fig, "cause_classifier")


def plot_flagged_causes(cause_share: pd.DataFrame, n: int) -> None:
    d = cause_share.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(d))
    ax.barh(y + 0.19, d.flagged * 100, height=0.36, color=ORANGE, edgecolor="white", linewidth=1.5,
            label=f"The {n} minor injuries that read most like serious ones")
    ax.barh(y - 0.19, d.all_minor * 100, height=0.36, color=BLUE, edgecolor="white", linewidth=1.5,
            label="All minor injuries, 2023-2025")
    for yi, v in zip(y, d.flagged * 100):
        ax.text(v + 0.8, yi + 0.19, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [c.title() for c in d.index], fontsize=9)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of reports (%)")
    haul = cause_share.loc["POWERED HAULAGE"] * 100
    ax.set_title(f"Powered haulage makes up {haul.flagged:.0f}% of the flagged reports, "
                 f"against {haul.all_minor:.0f}% of all minor injuries", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "flagged_causes")


def plot_hand_check() -> dict | None:
    """The first-read hand check (reports/results/hand_check.csv), if it has been done."""
    path = RESULTS_DIR / "hand_check.csv"
    if not path.exists():
        return None
    hc = pd.read_csv(path)
    order = ["could have killed", "could have caused permanent harm", "unlikely to be serious"]
    colors = ["#104281", "#3987e5", "#e1e0d9"]   # ordinal blue steps 650 and 400, then neutral
    counts = hc.groupby(["sample", "first_read"]).size().unstack(fill_value=0)[order]
    counts = counts.loc[["random 50", "model's top 50"]]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for i, (sample, row) in enumerate(counts.iterrows()):
        left = 0
        for cat, color in zip(order, colors):
            n = row[cat]
            ax.barh(i, n, left=left, color=color, height=0.55, edgecolor="white", linewidth=2,
                    label=cat.capitalize() if i == 0 else None)
            if n >= 3:
                ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=10,
                        color="white" if color != colors[-1] else INK, fontweight="bold")
            left += n
    labels = {"random 50": "50 minor injuries\npicked at random",
              "model's top 50": "The 50 the model\nranked highest"}
    ax.set_yticks(range(len(counts)), [labels[s] for s in counts.index])
    ax.set_xlim(0, 50)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Minor injury reports, 2023-2025, read by hand")
    flagged = counts.loc["model's top 50", order[:2]].sum()
    random_ = counts.loc["random 50", order[:2]].sum()
    ax.set_title(f"Reports the model flagged had serious potential {flagged} times in 50, "
                 f"against {random_} for reports picked at random", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=9)
    fig.tight_layout()
    save(fig, "hand_check_chart")
    return {"flagged_serious_potential": int(flagged), "random_serious_potential": int(random_)}


def main() -> int:
    style()
    con = connect()
    acc = load(con)
    con.close()
    print(f"{len(acc):,} reports with a narrative")

    print("Cause classifier")
    per_class, cause_summary = cause_classifier(acc)
    print(per_class.round(3).to_string(index=False))
    print("Serious potential")
    acc, sp_summary = serious_potential(acc)
    top, flag_summary, cause_share = flagged(acc)
    print(flag_summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["document_no", "accident_date", "mine_name", "degree", "classification", "nature_of_injury",
            "days_lost", "serious_potential", "narrative"]
    top[cols].round(4).to_csv(RESULTS_DIR / "flagged_reports.csv", index=False)
    print(f"  saved {len(top)} flagged reports to reports/results/flagged_reports.csv")

    plot_causes(per_class, cause_summary)
    plot_flagged_causes(cause_share, TOP_N)
    hand = plot_hand_check()
    save_results("text_models", {
        "cause_classifier": cause_summary,
        "cause_classifier_by_cause": per_class.round(4).to_dict(orient="records"),
        "serious_potential": sp_summary, "flagged": flag_summary,
        "flagged_cause_share": cause_share.round(4).to_dict(orient="index"),
        "hand_check": hand,
    })

    scores = acc[acc.severity == "minor"][["document_no", "mine_id", "mine_name", "accident_date", "cal_yr",
                                           "degree", "classification", "serious_potential", "narrative"]]
    scores = scores.assign(test_years=scores.cal_yr >= TEST_FIRST,
                           in_top_50=scores.document_no.isin(top.document_no))  # noqa: F841
    con = connect(read_only=False)
    con.execute("CREATE OR REPLACE TABLE flagged_reports AS "
                "SELECT * FROM scores ORDER BY serious_potential DESC")
    con.close()
    print(f"  table: flagged_reports ({len(scores):,} minor injuries with a score)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
