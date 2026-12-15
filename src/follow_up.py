"""Which follow-up after an injury stops the same kind of injury happening again?

Run from the project folder, after clean.py:
    python src/follow_up.py

Each roof fall, haulage or machinery injury from 2016 to mid-2025 is paired with
what inspectors did at that mine in the 30 days after it:
    cited the matching hazard (roof control rules after a roof fall, haulage rules
        after a haulage injury, machinery and guarding rules after a machinery one)
    cited a serious (significant and substantial) matching hazard
    issued a stronger order (not fixed in time, unwarrantable failure, imminent danger)
    ran an accident investigation
    ran a roof control technical investigation (roof falls only)
It then counts injuries of the same kind at the mine over the following six months
(days 31 to 210), against the hours worked then.

Injuries at the same mine are compared with each other (a Poisson model with a level
per mine), allowing for the mine's same-kind injuries in the year before, whether the
first injury cost time off work, the year, and inspector hours in the 30 days after.
Errors are clustered by mine. As a check, the same models are run on all other kinds
of injury in the six months: a follow-up that works on the hazard it targets should
cut the matching injuries more than the others.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (AXIS, BLUE, INK, INK_2, conditional_poisson_x, connect, save, save_results,
                    style)

import matplotlib.pyplot as plt  # noqa: E402

FIRST_INDEX, LAST_INDEX = "2016-01-01", "2025-06-04"   # a full year before, six months after
KINDS = {"roof": "Roof and rib falls", "haulage": "Powered haulage", "machinery": "Machinery"}
FOLLOW_UPS = {
    "match_cite": "Cited the matching hazard",
    "match_serious": "Cited a serious matching hazard",
    "order": "Issued a stronger order",
    "accident_visit": "Ran an accident investigation",
    "roof_tech": "Ran a roof control technical investigation",
}

SQL = r"""
CREATE OR REPLACE TEMP TABLE cites AS
SELECT c.mine_id, c.issue_date, c.serious_danger AS serious,
       trim(r.SECTION_OF_ACT_1) IN ('104(b)', '104(d)(1)', '104(d)(2)', '107(a)', '104(e)(1)', '104(e)(2)')
           AS is_order,
       CASE WHEN (s.part = 75 AND s.sec BETWEEN 200 AND 299) OR (s.part = 77 AND s.sec BETWEEN 1000 AND 1099)
                 THEN 'roof'
            WHEN (s.part = 75 AND s.sec BETWEEN 1400 AND 1499) OR (s.part = 77 AND s.sec BETWEEN 1600 AND 1699)
                 THEN 'haulage'
            WHEN (s.part = 75 AND s.sec BETWEEN 1700 AND 1799) OR (s.part = 77 AND s.sec BETWEEN 400 AND 499)
                 THEN 'machinery'
            ELSE 'other' END AS hazard
FROM violations c
JOIN raw_violations r ON trim(r.VIOLATION_NO) = c.violation_no,
LATERAL (SELECT TRY_CAST(regexp_extract(c.rule_broken, '^(\d+)\.', 1) AS INT) AS part,
                TRY_CAST(regexp_extract(c.rule_broken, '^\d+\.(\d+)', 1) AS INT) AS sec) s;

CREATE OR REPLACE TEMP TABLE inj AS
SELECT document_no, mine_id, accident_date AS d, severity,
       CASE WHEN classification IN ('FALL OF ROOF OR BACK', 'FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL') THEN 'roof'
            WHEN classification = 'POWERED HAULAGE' THEN 'haulage'
            WHEN classification = 'MACHINERY' THEN 'machinery' END AS kind
FROM accidents WHERE accident_date IS NOT NULL;

CREATE OR REPLACE TEMP TABLE quarters AS
SELECT mine_id, hours_worked,
       make_date(cal_yr, 3 * cal_qtr - 2, 1) AS qs,
       (make_date(cal_yr, 3 * cal_qtr - 2, 1) + INTERVAL 3 MONTH)::DATE AS qe
FROM mine_quarter;
"""

INDEX_SQL = f"""
SELECT i.document_no, i.mine_id, i.d, i.kind, year(i.d) AS year,
       (i.severity = 'lost time')::INT AS lost_time,
       EXISTS (SELECT 1 FROM cites c WHERE c.mine_id = i.mine_id AND c.hazard = i.kind
               AND c.issue_date BETWEEN i.d AND i.d + 30)::INT AS match_cite,
       EXISTS (SELECT 1 FROM cites c WHERE c.mine_id = i.mine_id AND c.hazard = i.kind AND c.serious
               AND c.issue_date BETWEEN i.d AND i.d + 30)::INT AS match_serious,
       EXISTS (SELECT 1 FROM cites c WHERE c.mine_id = i.mine_id AND c.is_order
               AND c.issue_date BETWEEN i.d AND i.d + 30)::INT AS "order",
       EXISTS (SELECT 1 FROM inspections v WHERE v.mine_id = i.mine_id AND v.activity ILIKE '%accident%'
               AND v.begin_date BETWEEN i.d AND i.d + 30)::INT AS accident_visit,
       EXISTS (SELECT 1 FROM inspections v WHERE v.mine_id = i.mine_id
               AND v.activity = 'Roof Control Technical Investigation'
               AND v.begin_date BETWEEN i.d AND i.d + 30)::INT AS roof_tech,
       coalesce((SELECT sum(v.on_site_hours) FROM inspections v WHERE v.mine_id = i.mine_id
                 AND v.begin_date BETWEEN i.d AND i.d + 30), 0) AS inspector_hours,
       (SELECT count(*) FROM inj j WHERE j.mine_id = i.mine_id AND j.kind = i.kind
        AND j.d >= i.d - 365 AND j.d < i.d) AS prior_same,
       (SELECT count(*) FROM inj j WHERE j.mine_id = i.mine_id AND j.kind = i.kind
        AND j.d >= i.d + 31 AND j.d < i.d + 211) AS repeat_same,
       (SELECT count(*) FROM inj j WHERE j.mine_id = i.mine_id AND j.kind IS DISTINCT FROM i.kind
        AND j.d >= i.d + 31 AND j.d < i.d + 211) AS later_other,
       (SELECT sum(q.hours_worked * date_diff('day', greatest(i.d + 31, q.qs), least(i.d + 211, q.qe))
                   / date_diff('day', q.qs, q.qe))
        FROM quarters q WHERE q.mine_id = i.mine_id AND q.qs < i.d + 211 AND q.qe > i.d + 31) AS hours_after
FROM inj i
WHERE i.kind IS NOT NULL AND i.d BETWEEN DATE '{FIRST_INDEX}' AND DATE '{LAST_INDEX}'
"""


def fit(d: pd.DataFrame, follow_up: str, outcome: str, stratum: pd.Series) -> dict:
    years = sorted(d.year.unique())[1:]
    X = np.column_stack([d[follow_up], np.log1p(d.prior_same), d.lost_time, np.log1p(d.inspector_hours)]
                        + [(d.year == y).astype(float) for y in years])
    names = [follow_up, "prior_same", "lost_time", "inspector_hours"] + [f"y{y}" for y in years]
    res = conditional_poisson_x(d[outcome], d.hours_after, stratum, d.mine_id, X, names)
    r = res.iloc[0]
    return {"ratio": r.ratio, "lo": r.lo, "hi": r.hi, "p": r.p, "strata": res.attrs["strata"],
            "events": res.attrs["events"]}


def raw_rates(d: pd.DataFrame) -> pd.DataFrame:
    """Plain repeat rates, with and without a matching citation, before any allowances."""
    rows = []
    for kind, g in d.groupby("kind"):
        for flag, h in g.groupby("match_cite"):
            rows.append({"kind": kind, "matching_cite": bool(flag), "injuries": len(h),
                         "repeats_per_million_hours": h.repeat_same.sum() / h.hours_after.sum() * 1e6,
                         "share_with_a_repeat": float((h.repeat_same > 0).mean())})
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame) -> None:
    panels = list(KINDS) + ["all"]
    titles = [KINDS[k] for k in KINDS] + ["All three together"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
    fu = [f for f in FOLLOW_UPS]
    for ax, kind, title in zip(axes, panels, titles):
        sub = results[(results.kind == kind) & (results.outcome == "repeat_same")].set_index("follow_up")
        ys = np.arange(len(fu))[::-1]
        for y, f in zip(ys, fu):
            if f not in sub.index:
                ax.text(1.0, y, "not tested", ha="center", va="center", fontsize=8.5, color=INK_2)
                continue
            r = sub.loc[f]
            clear = r.lo > 1 or r.hi < 1
            color = BLUE if clear else "#9ec5f4"
            ax.plot([r.lo, r.hi], [y, y], color=color, lw=2.5, solid_capstyle="round")
            ax.plot(r.ratio, y, "o", color=color, ms=7)
            ax.text(r.hi + 0.03, y, f"{r.ratio:.2f}", va="center", fontsize=8.5,
                    color=INK if clear else INK_2, fontweight="bold" if clear else "normal")
        ax.axvline(1, color=AXIS, lw=1)
        ax.set_title(title, loc="left", fontsize=10.5, pad=10)
        ax.grid(axis="x"), ax.grid(axis="y", visible=False)
        ax.set_xlim(0.5, 1.6)
        ax.set_ylim(-0.6, len(fu) - 0.4)
    axes[0].set_yticks(np.arange(len(fu))[::-1], [FOLLOW_UPS[f] for f in fu], fontsize=9)
    fig.supxlabel("Same-kind injuries in the following 6 months, compared with injuries at the same mine "
                  "without that follow-up (95% range)", fontsize=9.5, color=INK_2)
    fig.suptitle("After a roof fall, roof-control follow-up came before fewer repeat roof falls. "
                 "Other follow-ups showed no clear effect.", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "follow_up")


def main() -> int:
    style()
    con = connect()
    con.execute(SQL)
    d = con.sql(INDEX_SQL).df()
    con.close()
    d = d[d.hours_after > 0].reset_index(drop=True)
    print(f"{len(d):,} index injuries at {d.mine_id.nunique():,} mines")
    print(d.groupby("kind")[list(FOLLOW_UPS)].mean().round(3).to_string())
    raw = raw_rates(d)
    print(raw.round(3).to_string(index=False))

    rows = []
    for kind in list(KINDS) + ["all"]:
        g = d if kind == "all" else d[d.kind == kind]
        stratum = g.mine_id + "|" + g.kind     # pooled: compare like with like within each kind
        for f in FOLLOW_UPS:
            if f == "roof_tech" and kind not in ("roof",):
                continue
            for outcome in ["repeat_same", "later_other"]:
                r = fit(g, f, outcome, stratum)
                rows.append({"kind": kind, "follow_up": f, "outcome": outcome, **r,
                             "injuries": len(g), "share_with_follow_up": float(g[f].mean())})
    res = pd.DataFrame(rows)
    show = res.assign(kind=res.kind.str[:9], follow_up=res.follow_up.map(FOLLOW_UPS))
    print(show[["kind", "follow_up", "outcome", "ratio", "lo", "hi", "p", "share_with_follow_up"]]
          .round(3).to_string(index=False))

    plot(res)
    save_results("follow_up", {
        "index_injuries": len(d), "mines": int(d.mine_id.nunique()),
        "share_with_follow_up": d.groupby("kind")[list(FOLLOW_UPS)].mean().round(4).to_dict(orient="index"),
        "raw_repeat_rates": raw.round(4).to_dict(orient="records"),
        "models": res.round(4).to_dict(orient="records"),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
