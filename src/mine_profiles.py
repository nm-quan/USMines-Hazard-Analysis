"""Mine profiles: which mines to look at next, what kind of injury to expect there,
and which problems keep coming back.

Run from the project folder, after watch_list.py:
    python src/mine_profiles.py

1. Check first: does a mine's own mix of injury causes over three years (2022-24)
   predict the causes of its injuries the next year (2025) better than the usual mix
   for its mine type?
2. For the top of the watch list (expected injuries next quarter), one row per mine:
   expected injuries, its injury rate against similar mines, its two most common
   causes of injury in the last three years, and the rule most often broken again.
Saves reports/results/mine_profiles.csv.
"""
from __future__ import annotations

import pandas as pd

from common import RESULTS_DIR, connect, save_results

TOP = 15
CAUSES = {
    "HANDLING OF MATERIALS": "Handling materials", "SLIP OR FALL OF PERSON": "Slips and falls",
    "MACHINERY": "Machinery", "HANDTOOLS (NONPOWERED)": "Hand tools", "POWERED HAULAGE": "Haulage",
    "FALL OF ROOF OR BACK": "Roof falls", "FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL": "Rib falls",
}


def cause(c: str) -> str:
    return CAUSES.get(c, "Other")


def check_cause_mix(acc: pd.DataFrame, types: pd.Series) -> dict:
    """For each 2025 injury: was its cause among its mine's two most common causes in
    2022-24? And among the two most common causes for its mine type?"""
    acc = acc.assign(cause=acc.classification.map(cause), mine_type=acc.mine_id.map(types))
    past, now = acc[acc.cal_yr.between(2022, 2024)], acc[acc.cal_yr == 2025]
    mine_top = past.groupby("mine_id").cause.agg(lambda s: set(s.value_counts().index[:2]))
    mine_n = past.groupby("mine_id").size()
    type_top = past.groupby("mine_type").cause.agg(lambda s: set(s.value_counts().index[:2]))
    now = now[now.mine_id.map(mine_n).fillna(0) >= 10]          # mines with a real history
    hit_mine = [c in mine_top[m] for m, c in zip(now.mine_id, now.cause)]
    hit_type = [c in type_top[t] for t, c in zip(now.mine_type, now.cause)]
    return {"injuries_2025_checked": len(now), "mines": int(now.mine_id.nunique()),
            "share_in_mines_own_top2": float(pd.Series(hit_mine).mean()),
            "share_in_mine_types_top2": float(pd.Series(hit_type).mean())}


def main() -> int:
    con = connect()
    acc = con.sql("SELECT mine_id, cal_yr, classification FROM accidents").df()
    types = con.sql("SELECT mine_id, mine_type FROM mines").df().set_index("mine_id").mine_type
    watch = con.sql(f"SELECT * FROM watch_list ORDER BY rank_rule LIMIT {TOP}").df()
    ratio = con.sql("""
        WITH y AS (SELECT mine_id, mine_type, sum(injuries) inj, sum(hours_worked) h
                   FROM mine_quarter WHERE cal_yr = 2025 GROUP BY 1, 2),
             t AS (SELECT mine_type, sum(inj) / sum(h) AS rate FROM y GROUP BY 1)
        SELECT mine_id, inj / (h * rate) AS vs_similar_mines FROM y JOIN t USING (mine_type)""").df()
    repeats = con.sql("""
        SELECT mine_id, rule_broken, count(*) AS times
        FROM violations WHERE cal_yr = 2025 GROUP BY 1, 2
        QUALIFY row_number() OVER (PARTITION BY mine_id ORDER BY count(*) DESC) = 1""").df()
    con.close()

    check = check_cause_mix(acc, types)
    print(f"2025 injuries at mines with 10+ injuries in 2022-24: {check['injuries_2025_checked']:,}")
    print(f"  cause among the mine's own top two causes:   {check['share_in_mines_own_top2']:.0%}")
    print(f"  cause among its mine type's top two causes:  {check['share_in_mine_types_top2']:.0%}")

    recent = acc[acc.cal_yr.between(2023, 2025)].assign(cause=lambda d: d.classification.map(cause))
    mix = (recent.groupby(["mine_id", "cause"]).size().rename("n").reset_index()
           .assign(share=lambda d: d.n / d.groupby("mine_id").n.transform("sum"))
           .sort_values(["mine_id", "share"], ascending=[True, False]))
    top2 = mix.groupby("mine_id").head(2).groupby("mine_id").apply(
        lambda g: ", ".join(f"{c} {s:.0%}" for c, s in zip(g.cause, g.share)))
    prof = (watch[["rank_rule", "mine_id", "mine_name", "state", "mine_type", "inj_4q", "pred_rule"]]
            .merge(ratio, how="left", on="mine_id")
            .merge(repeats, how="left", on="mine_id")
            .assign(main_injury_causes_2023_25=lambda d: d.mine_id.map(top2)))
    prof = prof.rename(columns={"rank_rule": "rank", "inj_4q": "injuries_2025", "pred_rule": "expected_next_quarter",
                                "rule_broken": "rule_cited_most_2025", "times": "times_cited_2025"})
    pd.set_option("display.width", 250)
    print(prof.drop(columns="mine_id").round(2).to_string(index=False))
    prof.round(3).to_csv(RESULTS_DIR / "mine_profiles.csv", index=False)
    save_results("mine_profiles", {"cause_mix_check": check, "profiles": prof.round(3).to_dict(orient="records")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
