"""Report charts in IEEE style, drawn from the saved results.

Run from the project folder, after the analysis scripts and export.py:
    python src/charts.py

No titles (the caption carries the message), serif font, greyscale, short axis labels,
95% ranges as error bars. Saved to reports/charts/ at single-column width.
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

from common import RESULTS_DIR, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports" / "charts"
BLACK, GREY, LIGHT = "black", "0.6", "0.85"
W, H = 3.5, 2.2   # IEEE single column, inches


def r(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1, "lines.markersize": 3.5, "legend.frameon": True,
        "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  chart: reports/charts/{name}.png")


def pct(x):
    return (np.asarray(x, dtype=float) - 1) * 100


def bars(labels, values, ylabel, name, lo=None, hi=None, dark=None, size=(W, H), ref=None, rotate=0):
    """Vertical bars; dark bars mark the clear results, error bars show 95% ranges."""
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(labels))
    colors = [BLACK if d else GREY for d in (dark if dark is not None else [False] * len(labels))]
    err = None if lo is None else [np.asarray(values) - np.asarray(lo), np.asarray(hi) - np.asarray(values)]
    ax.bar(x, values, width=0.6, color=colors, edgecolor="black", linewidth=0.5,
           yerr=err, capsize=2, error_kw={"elinewidth": 0.6, "capthick": 0.6})
    if ref is not None:
        ax.axhline(ref, color="black", linewidth=0.6)
    ax.set_xticks(x, labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    save(fig, name)


# ------------------------------------------------------------------------------- Part 1
def injury_rates() -> None:
    d = pd.DataFrame(r("severity")["rates_by_year"])
    fig, ax = plt.subplots(figsize=(W, H))
    ax.plot(d.year, d.lost_time_injuries_rate, "-o", color=BLACK, label="Lost time")
    ax.plot(d.year, d.minor_injuries_rate, "--s", color=BLACK, markerfacecolor="white", label="Minor")
    ax.set_ylim(0, 12)
    ax.set_xticks(range(2015, 2026, 2))
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Injuries per $10^6$ h")
    ax.legend(loc="center right")
    save(fig, "injury_rates")


def what_kills() -> None:
    inj = pd.read_csv(ROOT / "data" / "powerbi" / "csv" / "injuries.csv", usecols=["energy", "severity_tier"])
    group = inj.energy.str.split(" ").str[0]
    deaths = inj.severity_tier.eq("Death")
    groups = ["Low", "High"]
    share_inj = [(group == g).mean() * 100 for g in groups]
    share_dead = [(deaths & (group == g)).sum() / deaths.sum() * 100 for g in groups]
    fig, ax = plt.subplots(figsize=(W, H))
    x = np.arange(2)
    ax.bar(x - 0.18, share_inj, 0.36, color="white", edgecolor="black", linewidth=0.5, label="Injuries")
    ax.bar(x + 0.18, share_dead, 0.36, color=BLACK, edgecolor="black", linewidth=0.5, label="Deaths")
    ax.set_xticks(x, ["Low-energy causes", "High-energy causes"])
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left")
    save(fig, "what_kills")


def hand_check() -> None:
    hc = pd.read_csv(RESULTS_DIR / "hand_check.csv")
    order = ["could have killed", "could have caused permanent harm", "unlikely to be serious"]
    counts = hc.groupby(["sample", "first_read"]).size().unstack(fill_value=0)[order]
    counts = counts.loc[["model's top 50", "random 50"]]
    fig, ax = plt.subplots(figsize=(W, H))
    bottom = np.zeros(2)
    for cat, color, label in zip(order, [BLACK, GREY, "white"], ["Could kill", "Permanent harm", "Not serious"]):
        ax.bar([0, 1], counts[cat], 0.5, bottom=bottom, color=color, edgecolor="black", linewidth=0.5, label=label)
        bottom += counts[cat].to_numpy()
    ax.set_xticks([0, 1], ["Model top 50", "Random 50"])
    ax.set_ylabel("Reports")
    ax.set_ylim(0, 50)
    ax.set_xlim(-0.6, 2.4)
    ax.legend(loc="upper right")
    save(fig, "hand_check")


def bad_quarters() -> None:
    lim = r("limits")
    rows = [g for p in ["quarters", "years"] for g in lim[p]["what_happened_next"] if g["group"] != "All periods"]
    bars(["Qtr,\nwithin", "Qtr,\nabove", "12 mo,\nwithin", "12 mo,\nabove"], [g["ratio_next_year"] for g in rows],
         "Next-year rate / normal", "bad_quarters", lo=[g["ratio_next_year_lo"] for g in rows],
         hi=[g["ratio_next_year_hi"] for g in rows], dark=[False, False, False, True], ref=1)


def dangers_link() -> None:
    s = r("watch_list")["link_steps"]
    bars(["M1", "M2", "M3", "M4", "M5", "M6"], pct([x["ratio_per_doubling"] for x in s]),
         "Change per doubling (%)", "dangers_link", lo=pct([x["lo"] for x in s]), hi=pct([x["hi"] for x in s]),
         dark=[False, False, False, True, False, False], ref=0)


def warning_signs() -> None:
    ws = r("warning_signs")
    g = pd.DataFrame(ws["forecast_groups_dropped"])
    short = {"Own injury record": "Injury rec.", "Size and operations": "Size", "Time of year": "Season",
             "Mine and conditions": "Conditions", "Accidents with no injury": "No-inj. acc.",
             "Inspection effort": "Insp. effort", "What inspectors found": "Insp. finds"}
    bars(list(g.family.map(short)), list(g.share_of_edge_lost.clip(lower=0) * 100), "Accuracy lost (%)",
         "forecast_groups", dark=list(g.family == "Own injury record"), rotate=30)

    s = pd.DataFrame(ws["same_mine"]).sort_values("ratio", ascending=False)
    short = {"Visit after a complaint": "Complaint", "Accident with no injury": "No-inj. acc.",
             "Roof or rib fall with no injury": "Roof fall", "High negligence or reckless finding": "Negligence",
             "Tons of coal per hour worked": "Tons/h", "Serious (S&S) dangers": "S&S", "Repeat breaches of the same rule":
             "Repeat", "Stronger order (not fixed, unwarrantable, imminent danger)": "Order",
             "Dangers that could be fatal or permanent": "Fatal-type", "Workforce up 25% or more on a year ago":
             "Staff +25%"}
    bars(list(s.sign.map(short)), pct(s.ratio), "Change in injuries (%)", "warning_signs", lo=pct(s.lo),
         hi=pct(s.hi), dark=list((s.lo > 1) | (s.hi < 1)), size=(W, 2.4), ref=0, rotate=40)


def watch_list() -> None:
    sc = pd.DataFrame(r("watch_list")["watch_list_scores"])
    bars(["Simple rule", "NB regr.", "LightGBM", "Size only"], list(sc.injuries_caught_top10 * 100),
         "Injuries in top 10% (%)", "watch_list", dark=list(sc.approach == "Simple rule"))


# ------------------------------------------------------------------------------- Part 2
def visit_finds() -> None:
    v = pd.DataFrame(r("visits")["visit_yield"]).set_index("kind")
    order = ["After a written complaint", "After a spoken complaint", "Other spot check", "Methane spot check",
             "Full inspection"]
    bars(["Written\ncompl.", "Spoken\ncompl.", "Spot", "Methane", "Full"], list(v.loc[order, "serious_per_10_hours"]),
         "S&S hazards per 10 h", "visit_finds", dark=[True, True, False, False, False])


def before_after() -> None:
    ck = r("visits")
    weeks = {"9-12 weeks before": -10.5, "5-8 weeks before": -6.5, "1-4 weeks before": -2.5,
             "During the inspection": 0, "1-4 weeks after": 2.5, "5-8 weeks after": 6.5, "9-12 weeks after": 10.5}
    fig, ax = plt.subplots(figsize=(W, H))
    for study, fmt, label in [("complaints", "-o", "Complaint visit"), ("full_inspections", "--s", "Full inspection")]:
        pts = [(-10.5, 1.0, 1.0, 1.0)] + [(weeks[w["level"]], w["ratio"], w["lo"], w["hi"]) for w in ck[study]["windows"]]
        x, y, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(x + (0.3 if study == "complaints" else -0.3), y, yerr=[y - lo, hi - y], fmt=fmt, color=BLACK,
                    capsize=2, elinewidth=0.6, markerfacecolor=BLACK if study == "complaints" else "white", label=label)
    ax.axhline(1, color="black", linewidth=0.6)
    ax.axvline(0, color=GREY, linewidth=0.6, linestyle=":")
    ax.set_xlabel("Weeks from visit")
    ax.set_ylabel("Rate ratio")
    ax.legend(loc="lower left")
    save(fig, "before_after")


def matching_hazards() -> None:
    m = pd.DataFrame(r("visits")["matching_hazards"])
    m = m[m.matched]
    short = {"v_roof": "Roof", "v_haul": "Haulage", "v_mach": "Machinery", "v_fire": "Dust/fire", "v_vent": "Vent."}
    bars(list(m.hazard.map(short)), pct(m.ratio), "Change per doubling (%)", "matching_hazards", lo=pct(m.lo),
         hi=pct(m.hi), ref=0)


def follow_up() -> None:
    m = pd.DataFrame(r("follow_up")["models"])
    m = m[(m.kind == "roof") & (m.outcome == "repeat_same")].sort_values("ratio")
    short = {"match_cite": "Citation", "roof_tech": "Tech. inv.", "accident_visit": "Acc. inv.",
             "order": "Order", "match_serious": "S&S cit."}
    bars(list(m.follow_up.map(short)), pct(m.ratio), "Change in repeats (%)", "follow_up", lo=pct(m.lo),
         hi=pct(m.hi), dark=list(m.hi < 1), ref=0)


def fixes_history() -> None:
    h = pd.DataFrame(r("fixes")["by_same_rule_history"])
    bars(["0", "1-2", "3-9", "10+"], list(h["mean"] * 100), "Recurred within 1 yr (%)", "fixes_history")
    plt.close("all")


def main() -> int:
    style()
    for chart in [injury_rates, what_kills, hand_check, bad_quarters, dangers_link, warning_signs, watch_list,
                  visit_finds, before_after, matching_hazards, follow_up, fixes_history]:
        chart()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
