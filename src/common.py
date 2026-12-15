"""Shared paths, database access, statistics helpers and chart style for the analysis scripts."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mine_safety.duckdb"
FIG_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"

# Colours from the reference chart palette. Series colours carry identity only;
# CRITICAL is a status colour and only ever means "above the limit".
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # categorical slots 1 to 3
BLUE_LIGHT = "#cde2fb"                                 # blue ramp step 100, for bands
CRITICAL = "#d03b3b"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise SystemExit("No database yet. Run src/load.py and src/clean.py first.")
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def style() -> None:
    """Thin marks, hairline grid, ink-coloured text."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "figure.titlesize": 13, "figure.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: {path.relative_to(ROOT)}")
    return path


def save_results(name: str, results: dict) -> None:
    """Headline numbers for the report, so every figure in it can be traced to a run."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(results, indent=2, default=_plain), encoding="utf-8")
    print(f"  results: {path.relative_to(ROOT)}")


def _plain(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def poisson_ci(count, level: float = 0.95):
    """Exact confidence interval for a Poisson count (works for 0 too)."""
    count = np.asarray(count, dtype=float)
    a = 1 - level
    lower = np.where(count > 0, stats.chi2.ppf(a / 2, 2 * count) / 2, 0.0)
    upper = stats.chi2.ppf(1 - a / 2, 2 * count + 2) / 2
    return lower, upper


def conditional_poisson(d, outcome: str, exposure: str, stratum: str, cluster: str,
                        term: str, reference: str, max_iter: int = 50):
    """Poisson regression with a separate level for every stratum, for one categorical
    term. Returns one row per level of `term` against `reference` (see conditional_poisson_x)."""
    import pandas as pd

    d = d[d[exposure] > 0]
    levels = [lv for lv in pd.unique(d[term]) if lv != reference]
    X = np.column_stack([(d[term] == lv).to_numpy(float) for lv in levels])
    out = conditional_poisson_x(d[outcome], d[exposure], d[stratum], d[cluster], X, levels, max_iter)
    return out.rename(columns={"name": "level"})


def conditional_poisson_x(y, exposure, stratum, cluster, X, names, max_iter: int = 50):
    """Poisson regression with a separate level for every stratum and any columns X.
    The stratum levels are conditioned out, which gives the same answer as one dummy
    per stratum but stays fast with tens of thousands of strata. Errors are clustered.
    Returns a rate ratio, 95% interval and p-value for every column of X."""
    import pandas as pd

    y, T, X = np.asarray(y, float), np.asarray(exposure, float), np.asarray(X, float)
    s_all = pd.factorize(np.asarray(stratum))[0]
    keep = (T > 0) & (np.bincount(s_all, weights=y)[s_all] > 0)   # a stratum with no events says nothing
    y, T, X = y[keep], T[keep], X[keep]
    s_codes = pd.factorize(np.asarray(stratum)[keep])[0]
    c_codes = pd.factorize(np.asarray(cluster)[keep])[0]
    off = np.log(T)
    n_s = np.bincount(s_codes, weights=y)
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ beta + off
        e = np.exp(eta - pd.Series(eta).groupby(s_codes).transform("max").to_numpy())
        pi = e / np.bincount(s_codes, weights=e)[s_codes]
        xbar = np.column_stack([np.bincount(s_codes, weights=pi * X[:, j]) for j in range(X.shape[1])])
        resid = y - n_s[s_codes] * pi
        score = X.T @ resid
        # Information: sum over strata of n_s * (E[x x'] - E[x] E[x]') under pi
        w = n_s[s_codes] * pi
        info = (X * w[:, None]).T @ X - (xbar * n_s[:, None]).T @ xbar
        step = np.linalg.lstsq(info, score, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    # Clustered sandwich: per-cluster sums of each row's score contribution.
    eta = X @ beta + off
    e = np.exp(eta - pd.Series(eta).groupby(s_codes).transform("max").to_numpy())
    pi = e / np.bincount(s_codes, weights=e)[s_codes]
    xbar = np.column_stack([np.bincount(s_codes, weights=pi * X[:, j]) for j in range(X.shape[1])])
    contrib = (X - xbar[s_codes]) * y[:, None]
    u = np.column_stack([np.bincount(c_codes, weights=contrib[:, j]) for j in range(X.shape[1])])
    w = n_s[s_codes] * pi
    info = (X * w[:, None]).T @ X - (xbar * n_s[:, None]).T @ xbar
    inv = np.linalg.pinv(info)
    groups = len(np.unique(c_codes))
    cov = inv @ (u.T @ u) @ inv * groups / (groups - 1)
    se = np.sqrt(np.diag(cov))
    rows = []
    for j, name in enumerate(names):
        z = beta[j] / se[j]
        rows.append({"name": name, "ratio": float(np.exp(beta[j])),
                     "lo": float(np.exp(beta[j] - 1.96 * se[j])), "hi": float(np.exp(beta[j] + 1.96 * se[j])),
                     "p": float(2 * stats.norm.sf(abs(z)))})
    out = pd.DataFrame(rows)
    out.attrs.update(strata=int(len(np.unique(s_codes))), clusters=int(len(np.unique(c_codes))),
                     events=int(y.sum()))
    return out


def ratio_ci(fit, name: str, scale: float = 1.0) -> tuple[float, float, float, float]:
    """Rate ratio, 95% interval and p-value for one coefficient of a log-link model."""
    b, se, p = fit.params[name] * scale, fit.bse[name] * scale, fit.pvalues[name]
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), float(p)
