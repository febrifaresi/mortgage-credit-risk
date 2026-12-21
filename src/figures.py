"""Static figures for the README, notebooks and deck (reports/figures)."""
import json

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES, GOLD, REPORTS  # noqa: E402

INK, MUTED, RULE, PAPER = "#1E2B24", "#55615A", "#D5DDD3", "#FFFFFF"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#A3ABA6"
LOSS = "#B3261E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": RULE, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": RULE,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12.5, "axes.titlelocation": "left",
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
pct = matplotlib.ticker.PercentFormatter(1, decimals=0)


def _save(fig, name):
    fig.savefig(FIGURES / name, facecolor=PAPER)
    plt.close(fig)


def vintage_curves():
    v = duckdb.sql(f"SELECT * FROM '{GOLD}/vintage_curves.parquet'").df()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for y, g in v.groupby("vintage"):
        if y >= 2025:
            continue
        hi = {2006: ORANGE, 2007: LOSS, 2017: BLUE}
        col, lw = hi.get(y, GRAY), 2.2 if y in hi else 1.0
        ax.plot(g.age / 12, g.cum_default, color=col, lw=lw, alpha=1 if y in hi else 0.7, zorder=3 if y in hi else 2)
        if y in hi:
            ax.text(g.age.iloc[-1] / 12 + 0.15, g.cum_default.iloc[-1], str(y), color=INK, fontsize=10, va="center",
                    fontweight="bold")
    ax.text(19.6, 0.052, "other vintages\n2005–2024", color=MUTED, fontsize=9, ha="right")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.04))
    ax.yaxis.set_major_formatter(pct)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("years since first payment")
    ax.set_ylabel("cumulative share of loans in default (90+ days)")
    ax.set_xlim(0, 21)
    ax.set_title("Cumulative default by vintage: 2006–2007 loans defaulted three times as often")
    _save(fig, "fig1_vintage_curves.png")


def default_vs_loss():
    o = duckdb.sql(f"""SELECT vintage, avg((default_period IS NOT NULL)::INT) dr, avg((termination='loss')::INT) lr
                      FROM '{GOLD}/loan_outcomes.parquet' WHERE vintage <= 2024 GROUP BY 1 ORDER BY 1""").df()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(o))
    ax.bar(x - 0.2, o.dr, 0.38, color=BLUE, label="ever 90+ days past due")
    ax.bar(x + 0.2, o.lr, 0.38, color=LOSS, label="ended in a loss (short sale, REO, note sale)")
    ax.set_xticks(x, o.vintage.astype(str), rotation=0, fontsize=8.5)
    ax.yaxis.set_major_formatter(pct)
    ax.legend(loc="upper right")
    ax.annotate("COVID forbearance:\n90+ days late, but\nalmost no losses", xy=(x[12], o.dr.iloc[12]), xytext=(x[13] + 0.6, 0.11),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_title("Being 90 days late is not the same as losing money")
    _save(fig, "fig2_default_vs_loss.png")


def pd_performance():
    r = pd.DataFrame(json.loads((REPORTS / "pd_model.json").read_text())["by_snapshot"])
    r["year"] = pd.to_datetime(r.snapshot).dt.year
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.axvspan(2015.5, 2024.5, color="#EEF2EC", lw=0)
    ax.text(2016, 0.33, "out of time", color=MUTED, fontsize=9)
    ax.plot(r.year, r.pd_scorecard_gini, color=BLUE, lw=2, marker="o", ms=4, mec="white", label="WoE scorecard")
    ax.plot(r.year, r.pd_gbm_gini, color=ORANGE, lw=2, marker="o", ms=4, mec="white", label="gradient boosting")
    ax.annotate("Dec 2019:\nCOVID", xy=(2019, r.loc[r.year == 2019, "pd_gbm_gini"].iloc[0]), xytext=(2020.3, 0.42),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_ylim(0.3, 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
    ax.set_title("Rank ordering (Gini) by snapshot", fontsize=11.5)
    ax.legend(loc="lower left")
    ax = axes[1]
    ax.axvspan(2015.5, 2024.5, color="#EEF2EC", lw=0)
    ax.plot(r.year, r.observed_dr, color=INK, lw=2, marker="o", ms=4, mec="white", label="observed")
    ax.plot(r.year, r.pd_scorecard_mean_pd, color=BLUE, lw=2, ls="--", label="scorecard PD")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
    ax.set_title("12-month default rate: observed against predicted", fontsize=11.5)
    ax.legend(loc="upper right")
    fig.suptitle("The PD model ranks loans well out of time, but cannot see a pandemic coming", x=0.01, ha="left",
                 fontweight="bold", fontsize=12.5, y=1.03)
    _save(fig, "fig3_pd_performance.png")


def lgd_bands():
    b = pd.DataFrame(json.loads((REPORTS / "lgd_model.json").read_text())["by_ltv_band"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bands = ["<60", "60-80", "80-100", "100-120", "120+"]
    x = np.arange(len(bands))
    for i, (era, col) in enumerate([("defaults 2005-2011", LOSS), ("defaults 2012-2026", BLUE)]):
        g = b[b.era == era].set_index("ltv_band").reindex(bands)
        ax.bar(x + (i - 0.5) * 0.38, g.lgd_given_default, 0.36, color=col, label=era.replace("defaults", "defaults in"))
        for xi, v in zip(x, g.lgd_given_default):
            ax.text(xi + (i - 0.5) * 0.38, v + 0.006, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"{s} %" for s in bands])
    ax.set_xlabel("mark-to-market LTV at default")
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylabel("loss given default (share of balance)")
    ax.legend(loc="upper left")
    ax.set_title("Loss given default rises with LTV, and was far higher in the crisis")
    _save(fig, "fig4_lgd_by_ltv.png")


def ecl_scenarios():
    e = json.loads((REPORTS / "ecl.json").read_text())
    sc = e["current"]["scenarios"]
    names = ["upside", "base", "downside", "severe"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    vals = [sc[n]["ecl"] / 1e6 for n in names]
    cols = [AQUA, BLUE, YELLOW, LOSS]
    ax.bar(names, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f"${v:,.0f}m\n({sc[names[i]]['coverage']:.2%})", ha="center", fontsize=9, color=INK)
    ax.axhline(e["current"]["weighted_ecl"] / 1e6, color=INK, ls="--", lw=1.2)
    ax.text(-0.45, e["current"]["weighted_ecl"] / 1e6 + 10, f"probability-weighted ${e['current']['weighted_ecl'] / 1e6:,.0f}m",
            ha="left", fontsize=9, color=INK)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("ECL, $ million")
    ax.set_title(f"ECL by scenario, book of {e['current']['date'][:7]} (${e['current']['upb'] / 1e9:,.1f}bn)", fontsize=11.5)
    ax = axes[1]
    st = pd.DataFrame(e["current"]["by_stage"])
    ax.bar(st.stage.astype(str), st.coverage, color=[BLUE, YELLOW, LOSS], width=0.55)
    for i, r in st.iterrows():
        ax.text(i, r.coverage + 0.0015, f"{r.coverage:.2%}\n{r.loans:,.0f} loans", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(3), ["stage 1", "stage 2", "stage 3"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    ax.set_ylim(0, st.coverage.max() * 1.35)
    ax.set_title("Coverage (ECL / balance) by stage", fontsize=11.5)
    _save(fig, "fig5_ecl_scenarios.png")


def backtest():
    e = json.loads((REPORTS / "ecl.json").read_text())
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    labels = ["flat\nmacro", "macro as it\nhappened", "same, with\ncrisis LGD", "realised\nloss"]
    for i, bt in enumerate(e["backtests"]):
        v = [bt["el12"]["flat"], bt["el12"]["as_happened"], bt["el12"]["as_happened_downturn_lgd"], bt["realised"]["eventual_loss"]]
        x = np.arange(4) + i * 5
        ax.bar(x, np.array(v) / 1e6, color=[GRAY, BLUE, ORANGE, INK], width=0.8)
        for xi, vi in zip(x, v):
            ax.text(xi, vi / 1e6 + 4, f"{vi / 1e6:,.0f}", ha="center", fontsize=9, color=INK)
        ax.text(x[0] - 0.4, -70, f"book of December {bt['date'][:4]}\n(next year: unemployment {bt['macro_next_year']['d_unrate']:+.1f} pp, "
                f"house prices {bt['macro_next_year']['hpi_growth']:+.0%})", fontsize=9, color=INK, va="top")
    ax.set_xticks(list(range(4)) + list(range(5, 9)), labels * 2, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("12-month expected loss, $ million")
    ax.set_title("Back-test: expected loss against the losses that actually followed")
    ax.set_ylim(0, None)
    _save(fig, "fig6_backtest.png")


def build():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for f in [vintage_curves, default_vs_loss, pd_performance, lgd_bands, ecl_scenarios, backtest]:
        f()
    print(sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    build()
