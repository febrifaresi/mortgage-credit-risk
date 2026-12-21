"""Build and execute the three walkthrough notebooks.

The notebooks read the local gold layer and the reports, so run the pipeline
first. Every output they print is an aggregate: no loan-level rows, because the
Freddie Mac data may not be redistributed.
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent

SETUP = """\
import json, sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
GOLD, REP = ROOT / "data" / "gold", ROOT / "reports"
BLUE, ORANGE, AQUA, YELLOW, RED, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#B3261E", "#1E2B24"
plt.rcParams.update({"figure.figsize": (9, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "font.size": 10})
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
q = lambda sql: duckdb.sql(sql.replace("GOLD/", str(GOLD) + "/")).df()
"""


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


NB = {}

NB["01_data_and_vintages.ipynb"] = [
    md("""# 01 · Data and vintage performance

**Question:** how did Freddie Mac mortgages from each origination year behave, and how different were the crisis vintages from the ones that came after?

Data: the Freddie Mac Single-Family Loan-Level Dataset, release R48, the 50,000-loan sample for every vintage 2005-2026 (25,000 for 2026), performance to June 2026. The raw files stay on the analyst's machine; this notebook prints aggregates only.

Default definition used throughout: **90+ days past due**, or REO acquired, or a short sale, third-party sale, REO disposition or note sale (zero-balance codes 02, 03, 09, 15)."""),
    code(SETUP),
    md("## 1. Size of the data"),
    code("""print(json.dumps(json.loads((GOLD / "_outcomes_summary.json").read_text()), indent=1))
q('''select count(*) loans, sum(months_observed) loan_months, count(default_period) defaults,
            sum(cured::int) cured, sum((termination='loss')::int) loss_terminations
     from 'GOLD/loan_outcomes.parquet' ''')"""),
    md("## 2. The vintage ledger\nAverages at origination and lifetime outcomes per origination year."),
    code("""v = q('''select vintage, count(*) loans, avg(fico) fico, avg(ltv) ltv, avg(orig_rate) rate,
                 avg((default_period is not null)::int) defaulted,
                 avg(cured::int) filter (where default_period is not null) cured_share,
                 sum(actual_loss) / sum(orig_upb) loss_rate,
                 avg(lgd) filter (where lgd is not null) severity,
                 avg((termination='prepaid')::int) prepaid
          from 'GOLD/loan_outcomes.parquet' group by 1 order by 1''')
v"""),
    md("## 3. Cumulative default curves\nShare of each vintage that has reached 90+ days past due, by years since the first payment."),
    code("""c = pd.read_parquet(GOLD / "vintage_curves.parquet")
fig, ax = plt.subplots()
for vint, g in c.groupby("vintage"):
    hot = {2006: RED, 2007: ORANGE, 2017: BLUE}
    ax.plot(g.age / 12, g.cum_default, color=hot.get(vint, "#c4c4c4"), lw=2 if vint in hot else .8,
            label=str(vint) if vint in hot else None, zorder=3 if vint in hot else 1)
ax.set_xlabel("years since first payment"); ax.set_ylabel("cumulative default share")
ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}"); ax.legend(frameon=False); plt.show()"""),
    md("## 4. Defaults are not losses any more\nFrom 2016 most 90+ day delinquencies were forbearance (mostly COVID) and cured. The default rate stopped being a good proxy for loss."),
    code("""d = q('''select vintage, count(*) defaults, avg(cured::int) cured,
                 avg(default_in_forbearance::int) in_forbearance,
                 avg((termination='loss')::int) ended_in_loss
          from 'GOLD/loan_outcomes.parquet' where default_period is not null group by 1 order by 1''')
d"""),
    code("""fig, ax = plt.subplots()
w = .4
ax.bar(v.vintage - w/2, v.defaulted, w, color=BLUE, label="ever 90+ days past due")
ax.bar(v.vintage + w/2, d.ended_in_loss * d.defaults / v.loans, w, color=RED, label="ended in a loss")
ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}"); ax.legend(frameon=False); plt.show()"""),
    md("""## 5. Macro series
Unemployment (BLS via FRED, `UNRATE`) and the FHFA all-transactions house-price index by state. The national series here is the state index weighted by origination balance in the sample."""),
    code("""h = pd.read_parquet(ROOT / "data/silver/hpi_state.parquet"); u = pd.read_parquet(ROOT / "data/silver/unrate.parquet")
us = h[h.state == "US"].copy()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(pd.to_datetime(us.quarter), us.hpi, color=INK); ax[0].set_title("house prices, UPB-weighted (FHFA)")
ax[1].plot(pd.to_datetime(u.month), u.unrate, color=ORANGE); ax[1].set_title("unemployment rate, %")
ax[1].set_xlim(pd.Timestamp("2000-01-01"), pd.Timestamp("2026-12-31")); plt.show()
peak, trough = us.set_index(pd.to_datetime(us.quarter)).hpi.loc["2006-04-01"], us.set_index(pd.to_datetime(us.quarter)).hpi.loc["2011-10-01"]
print(f"peak 2006Q2 to trough 2011Q4: {trough / peak - 1:.1%}")"""),
    md("""## Takeaways
* The 2005-2007 vintages defaulted at 11-16 %, half of those defaults never cured, and the losses averaged about half the balance.
* Vintages from 2016 to 2019 had default rates of 5-6 %, mostly COVID forbearance, and 94-97 % cured. Loss rates are a tenth of a percent.
* So the PD model must know about forbearance and prior defaults, and the LGD must separate *will this default end in a liquidation* from *how bad is the liquidation*."""),
]

NB["02_pd_model.ipynb"] = [
    md("""# 02 · 12-month PD: WoE scorecard against gradient boosting

Each December 2007-2024 every performing loan (current or under 90 days late) is a row; the target is default within 12 months. Train on December 2007-2015, test out of time on 2016-2024.

* **Champion:** weight-of-evidence logistic scorecard, 600 points at 50:1 odds, 20 points to double the odds.
* **Challenger:** histogram gradient boosting on the same features.

Features: borrower and loan at origination (FICO, DTI, LTV, MI, SATO: the rate spread over the market at origination), and behaviour now (months behind, worst status and 30-day count in the last 12 months, forbearance, modification, prior default, rate gap to today's market, and **mark-to-market LTV** using the FHFA state index)."""),
    code(SETUP),
    code("""r = json.loads((REP / "pd_model.json").read_text())
print("rows: train", f"{r['n_train']:,}", " out of time", f"{r['n_oot']:,}")
pd.DataFrame(r["summary"]).T"""),
    md("## 1. Discrimination by snapshot"),
    code("""bs = pd.DataFrame(r["by_snapshot"]); bs["year"] = pd.to_datetime(bs.snapshot).dt.year
display(bs.set_index("year")[["set", "loans", "defaults", "observed_dr", "pd_scorecard_mean_pd", "pd_scorecard_gini", "pd_gbm_gini", "psi_score"]])
fig, ax = plt.subplots()
ax.axvspan(2015.5, 2024.5, color="#f1f1f1"); ax.text(2020, .95, "out of time", ha="center")
ax.plot(bs.year, bs.pd_scorecard_gini, "o-", color=BLUE, label="WoE scorecard")
ax.plot(bs.year, bs.pd_gbm_gini, "o-", color=ORANGE, label="gradient boosting")
ax.set_ylim(.3, 1); ax.set_ylabel("Gini"); ax.set_xticks(range(2007, 2025, 2)); ax.legend(frameon=False); plt.show()"""),
    md("""December 2019 is the break: a 12-month window that runs into COVID. Observed default was about 4.1 % against 0.7 % predicted, and the Gini fell to about 0.44. Nothing in a borrower's file predicts a pandemic; that is the job of the macro scenarios in the ECL (notebook 03)."""),
    md("## 2. Information value"),
    code("""iv = pd.Series(r["iv"]).sort_values(ascending=False)
iv.head(15).to_frame("IV")"""),
    md("## 3. The scorecard itself\nPoints per bin for each feature (the full table is `reports/scorecard_points.csv`)."),
    code("""pts = pd.read_csv(REP / "scorecard_points.csv")
pts[pts.feature.isin(["fico", "dq_now", "mtm_ltv"])]"""),
    code("""import joblib
from scorecard import PDO, BASE_SCORE, BASE_ODDS
sc = joblib.load(ROOT / "models/pd_scorecard.joblib")
print(type(sc).__name__, "| base", BASE_SCORE, "points at", BASE_ODDS, ": 1, PDO", PDO)"""),
    md("## 4. Calibration out of time\nMean PD against observed default rate by score band, pooled 2016-2024 snapshots excluding 2019."),
    code("""cal = q('''select floor(score/20)*20 band, count(*) n, avg(default_12m::int) observed, avg(pd_scorecard) predicted
            from 'GOLD/pd_scores.parquet' where snapshot >= '2016-12-01' and year(snapshot) <> 2019
            group by 1 having count(*) > 500 order by 1''')
fig, ax = plt.subplots()
ax.bar(cal.band, cal.observed, width=16, color=INK, label="observed")
ax.plot(cal.band, cal.predicted, "o-", color=BLUE, label="scorecard PD")
ax.set_yscale("log"); ax.set_xlabel("score band"); ax.legend(frameon=False); plt.show()
cal"""),
    md("""## Takeaways
* Gradient boosting ranks better (pooled OOT Gini 0.67 against 0.62), but the scorecard is within reach, explainable point by point, and stable. It stays the champion; the challenger is a benchmark.
* Population stability is poor out of time (PSI 0.2-0.6): the book of 2020s loans with low rates and large home-equity gains is different from 2007-2015. Calibration is therefore refreshed through the macro scalar in the ECL rather than trusted as it stands.
* Months behind now, FICO and mark-to-market LTV carry most of the signal."""),
]

NB["03_lgd_ecl_stress.ipynb"] = [
    md("""# 03 · LGD, ECL staging (PSAK 71 / IFRS 9) and stress test

1. **LGD** = P(liquidation | default) × severity, where severity = actual loss / balance at default (0-150 %). A *base* LGD is fitted on 2012+ defaults and a *downturn* LGD on 2005-2011 defaults.
2. **Staging**: stage 3 = 90+ days past due; stage 2 = 30-89 days, forbearance, modification, a past default that cured, or a 12-month PD at least 3× the PD at origination and above 1 %; stage 1 = the rest.
3. **ECL**: stage 1 = 12-month PD × LGD × balance; stage 2 = lifetime, with a hazard term structure and prepayment, discounted at the loan rate; stage 3 = LGD × balance.
4. **Scenarios**: four weighted macro paths. Unemployment moves the PD through a satellite regression; house prices move mark-to-market LTV, which feeds both PD and LGD."""),
    code(SETUP),
    md("## 1. LGD"),
    code("""l = json.loads((REP / "lgd_model.json").read_text())
print("defaults", f"{l['defaults']:,}", "| resolved", f"{l['resolved_defaults']:,}", "| loss records", f"{l['loss_terminations_with_lgd']:,}")
pd.DataFrame({"crisis model on 2012+ defaults": l["crisis_model_on_modern"], "2012-17 model on 2018+ defaults": l["modern_out_of_time"]})"""),
    code("""b = pd.DataFrame(l["by_ltv_band"]); b"""),
    md("A crisis-fitted LGD would have put 46 % of modern defaults into liquidation; 17 % were. The regime changed (loss mitigation, rising prices), which is why the ECL keeps two LGDs and lets the scenario choose."),
    md("## 2. Satellite model and term structure"),
    code("""e = json.loads((REP / "ecl.json").read_text())
sat = e["satellite"]
print("log(observed / predicted default rate) =", " + ".join(f"{v:.3f}·{k}" for k, v in sat["params"].items()), "| p", {k: round(v, 3) for k, v in sat["pvalues"].items()}, "| R²", round(sat["r2"], 2))
print("alternatives:", json.dumps(sat["alternatives"], indent=1))
pts = pd.DataFrame(sat["points"]); pts["year"] = pts.snapshot.str[:4]
fig, ax = plt.subplots(); ax.scatter(pts.d_unrate, np.log(pts.ratio), color=BLUE)
for _, r_ in pts.iterrows(): ax.annotate(r_.year, (r_.d_unrate, np.log(r_.ratio)), fontsize=8, xytext=(3, 3), textcoords="offset points")
xs = np.linspace(-3, 3.5, 20); ax.plot(xs, sat["params"]["const"] + sat["params"]["d_unrate"] * xs, color=INK)
ax.set_xlabel("change in unemployment over the next 12 months, pp"); ax.set_ylabel("log(observed / predicted)"); plt.show()
hc = pd.Series(e["hazard_curve"], index=range(1, len(e["hazard_curve"]) + 1), name="relative hazard"); hc.to_frame().T"""),
    md("Without the 2019 snapshot the unemployment coefficient falls to about 0.06 and is not significant. This is the largest model risk in the provision, and it is stated rather than hidden."),
    md("## 3. ECL on the December 2025 book"),
    code("""cur = e["current"]
st = pd.DataFrame(cur["by_stage"]); st["upb_bn"] = st.upb / 1e9; st["ecl_m"] = st.ecl / 1e6
display(st[["stage", "loans", "upb_bn", "ecl_m", "coverage"]])
print(f"probability-weighted ECL ${cur['weighted_ecl']/1e6:,.1f}m on ${cur['upb']/1e9:,.1f}bn = {cur['coverage']:.2%}")"""),
    code("""sc = pd.DataFrame(cur["scenarios"]).T
sc["ecl_m"] = sc.ecl.astype(float) / 1e6
display(sc[["d_unrate", "hpi_growth", "lgd", "weight", "pd_scalar", "mean_pd_12m", "mean_lgd", "ecl_m", "coverage"]])
fig, ax = plt.subplots()
ax.bar(sc.index, sc.ecl_m, color=[AQUA, BLUE, YELLOW, RED])
ax.axhline(cur["weighted_ecl"] / 1e6, color=INK, ls="--", lw=1); ax.text(3.4, cur["weighted_ecl"] / 1e6, " weighted", va="bottom")
ax.set_ylabel("ECL, $ million"); plt.show()"""),
    md("## 4. Where the provision sits"),
    code("""q('''select vintage, count(*) loans, sum(upb)/1e9 upb_bn, sum(ecl)/1e6 ecl_m, sum(ecl)/sum(upb) coverage,
            sum(ecl_severe)/1e6 severe_m
     from 'GOLD/ecl_current.parquet' group by 1 order by 1''')"""),
    md("## 5. Back-tests\nApply the same machinery to the books of December 2007 and December 2019 and compare 12-month expected loss with the losses eventually booked on loans that defaulted in the next 12 months."),
    code("""rows = []
for bt in e["backtests"]:
    rows.append({"book": bt["date"][:7], "d_unrate": bt["macro_next_year"]["d_unrate"],
                 "hpi": bt["macro_next_year"]["hpi_growth"], **{k: v / 1e6 for k, v in bt["el12"].items()},
                 "realised": bt["realised"]["eventual_loss"] / 1e6,
                 "pred_defaults": bt["predicted_defaults_12m"]["as_happened"], "actual_defaults": bt["realised"]["defaults_12m"]})
pd.DataFrame(rows).set_index("book")"""),
    md("""## Takeaways
* The December 2025 book is safe: average mark-to-market LTV is under 50 % and most loans carry rates far below the market. The weighted ECL is $131m, 0.16 % of the balance.
* A 2008-style year (unemployment +4.5 pp, house prices -15 %, crisis LGD) costs $557m, 4.3× the provision.
* December 2007, run with the macro path that actually happened, gives $172m against $171m realised: the default count is overstated about 2× and the severity understated, and the two errors offset. December 2019 overstates ($55m against $33m) because COVID defaults were forbearance that cured.
* Limits: US GSE mortgages, not an Indonesian bank book; scenario weights are assumptions; LGD ignores the time value of the workout."""),
]


def main():
    ep = ExecutePreprocessor(timeout=1200, kernel_name="python3")
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook(); nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        ep.preprocess(nb, {"metadata": {"path": str(HERE)}})
        nbf.write(nb, HERE / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
