"""Expected credit loss in the style of PSAK 71 / IFRS 9, with macro scenarios, a back-test and a stress test.

Pieces
  PD 12m          the WoE scorecard (champion), applied to every performing loan in the book
  PD at origination  the same scorecard with behaviour reset (current, never modified, balance = original,
                  LTV = original LTV); used for the significant-increase test
  Staging         stage 3: 90+ days past due or REO; stage 2: 30-89 days past due, in forbearance,
                  modified, cured from an earlier default, or a 12-month PD at least 3x the PD at origination
                  and at least 1 %; stage 1: the rest
  Lifetime PD     year-1 PD times a relative hazard by year since the reporting date (measured on the
                  2009-2015 December cohorts, pre-COVID windows), with survival reduced by defaults and by prepayment
  Macro           unemployment: a satellite regression of log(observed default rate / scorecard PD) on the
                  change in unemployment over the outcome year, fitted on the 18 December snapshots; the
                  scenario moves the PD by that factor in year 1 (half of it in year 2).
                  House prices: the scenario's price change moves every loan's mark-to-market LTV, which
                  feeds the scorecard PD and the LGD. (A regression with house-price growth too gave it the
                  wrong sign, because prices rose through the COVID default spike, so prices act only
                  through collateral.)
  LGD             P(liquidation | default) x severity, with mark-to-market LTV moved by the scenario's
                  house-price change; base LGD from 2012+ defaults, downturn LGD from 2005-2011 defaults
  EAD             current balance, amortising straight-line to the remaining term; discounted at the loan rate
ECL = sum over scenarios of weight x ECL(scenario).
Back-test: at December 2007 and December 2019, the 12-month expected loss under the macro path that actually
happened (and under a flat path) against the losses that loans defaulting in the next 12 months eventually caused.
"""
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import BOOK_DATES, GOLD, MODELS, REPORTS, SILVER
from pd_model import CAT, FLAG, NUM

SCENARIOS = {  # change in unemployment (pp) and US house prices over the first year; weights sum to 1
    "upside": {"d_unrate": -0.3, "hpi_growth": 0.05, "weight": 0.15, "lgd": "base"},
    "base": {"d_unrate": 0.3, "hpi_growth": 0.02, "weight": 0.45, "lgd": "base"},
    "downside": {"d_unrate": 2.0, "hpi_growth": -0.05, "weight": 0.30, "lgd": "blend"},
    "severe": {"d_unrate": 4.5, "hpi_growth": -0.15, "weight": 0.10, "lgd": "downturn"},
}
MAX_YEARS = 30
SICR_MULTIPLE, SICR_FLOOR = 3.0, 0.01


def macro_path():
    u = pd.read_parquet(SILVER / "unrate.parquet").set_index("month")["unrate"]
    h = pd.read_parquet(SILVER / "hpi_state.parquet")
    us = h[h.state == "US"].set_index("quarter")["hpi"]
    return u, us


def satellite():
    """log(observed / predicted) on next-year unemployment change and house-price growth."""
    m = json.loads((REPORTS / "pd_model.json").read_text())["by_snapshot"]
    u, us = macro_path()
    rows = []
    for r in m:
        s = pd.Timestamp(r["snapshot"])
        n = s + pd.DateOffset(years=1)
        rows.append({"snapshot": r["snapshot"], "ratio": r["observed_dr"] / r["pd_scorecard_mean_pd"],
                     "d_unrate": u[n] - u[s],
                     "hpi_growth": us[pd.Timestamp(n.year, 10, 1)] / us[pd.Timestamp(s.year, 10, 1)] - 1})
    df = pd.DataFrame(rows)
    fit = sm.OLS(np.log(df["ratio"]), sm.add_constant(df[["d_unrate"]])).fit()
    both = sm.OLS(np.log(df["ratio"]), sm.add_constant(df[["d_unrate", "hpi_growth"]])).fit()
    no_covid = sm.OLS(np.log(df["ratio"].drop(index=df.index[df.snapshot == "2019-12-01"])),
                      sm.add_constant(df[["d_unrate"]].drop(index=df.index[df.snapshot == "2019-12-01"]))).fit()
    df["fitted_ratio"] = np.exp(fit.fittedvalues)
    return fit, df, {"with_hpi": {"params": both.params.to_dict(), "pvalues": both.pvalues.to_dict()},
                     "without_2019": {"params": no_covid.params.to_dict(), "pvalues": no_covid.pvalues.to_dict()}}


def scalar(fit, d_unrate):
    return float(np.exp(fit.params["const"] + fit.params["d_unrate"] * d_unrate))


def hazard_curve():
    """Default hazard by year since a December reporting date, relative to year 1 (2009-2015 cohorts,
    windows ending by December 2019 so the COVID forbearance wave does not distort the shape)."""
    o = pd.read_parquet(GOLD / "loan_outcomes.parquet", columns=["loan_id", "default_period", "zb_date", "termination"])
    o["default_period"] = pd.to_datetime(o["default_period"])
    o["zb_date"] = pd.to_datetime(o["zb_date"])
    rel = {}
    for y in range(2009, 2016):
        s = pd.Timestamp(f"{y}-12-01")
        ids = pd.read_parquet(GOLD / f"snap_{y}.parquet", columns=["loan_id"])
        c = ids.merge(o, on="loan_id", how="left")
        h = []
        for t in range(1, 11):
            a, b = s + pd.DateOffset(years=t - 1), s + pd.DateOffset(years=t)
            if b > pd.Timestamp("2019-12-01"):      # keep the COVID forbearance wave out of the term structure
                break
            alive = (c.default_period.isna() | (c.default_period > a)) & (c.zb_date.isna() | (c.zb_date > a))
            dflt = alive & (c.default_period > a) & (c.default_period <= b)
            h.append(dflt.sum() / alive.sum())
        rel[y] = np.array(h) / h[0]
    m = max(len(v) for v in rel.values())
    curve = np.array([np.mean([v[t] for v in rel.values() if len(v) > t]) for t in range(m)])
    # beyond the measured years: hold the last measured relative hazard
    return np.concatenate([curve, np.full(MAX_YEARS - len(curve), curve[-1])])


def pd_frames(book, hpi_shock=0.0):
    sc = joblib.load(MODELS / "pd_scorecard.joblib")
    X = book.copy()
    for c in FLAG:
        X[c] = X[c].fillna(False).astype(int)
    for c in CAT:
        X[c] = X[c].astype("string")
    mkt = pd.read_parquet(GOLD / "market_rate.parquet").rename(columns={"m": "first_pay_date", "rate": "mkt_orig"})
    fp = pd.read_parquet(SILVER / "loans.parquet", columns=["loan_id", "first_pay_date"]).merge(mkt, on="first_pay_date", how="left")
    X = X.merge(fp[["loan_id", "mkt_orig"]], on="loan_id", how="left")
    X["sato"] = X["orig_rate"] - X["mkt_orig"]
    X["mtm_ltv"] = X["mtm_ltv"] / (1 + hpi_shock)
    pd12 = sc.predict_proba(X[NUM + FLAG + CAT])
    clean = X.copy()
    clean[["dq_now", "n30_12m", "worst_12m", "forbearance_now", "modified_now", "prior_default"]] = 0
    clean["upb_ratio"], clean["age"], clean["mtm_ltv"], clean["rate_gap"] = 1.0, 1, clean["ltv"], clean["sato"]
    pd0 = sc.predict_proba(clean[NUM + FLAG + CAT])
    return pd12, pd0


def lgd_for(book, hpi_shock, which):
    m = joblib.load(MODELS / "lgd.joblib")
    F = pd.DataFrame({"mtm_ltv_d": book["mtm_ltv"] / (1 + hpi_shock), "mi_pct": book["mi_pct"].fillna(0),
                      "fico": book["fico"], "upb_at_default": book["upb"],
                      "forb_d": book["forbearance_now"].fillna(False).astype(int),
                      "owner": (book["occupancy"] == "P").astype(int),
                      "condo_or_mh": book["property_type"].isin(["CO", "MH", "CP"]).astype(int),
                      "state_sev": book["state"].map(m["state_sev"]).fillna(m["state_sev_mean"])})[m["features"]]

    def one(k):
        clf, reg = m[k]
        return clf.predict_proba(F)[:, 1] * np.clip(reg.predict(F), 0, 1.5)
    if which == "blend":
        return 0.5 * one("base") + 0.5 * one("downturn")
    return one(which)


def ecl_book(book, fit, curve, scen, prepay):
    pd12, pd0 = pd_frames(book)
    b = book.assign(pd12=pd12, pd_orig=pd0).copy()
    stage3 = (b.dq_now >= 3)
    sicr = ((b.dq_now >= 1) | b.forbearance_now.fillna(False) | b.modified_now.fillna(False) | b.prior_default.fillna(False)
            | ((b.pd12 >= SICR_MULTIPLE * b.pd_orig) & (b.pd12 >= SICR_FLOOR)))
    b["stage"] = np.where(stage3, 3, np.where(sicr, 2, 1))
    rem_years = np.maximum((b.orig_term - b.age) / 12.0, 0.5)
    r = b.cur_rate.fillna(b.orig_rate) / 100.0
    out = {}
    for name, sp in scen.items():
        k1 = scalar(fit, sp["d_unrate"])
        pd_s = pd_frames(book, sp["hpi_growth"])[0] if sp["hpi_growth"] else b.pd12.values
        k2 = np.sqrt(k1)  # half the log-shift in year 2, none afterwards
        lgd = lgd_for(b, sp["hpi_growth"], sp["lgd"])
        p1 = np.clip(pd_s * k1, 0, 0.999)
        el12 = p1 * lgd * b.upb / (1 + r) ** 0.5
        # lifetime: marginal PD by year with survival through defaults and prepayment
        life = np.zeros(len(b))
        surv = np.ones(len(b))
        for t in range(1, MAX_YEARS + 1):
            k = k1 if t == 1 else (k2 if t == 2 else 1.0)
            pt = np.clip(pd_s * curve[t - 1] * k, 0, 0.999)
            active = rem_years > (t - 1)
            ead = b.upb * np.clip(1 - (t - 0.5) / rem_years, 0, 1)
            life += np.where(active, surv * pt * lgd * ead / (1 + r) ** (t - 0.5), 0)
            surv = surv * (1 - pt) * (1 - prepay)
        ecl = np.where(b.stage == 3, lgd * b.upb, np.where(b.stage == 2, life, el12))
        out[name] = {"ecl": ecl, "el12": el12 + np.where(b.stage == 3, lgd * b.upb, 0), "lgd": lgd, "pd1": p1,
                     "scalar": k1}
    return b, out


def summarise(b, out, scen):
    tot = {}
    w_ecl = sum(scen[n]["weight"] * out[n]["ecl"] for n in scen)
    b = b.assign(ecl=w_ecl)
    by_stage = (b.groupby("stage").agg(loans=("loan_id", "size"), upb=("upb", "sum"), ecl=("ecl", "sum")).reset_index())
    by_stage["coverage"] = by_stage.ecl / by_stage.upb
    tot["by_stage"] = by_stage.to_dict("records")
    tot["weighted_ecl"] = float(w_ecl.sum())
    tot["upb"] = float(b.upb.sum())
    tot["coverage"] = float(w_ecl.sum() / b.upb.sum())
    tot["scenarios"] = {n: {"ecl": float(out[n]["ecl"].sum()), "coverage": float(out[n]["ecl"].sum() / b.upb.sum()),
                            "pd_scalar": out[n]["scalar"], "mean_pd_12m": float(out[n]["pd1"][b.stage < 3].mean()),
                            "mean_lgd": float(np.average(out[n]["lgd"], weights=b.upb)), **{k: v for k, v in scen[n].items()}}
                        for n in scen}
    return b, tot


def realised(book, s):
    o = pd.read_parquet(GOLD / "loan_outcomes.parquet", columns=["loan_id", "default_period", "termination", "actual_loss"])
    o["default_period"] = pd.to_datetime(o["default_period"])
    x = book[["loan_id", "upb", "dq_now"]].merge(o, on="loan_id", how="left")
    end = s + pd.DateOffset(years=1)
    in_window = (x.dq_now >= 3) | ((x.default_period > s) & (x.default_period <= end))
    loss = np.where(in_window & (x.termination == "loss"), x.actual_loss.fillna(0), 0)
    return {"defaults_12m": int(in_window.sum()), "eventual_loss": float(loss.sum())}


def run() -> dict:
    fit, sat, alt = satellite()
    curve = hazard_curve()
    snaps = json.loads((GOLD / "_snapshots_summary.json").read_text())
    prepay = float(np.mean([p["prepay_rate_12m"] for p in snaps[-3:]]))
    u, us = macro_path()
    res = {"satellite": {"params": fit.params.to_dict(), "pvalues": fit.pvalues.to_dict(), "r2": fit.rsquared,
                         "n": int(fit.nobs), "points": sat.to_dict("records"), "alternatives": alt},
           "hazard_curve": curve[:12].tolist(), "prepay_rate": prepay, "scenarios": SCENARIOS}
    # current book: probability-weighted ECL and the stress test
    s = BOOK_DATES[-1]
    book = pd.read_parquet(GOLD / f"book_{s[:7]}.parquet")
    b, out = ecl_book(book, fit, curve, SCENARIOS, prepay)
    b, tot = summarise(b, out, SCENARIOS)
    res["current"] = {"date": s, **tot}
    b[["loan_id", "vintage", "state", "upb", "stage", "pd12", "pd_orig", "ecl", "mtm_ltv", "fico", "dq_now"]].assign(
        **{f"ecl_{n}": out[n]["ecl"] for n in SCENARIOS}).to_parquet(GOLD / "ecl_current.parquet", index=False)
    # back-tests
    res["backtests"] = []
    for s in BOOK_DATES[:-1]:
        t = pd.Timestamp(s)
        n = t + pd.DateOffset(years=1)
        actual = {"d_unrate": float(u[n] - u[t]),
                  "hpi_growth": float(us[pd.Timestamp(n.year, 10, 1)] / us[pd.Timestamp(t.year, 10, 1)] - 1)}
        sc = {"flat": {"d_unrate": 0.0, "hpi_growth": 0.0, "weight": 0.0, "lgd": "base"},
              "as_happened": {**actual, "weight": 0.0, "lgd": "base"},
              "as_happened_downturn_lgd": {**actual, "weight": 0.0, "lgd": "downturn"},
              "weighted": None}
        bk = pd.read_parquet(GOLD / f"book_{s[:7]}.parquet")
        scen_bt = {k: v for k, v in sc.items() if v}
        bb, o2 = ecl_book(bk, fit, curve, {**scen_bt, **SCENARIOS}, prepay)
        _, tot_w = summarise(bb, {k: o2[k] for k in SCENARIOS}, SCENARIOS)
        res["backtests"].append({"date": s, "macro_next_year": actual, "upb": float(bb.upb.sum()),
                                 "el12": {k: float(o2[k]["el12"].sum()) for k in scen_bt},
                                 "weighted_ecl": tot_w["weighted_ecl"],
                                 "realised": realised(bk, t),
                                 "predicted_defaults_12m": {k: float((np.where(bb.stage == 3, 1, o2[k]["pd1"])).sum()) for k in scen_bt}})
    (REPORTS / "ecl.json").write_text(json.dumps(res, indent=1, default=float))
    print("satellite", {k: round(v, 3) for k, v in fit.params.items()}, "p", {k: round(v, 4) for k, v in fit.pvalues.items()}, "R2", round(fit.rsquared, 2))
    print("alternatives", json.dumps(alt, default=float))
    print("hazard", np.round(curve[:10], 2), "prepay", round(prepay, 3))
    print(json.dumps({k: v for k, v in res["current"].items() if k != "by_stage"}, indent=1, default=float))
    print(pd.DataFrame(res["current"]["by_stage"]).round(4).to_string(index=False))
    for bt in res["backtests"]:
        print(json.dumps(bt, indent=1, default=float))
    return res


if __name__ == "__main__":
    run()
