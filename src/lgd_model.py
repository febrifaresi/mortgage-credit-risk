"""LGD for the ECL: probability that a default ends in a loss, times the loss severity when it does.

A default here is 90+ days past due, so many defaults cure. Splitting the LGD in two keeps that honest:
  P(liquidation | default)  classifier on defaults that had at least 24 months to resolve
  severity | liquidation    regressor on loss terminations: actual loss / balance at default (capped at 150 %)
  LGD given default       = P(liquidation) x severity

Inputs at the default month: mark-to-market LTV (balance over original value moved by the FHFA state index),
mortgage insurance cover, FICO, occupancy, property type, loan size, forbearance or disaster flag at default,
and a state effect (the training mean severity of the state, shrunk towards the overall mean).
Two regimes. Defaults from 2005-2011 (crisis: few loss-mitigation programmes, falling prices) behave very
differently from defaults since 2012 (forbearance, modifications, rising prices). So:
  regime test       a model fitted on crisis defaults, applied to 2012+ defaults
  out-of-time test  inside the modern regime: train on 2012-2017 defaults, test on 2018 onwards
  production        base LGD fitted on 2012+ defaults; downturn LGD fitted on 2005-2011 defaults
Outputs: models/lgd.joblib, reports/lgd_model.json, gold/defaults.parquet
"""
import json

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score

from config import GOLD, MODELS, REPORTS, SEED, SILVER

CUTOFF = pd.Timestamp("2012-01-01")
RESOLVE_BY = pd.Timestamp("2024-06-01")   # defaults after this have had under 24 months to resolve
FEATS = ["mtm_ltv_d", "mi_pct", "fico", "upb_at_default", "forb_d", "owner", "condo_or_mh", "state_sev"]


def load() -> pd.DataFrame:
    q = f"""
    WITH hpi AS (SELECT * FROM '{SILVER}/hpi_state.parquet')
    SELECT o.loan_id, o.vintage, o.state, o.fico, o.ltv, o.mi_pct, o.orig_upb, o.occupancy, o.property_type,
           o.default_period, o.upb_at_default, o.default_in_forbearance, o.cured, o.termination, o.lgd, o.lgd_raw,
           o.actual_loss, o.zb_date,
           100 * o.upb_at_default / (o.orig_upb / (o.ltv / 100.0) * hd.hpi / ho.hpi) AS mtm_ltv_d
    FROM '{GOLD}/loan_outcomes.parquet' o
    LEFT JOIN hpi ho ON ho.state = CASE WHEN o.state IN (SELECT DISTINCT state FROM hpi) THEN o.state ELSE 'US' END
                    AND ho.quarter = date_trunc('quarter', o.first_pay_date - INTERVAL 1 MONTH)
    LEFT JOIN hpi hd ON hd.state = CASE WHEN o.state IN (SELECT DISTINCT state FROM hpi) THEN o.state ELSE 'US' END
                    AND hd.quarter = date_trunc('quarter', o.default_period)
    WHERE o.default_period IS NOT NULL"""
    d = duckdb.sql(q).df()
    d["default_period"] = pd.to_datetime(d["default_period"])
    d["forb_d"] = d["default_in_forbearance"].fillna(False).astype(int)
    d["owner"] = (d["occupancy"] == "P").astype(int)
    d["condo_or_mh"] = d["property_type"].isin(["CO", "MH", "CP"]).astype(int)
    d["mi_pct"] = d["mi_pct"].fillna(0)
    d["liquidated"] = (d["termination"] == "loss").astype(int)
    return d


def state_effect(train, k=50):
    s = train[train.lgd.notna()]
    g = s.groupby("state")["lgd"].agg(["mean", "count"])
    mu = s["lgd"].mean()
    return ((g["mean"] * g["count"] + mu * k) / (g["count"] + k)).to_dict(), float(mu)


def fit_pair(tr_liq, tr_sev):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                                         random_state=SEED).fit(tr_liq[FEATS], tr_liq["liquidated"])
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                        random_state=SEED).fit(tr_sev[FEATS], tr_sev["lgd"])
    return clf, reg


def evaluate(clf, reg, te_liq, te_sev, ref_sev_mean):
    p = clf.predict_proba(te_liq[FEATS])[:, 1]
    sev = np.clip(reg.predict(te_sev[FEATS]), 0, 1.5)
    return {"n_liq": int(len(te_liq)), "liq_observed": float(te_liq.liquidated.mean()), "liq_predicted": float(p.mean()),
            "liq_auc": float(roc_auc_score(te_liq.liquidated, p)),
            "n_sev": int(len(te_sev)), "sev_observed": float(te_sev.lgd.mean()), "sev_predicted": float(sev.mean()),
            "sev_mae": float(mean_absolute_error(te_sev.lgd, sev)),
            "sev_mae_mean_only": float(mean_absolute_error(te_sev.lgd, np.full(len(te_sev), ref_sev_mean)))}


def run() -> dict:
    d = load()
    st, mu = state_effect(d[d.default_period < pd.Timestamp("2018-01-01")])
    d["state_sev"] = d["state"].map(st).fillna(mu)
    r = d[d.default_period <= RESOLVE_BY]                       # defaults with 24+ months to resolve
    s = d[d.lgd.notna()]
    crisis = lambda x: x[x.default_period < CUTOFF]             # noqa: E731
    modern = lambda x: x[x.default_period >= CUTOFF]            # noqa: E731
    res = {"defaults": int(len(d)), "resolved_defaults": int(len(r)), "loss_terminations_with_lgd": int(len(s))}
    # A. regime test: a model fitted on the crisis defaults, applied to the 2012+ defaults
    c1, c2 = fit_pair(crisis(r), crisis(s))
    res["crisis_model_on_modern"] = evaluate(c1, c2, modern(r), modern(s), crisis(s).lgd.mean())
    # B. honest validation inside the modern regime: train 2012-2017, test 2018 onwards
    split = pd.Timestamp("2018-01-01")
    m_tr_l, m_te_l = modern(r)[modern(r).default_period < split], modern(r)[modern(r).default_period >= split]
    m_tr_s, m_te_s = modern(s)[modern(s).default_period < split], modern(s)[modern(s).default_period >= split]
    v1, v2 = fit_pair(m_tr_l, m_tr_s)
    res["modern_out_of_time"] = evaluate(v1, v2, m_te_l, m_te_s, m_tr_s.lgd.mean())
    # C. production: base LGD from the modern regime, downturn LGD from the 2005-2011 crisis
    base = fit_pair(modern(r), modern(s))
    down = fit_pair(crisis(r), crisis(s))
    d["ltv_band"] = pd.cut(d.mtm_ltv_d, [0, 60, 80, 100, 120, 1e9], labels=["<60", "60-80", "80-100", "100-120", "120+"])
    d["era"] = np.where(d.default_period < CUTOFF, "defaults 2005-2011", "defaults 2012-2026")
    band = (d[d.default_period <= RESOLVE_BY].groupby(["era", "ltv_band"], observed=True)
            .agg(defaults=("loan_id", "size"), liquidated=("liquidated", "mean"), severity=("lgd", "mean"),
                 cured=("cured", "mean")).reset_index())
    band["lgd_given_default"] = band["liquidated"] * band["severity"]
    res["by_ltv_band"] = band.to_dict("records")
    for name, (clf, reg) in (("base", base), ("downturn", down)):
        d[f"lgd_{name}"] = clf.predict_proba(d[FEATS])[:, 1] * np.clip(reg.predict(d[FEATS]), 0, 1.5)
    joblib.dump({"base": base, "downturn": down, "features": FEATS, "state_sev": st, "state_sev_mean": mu},
                MODELS / "lgd.joblib")
    d.drop(columns=["ltv_band"]).to_parquet(GOLD / "defaults.parquet", index=False)
    (REPORTS / "lgd_model.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "by_ltv_band"}, indent=1))
    print(band.round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    run()
