"""12-month PD: a WoE logistic scorecard against gradient boosting, validated out of time.

Train: December snapshots 2007-2015 (outcomes up to December 2016).
Out-of-time test: snapshots 2016-2024, scored by the frozen models, one snapshot at a time,
which puts the COVID shock (snapshot 2019-12) and the 2022 rate shock inside the test.

Scorecard: each feature is binned on the training data (quantile bins for numbers, levels for categories,
missing as its own bin), replaced by its weight of evidence, and fed to an L2 logistic regression.
Points: 600 at odds 50:1 (good:bad), 20 points to double the odds.
Metrics per snapshot: Gini (2 AUC - 1), KS, Brier score, predicted vs observed default rate, and the
population stability index (PSI) of the score against the training population.
Outputs: models/pd_scorecard.joblib, models/pd_gbm.joblib, gold/pd_scores.parquet, reports/pd_model.json
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from config import GOLD, MODELS, OOT_FIRST_SNAPSHOT, REPORTS, SEED, SNAPSHOTS, TRAIN_LAST_SNAPSHOT
from scorecard import WoEScorecard

NUM = ["fico", "dti", "ltv", "cltv", "mi_pct", "sato", "orig_term", "orig_upb", "units", "n_borrowers",
       "age", "dq_now", "upb_ratio", "n30_12m", "worst_12m", "rate_gap", "mtm_ltv"]
FLAG = ["forbearance_now", "modified_now", "prior_default"]
CAT = ["purpose", "occupancy", "channel", "property_type", "first_time_buyer"]
TARGET = "default_12m"


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(GOLD / f"snap_{s[:4]}.parquet") for s in SNAPSHOTS], ignore_index=True)
    for c in FLAG:
        d[c] = d[c].fillna(False).astype(int)
    d[TARGET] = d[TARGET].astype(int)
    d["snapshot"] = pd.to_datetime(d["snapshot"])
    # SATO: spread of the loan's note rate over the market rate when it was originated (a classic credit signal;
    # the raw rate level would mostly encode the year of origination)
    mkt = pd.read_parquet(GOLD / "market_rate.parquet").rename(columns={"m": "first_pay_date", "rate": "mkt_orig"})
    fp = pd.read_parquet(GOLD.parent / "silver" / "loans.parquet", columns=["loan_id", "first_pay_date"])
    fp = fp.merge(mkt[["first_pay_date", "mkt_orig"]], on="first_pay_date", how="left")
    d = d.merge(fp[["loan_id", "mkt_orig"]], on="loan_id", how="left")
    d["sato"] = d["orig_rate"] - d["mkt_orig"]
    for c in CAT:
        d[c] = d[c].astype("string")
    return d


def ks(y, p):
    o = np.argsort(p)
    y = np.asarray(y)[o]
    cb = np.cumsum(y) / y.sum()
    cg = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cb - cg)))


def psi(ref, cur, bins=10):
    e = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    e[0], e[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, e)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, e)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def run() -> dict:
    d = load()
    tr = d[d.snapshot <= pd.Timestamp(TRAIN_LAST_SNAPSHOT)]
    te = d[d.snapshot >= pd.Timestamp(OOT_FIRST_SNAPSHOT)]
    X_cols = NUM + FLAG + CAT
    sc = WoEScorecard(NUM + FLAG, CAT).fit(tr[X_cols], tr[TARGET])
    cats = {c: sorted(d[c].dropna().astype(str).unique()) for c in CAT}
    Xg = lambda D: D[X_cols].assign(**{c: pd.Categorical(D[c].astype(str).where(D[c].notna(), None), categories=cats[c]) for c in CAT})  # noqa: E731
    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                         l2_regularization=1.0, categorical_features="from_dtype",
                                         early_stopping=True, validation_fraction=0.1, random_state=SEED)
    gbm.fit(Xg(tr), tr[TARGET])
    d["pd_scorecard"] = sc.predict_proba(d[X_cols])
    d["pd_gbm"] = gbm.predict_proba(Xg(d))[:, 1]
    d["score"] = sc.score(d[X_cols])
    ref_score = d.loc[tr.index, "score"].values
    rows = []
    for s, g in d.groupby("snapshot"):
        r = {"snapshot": str(s.date()), "set": "train" if s <= pd.Timestamp(TRAIN_LAST_SNAPSHOT) else "out-of-time",
             "loans": int(len(g)), "defaults": int(g[TARGET].sum()), "observed_dr": float(g[TARGET].mean()),
             "psi_score": psi(ref_score, g["score"].values)}
        for m in ("pd_scorecard", "pd_gbm"):
            auc = roc_auc_score(g[TARGET], g[m])
            r[f"{m}_gini"] = float(2 * auc - 1)
            r[f"{m}_ks"] = ks(g[TARGET].values, g[m].values)
            r[f"{m}_brier"] = float(brier_score_loss(g[TARGET], g[m]))
            r[f"{m}_mean_pd"] = float(g[m].mean())
        rows.append(r)
    M = pd.DataFrame(rows)
    oot = te.index
    summary = {}
    for m in ("pd_scorecard", "pd_gbm"):
        summary[m] = {"train_gini": float(2 * roc_auc_score(tr[TARGET], d.loc[tr.index, m]) - 1),
                      "oot_gini": float(2 * roc_auc_score(te[TARGET], d.loc[oot, m]) - 1),
                      "oot_ks": ks(te[TARGET].values, d.loc[oot, m].values),
                      "oot_mean_pd": float(d.loc[oot, m].mean()), "oot_observed": float(te[TARGET].mean())}
    # calibration by score decile on the out-of-time set (scorecard)
    q = pd.qcut(d.loc[oot, "pd_scorecard"], 10, labels=False, duplicates="drop")
    cal = (d.loc[oot].assign(decile=q).groupby("decile")
           .agg(pd_scorecard=("pd_scorecard", "mean"), pd_gbm=("pd_gbm", "mean"), observed=(TARGET, "mean"),
                loans=(TARGET, "size")).reset_index())
    pts = sc.points_table()
    res = {"train": [str(tr.snapshot.min().date()), str(tr.snapshot.max().date())],
           "oot": [str(te.snapshot.min().date()), str(te.snapshot.max().date())],
           "n_train": int(len(tr)), "n_oot": int(len(te)), "summary": summary,
           "by_snapshot": rows, "calibration_oot": cal.to_dict("records"),
           "iv": dict(sorted(sc.iv.items(), key=lambda kv: -kv[1])),
           "gbm_iterations": int(gbm.n_iter_)}
    MODELS.mkdir(exist_ok=True)
    joblib.dump(sc, MODELS / "pd_scorecard.joblib")
    joblib.dump({"model": gbm, "categories": cats, "features": X_cols}, MODELS / "pd_gbm.joblib")
    pts.to_csv(REPORTS / "scorecard_points.csv", index=False)
    d[["snapshot", "loan_id", "vintage", TARGET, "prepaid_12m", "pd_scorecard", "pd_gbm", "score", "upb",
       "dq_now", "forbearance_now", "prior_default", "modified_now", "worst_12m", "ltv", "upb_ratio", "state",
       "age", "fico", "eltv", "mtm_ltv", "hpi_change", "orig_upb", "mi_pct", "occupancy", "property_type",
       "orig_term", "orig_rate", "cur_rate"]].to_parquet(GOLD / "pd_scores.parquet", index=False)
    (REPORTS / "pd_model.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(summary, indent=1))
    print(M[["snapshot", "set", "loans", "observed_dr", "pd_scorecard_mean_pd", "pd_gbm_mean_pd", "pd_scorecard_gini",
             "pd_gbm_gini", "psi_score"]].round(4).to_string(index=False))
    print("IV:", {k: round(v, 3) for k, v in list(res["iv"].items())[:12]})
    return res


if __name__ == "__main__":
    run()
