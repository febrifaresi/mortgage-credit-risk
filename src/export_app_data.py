"""Small, aggregated files for the app (app/data). No loan-level Freddie Mac data leaves the pipeline:
Freddie Mac's terms restrict redistribution, so the app gets only aggregates, the fitted scorecard's
points table, and an ECL grid over macro scenarios computed on the December 2025 book.

ECL grid: for every combination of unemployment change (-1 ... +6 pp), house-price change (-30 % ... +10 %)
and LGD regime (base, blend, downturn) the book's ECL by stage, so the app's scenario desk can look values up.
"""
import json
import shutil

import duckdb
import joblib
import numpy as np
import pandas as pd

from config import BOOK_DATES, GOLD, MODELS, REPORTS, ROOT
from scorecard import BASE_ODDS, BASE_SCORE, PDO
from ecl import MAX_YEARS, SICR_FLOOR, SICR_MULTIPLE, hazard_curve, lgd_for, pd_frames, satellite, scalar

APP = ROOT / "app" / "data"
D_UNRATE = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
HPI = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10]
MODES = ["base", "blend", "downturn"]


def ecl_grid():
    fit, _, _ = satellite()
    curve = hazard_curve()
    snaps = json.loads((GOLD / "_snapshots_summary.json").read_text())
    prepay = float(np.mean([p["prepay_rate_12m"] for p in snaps[-3:]]))
    b = pd.read_parquet(GOLD / f"book_{BOOK_DATES[-1][:7]}.parquet")
    pd12, pd0 = pd_frames(b)
    stage3 = (b.dq_now >= 3).values
    sicr = ((b.dq_now >= 1) | b.forbearance_now.fillna(False) | b.modified_now.fillna(False) | b.prior_default.fillna(False)
            | ((pd12 >= SICR_MULTIPLE * pd0) & (pd12 >= SICR_FLOOR))).values
    stage = np.where(stage3, 3, np.where(sicr, 2, 1))
    rem = np.maximum((b.orig_term - b.age).values / 12.0, 0.5)
    r = (b.cur_rate.fillna(b.orig_rate) / 100.0).values
    upb = b.upb.values
    rows = []
    for h in HPI:
        p_h = pd_frames(b, h)[0] if h else pd12
        for mode in MODES:
            lgd = lgd_for(b, h, mode)
            for du in D_UNRATE:
                k1 = scalar(fit, du)
                k2 = np.sqrt(k1)
                p1 = np.clip(p_h * k1, 0, 0.999)
                el12 = p1 * lgd * upb / (1 + r) ** 0.5
                life, surv = np.zeros(len(b)), np.ones(len(b))
                for t in range(1, MAX_YEARS + 1):
                    k = k1 if t == 1 else (k2 if t == 2 else 1.0)
                    pt = np.clip(p_h * curve[t - 1] * k, 0, 0.999)
                    ead = upb * np.clip(1 - (t - 0.5) / rem, 0, 1)
                    life += np.where(rem > t - 1, surv * pt * lgd * ead / (1 + r) ** (t - 0.5), 0)
                    surv = surv * (1 - pt) * (1 - prepay)
                ecl = np.where(stage == 3, lgd * upb, np.where(stage == 2, life, el12))
                for s in (1, 2, 3):
                    m = stage == s
                    rows.append({"d_unrate": du, "hpi": h, "lgd_mode": mode, "stage": s, "ecl": float(ecl[m].sum()),
                                 "upb": float(upb[m].sum()), "loans": int(m.sum()),
                                 "pd12": float(p1[m].mean()), "lgd": float(np.average(lgd[m], weights=upb[m]))})
        print("hpi", h, flush=True)
    return pd.DataFrame(rows)


def build():
    APP.mkdir(parents=True, exist_ok=True)
    for name in ["pd_model", "lgd_model", "ecl"]:
        shutil.copy(REPORTS / f"{name}.json", APP / f"{name}.json")
    shutil.copy(REPORTS / "scorecard_points.csv", APP / "scorecard_points.csv")
    sc = joblib.load(MODELS / "pd_scorecard.joblib")
    factor = PDO / np.log(2)
    meta = {"intercept": float(sc.lr.intercept_[0]), "factor": float(factor),
            "offset": float(BASE_SCORE - factor * np.log(BASE_ODDS)), "pdo": PDO, "base_score": BASE_SCORE,
            "base_odds": BASE_ODDS,
            "features": {c: {"coef": float(b), "edges": [float(x) for x in sc.edges.get(c, [])],
                             "woe": {str(k): float(v) for k, v in sc.woe[c].items()}, "iv": float(sc.iv[c]),
                             "kind": "num" if c in sc.edges else "cat"}
                         for c, b in zip(sc.num + sc.cat, sc.lr.coef_[0])}}
    (APP / "scorecard.json").write_text(json.dumps(meta, indent=1))
    con = duckdb.connect()
    con.execute(f"COPY (SELECT * FROM '{GOLD}/vintage_curves.parquet' WHERE age % 3 = 0) TO '{APP}/vintage_curves.parquet' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT vintage, count(*) loans, sum(orig_upb) orig_upb, avg(fico) fico, avg(ltv) ltv, avg(dti) dti,
                    avg(orig_rate) orig_rate, avg((default_period IS NOT NULL)::INT) default_rate,
                    avg((termination = 'loss')::INT) loss_rate, avg((termination = 'prepaid')::INT) prepaid_rate,
                    avg(CASE WHEN default_period IS NOT NULL THEN cured::INT END) cure_rate,
                    avg(CASE WHEN default_period IS NOT NULL THEN default_in_forbearance::INT END) default_in_forbearance,
                    median(lgd) median_severity, sum(CASE WHEN termination = 'loss' THEN actual_loss END) total_loss
                    FROM '{GOLD}/loan_outcomes.parquet' GROUP BY 1 ORDER BY 1) TO '{APP}/vintages.parquet' (FORMAT parquet)""")
    # calibration by score band on the out-of-time snapshots
    con.execute(f"""COPY (SELECT year(snapshot) AS year, LEAST(GREATEST(floor(score / 20) * 20, 520), 760) AS score_band,
                    count(*) loans, avg(default_12m::INT) observed, avg(pd_scorecard) pd_scorecard, avg(pd_gbm) pd_gbm
                    FROM '{GOLD}/pd_scores.parquet' GROUP BY 1, 2 ORDER BY 1, 2) TO '{APP}/score_bands.parquet' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT state, count(*) loans, sum(upb) upb, sum(ecl) ecl, avg(pd12) pd12, avg(mtm_ltv) mtm_ltv
                    FROM '{GOLD}/ecl_current.parquet' GROUP BY 1 HAVING count(*) >= 200 ORDER BY 1) TO '{APP}/ecl_by_state.parquet' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT vintage, stage, count(*) loans, sum(upb) upb, sum(ecl) ecl
                    FROM '{GOLD}/ecl_current.parquet' GROUP BY 1, 2 ORDER BY 1, 2) TO '{APP}/ecl_by_vintage.parquet' (FORMAT parquet)""")
    g = ecl_grid()
    g.to_parquet(APP / "ecl_grid.parquet", index=False)
    print(sorted(p.name for p in APP.iterdir()))


if __name__ == "__main__":
    build()
