"""Tests for the PD, LGD and ECL results. Run after the model stages."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import GOLD, MODELS, REPORTS  # noqa: E402

PD = json.loads((REPORTS / "pd_model.json").read_text())
LGD = json.loads((REPORTS / "lgd_model.json").read_text())
ECL = json.loads((REPORTS / "ecl.json").read_text())


def test_pd_out_of_time_ranking():
    oot = [r for r in PD["by_snapshot"] if r["set"] == "out-of-time" and r["snapshot"] != "2019-12-01"]
    assert all(r["pd_scorecard_gini"] > 0.65 for r in oot)
    assert all(r["pd_gbm_gini"] >= r["pd_scorecard_gini"] - 0.02 for r in oot)


def test_pd_covid_break_is_recorded():
    c = next(r for r in PD["by_snapshot"] if r["snapshot"] == "2019-12-01")
    assert c["observed_dr"] > 3 * c["pd_scorecard_mean_pd"] and c["pd_scorecard_gini"] < 0.5


def test_train_and_test_do_not_overlap():
    assert PD["train"][1] < PD["oot"][0]


def test_saved_scorecard_reproduces_scores():
    from pd_model import CAT, FLAG, NUM, load
    sc = joblib.load(MODELS / "pd_scorecard.joblib")
    d = load()
    d = d[d.snapshot == pd.Timestamp("2022-12-01")].head(2000)
    s = pd.read_parquet(GOLD / "pd_scores.parquet", columns=["snapshot", "loan_id", "pd_scorecard"])
    s = s[s.snapshot == pd.Timestamp("2022-12-01")].set_index("loan_id").loc[d.loan_id, "pd_scorecard"].values
    assert abs(sc.predict_proba(d[NUM + FLAG + CAT]) - s).max() < 1e-9


def test_lgd_rises_with_ltv_in_both_eras():
    b = pd.DataFrame(LGD["by_ltv_band"])
    for era, g in b.groupby("era"):
        v = g.set_index("ltv_band").loc[["<60", "60-80", "80-100", "100-120"], "lgd_given_default"].values
        assert all(v[i] < v[i + 1] for i in range(len(v) - 1)), era


def test_ecl_ordering_and_weights():
    sc = ECL["current"]["scenarios"]
    assert abs(sum(v["weight"] for v in sc.values()) - 1) < 1e-9
    assert sc["upside"]["ecl"] < sc["base"]["ecl"] < sc["downside"]["ecl"] < sc["severe"]["ecl"]
    st = {r["stage"]: r["coverage"] for r in ECL["current"]["by_stage"]}
    assert st[1] < st[2] < st[3]
    w = sum(v["weight"] * v["ecl"] for v in sc.values())
    assert abs(w - ECL["current"]["weighted_ecl"]) / w < 1e-6


def test_backtest_2007_within_factor_two():
    bt = next(b for b in ECL["backtests"] if b["date"] == "2007-12-01")
    r = bt["el12"]["as_happened"] / bt["realised"]["eventual_loss"]
    assert 0.5 < r < 2.0
