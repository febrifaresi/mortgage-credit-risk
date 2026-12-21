"""Paths, file layout and fixed choices for the Freddie Mac credit-risk project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
SEED = 20261221

VINTAGES = list(range(2005, 2027))
LAST_PERIOD = "2026-06-01"          # performance is disclosed through June 2026 (release R48)

# Origination file (31 pipe-separated fields, no header) -> short names.
ORIG_COLS = [
    "fico", "first_pay", "first_time_buyer", "maturity", "msa", "mi_pct", "units", "occupancy", "cltv", "dti",
    "orig_upb", "ltv", "orig_rate", "channel", "ppm", "product", "state", "property_type", "zip3", "loan_id",
    "purpose", "orig_term", "n_borrowers", "seller", "super_conforming", "pre_relief_id", "program",
    "relief_refi", "valuation_method", "interest_only", "mi_cancel",
]
# Performance file (35 fields). Recoveries are stored as negative numbers and actual_loss is positive
# for a loss: actual_loss = zb_removal_upb + delinquent_interest + expenses + mi_rec + nsp + non_mi_rec.
PERF_COLS = [
    "loan_id", "period", "upb", "dq", "age", "remaining", "defect_date", "mod_flag", "zb_code", "zb_date",
    "rate", "deferred_upb", "ddlpi", "mi_rec", "nsp", "non_mi_rec", "expenses", "legal", "maintenance",
    "taxes_ins", "misc_exp", "actual_loss", "mod_cost_cum", "step_mod", "deferral", "eltv", "zb_removal_upb",
    "delinquent_interest", "disaster", "assistance", "mod_cost_month", "ib_upb", "x33", "servicer", "x35",
]
PERF_KEEP = ["loan_id", "period", "upb", "dq", "age", "mod_flag", "zb_code", "zb_date", "rate", "deferred_upb",
             "mi_rec", "nsp", "non_mi_rec", "expenses", "actual_loss", "eltv", "zb_removal_upb",
             "delinquent_interest", "disaster", "assistance", "deferral"]

# Missing-value sentinels in the origination file
SENTINELS = {"fico": 9999, "dti": 999, "ltv": 999, "cltv": 999, "mi_pct": 999, "n_borrowers": 99}

# Zero-balance codes: 01 prepaid or matured, 02 third-party sale, 03 short sale, 09 REO disposition,
# 15 non-performing note sale, 16 re-performing loan sale, 96 repurchase. 02/03/09/15 end in a credit loss event.
ZB_LOSS = ("02", "03", "09", "15")
DEFAULT_DPD = 3                     # default = 90+ days past due (3 missed payments), REO acquired, or a loss ZB
PD_HORIZON_M = 12

# Snapshots for the 12-month PD model (each December); outcome window = next 12 months.
SNAPSHOTS = [f"{y}-12-01" for y in range(2007, 2025)]
TRAIN_LAST_SNAPSHOT = "2015-12-01"  # train on snapshots up to here (outcomes to Dec 2016)
OOT_FIRST_SNAPSHOT = "2016-12-01"   # out-of-time test from here (includes the COVID shock)

# Reporting dates for the ECL: pre-crisis and pre-COVID back-tests, and the latest year end.
BOOK_DATES = ["2007-12-01", "2019-12-01", "2025-12-01"]
