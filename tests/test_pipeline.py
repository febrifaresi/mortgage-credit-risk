"""Data tests for bronze, silver and gold. Run after the pipeline stages."""
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import BRONZE, GOLD, SILVER, SNAPSHOTS, VINTAGES  # noqa: E402

con = duckdb.connect()
q = lambda sql: con.execute(sql).fetchall()  # noqa: E731


def test_bronze_manifest_covers_every_vintage():
    man = json.loads((BRONZE / "_manifest.json").read_text())
    assert [f["file"] for f in man["files"]] == [f"sample_{y}.zip" for y in VINTAGES]
    assert all(len(f["sha256"]) == 64 for f in man["files"])
    assert sum(f["orig_rows"] for f in man["files"]) == 1_075_000


def test_loans_unique_and_vintage_matches_file():
    n, d = q(f"SELECT count(*), count(DISTINCT loan_id) FROM '{SILVER}/loans.parquet'")[0]
    assert n == d == 1_075_000
    bad = q(f"""SELECT count(*) FROM '{SILVER}/perf_*.parquet' p JOIN '{SILVER}/loans.parquet' l USING (loan_id)
               WHERE p.vintage <> l.vintage""")[0][0]
    assert bad == 0


def test_loan_months_unique_and_complete():
    n, dup = q(f"""SELECT (SELECT count(*) FROM '{SILVER}/perf_*.parquet'),
                          (SELECT count(*) FROM (SELECT loan_id, period FROM '{SILVER}/perf_*.parquet' GROUP BY 1, 2 HAVING count(*) > 1))""")[0]
    assert n == 59_511_736 and dup == 0


def test_sentinels_removed():
    fico_max, dti_max, ltv_max = q(f"SELECT max(fico), max(dti), max(ltv) FROM '{SILVER}/loans.parquet'")[0]
    # LTV above 105 is real: relief-refinance (HARP) loans could exceed 125 %
    assert fico_max <= 850 and dti_max <= 65 and ltv_max < 999


def test_one_terminal_record_per_loan():
    bad = q(f"""SELECT count(*) FROM (SELECT loan_id FROM '{SILVER}/perf_*.parquet' WHERE zb_code IS NOT NULL
               GROUP BY 1 HAVING count(*) > 1)""")[0][0]
    assert bad == 0


def test_loss_identity_on_liquidations():
    """actual_loss = removed UPB + delinquent interest + expenses + recoveries (recoveries are negative)."""
    gap = q(f"""SELECT quantile_cont(abs(actual_loss - (zb_removal_upb + coalesce(delinquent_interest, 0) + coalesce(expenses, 0)
                    + coalesce(mi_rec, 0) + coalesce(nsp, 0) + coalesce(non_mi_rec, 0))), 0.5)
               FROM '{SILVER}/perf_*.parquet' WHERE zb_code IN ('02','03','09','15') AND actual_loss IS NOT NULL""")[0][0]
    assert gap < 1.0


def test_outcomes_default_before_termination():
    bad = q(f"""SELECT count(*) FROM '{GOLD}/loan_outcomes.parquet'
               WHERE default_period IS NOT NULL AND zb_date IS NOT NULL AND default_period > zb_date""")[0][0]
    assert bad == 0
    lgd = q(f"SELECT min(lgd), max(lgd) FROM '{GOLD}/loan_outcomes.parquet'")[0]
    assert lgd[0] >= 0 and lgd[1] <= 1.5


@pytest.mark.parametrize("s", SNAPSHOTS[::4])
def test_snapshot_rows_are_performing_and_unique(s):
    f = GOLD / f"snap_{s[:4]}.parquet"
    n, d, mx = q(f"SELECT count(*), count(DISTINCT loan_id), max(dq_now) FROM '{f}'")[0]
    assert n == d and mx <= 2


def test_snapshot_features_use_no_future():
    """Every loan in a snapshot was originated by then (first payment at most two months later; performance
    reporting starts in the origination month), and a prior default is never after the snapshot."""
    for s in SNAPSHOTS[::6]:
        f = GOLD / f"snap_{s[:4]}.parquet"
        bad = q(f"""SELECT count(*) FROM '{f}' x JOIN '{GOLD}/loan_outcomes.parquet' o USING (loan_id)
                   WHERE o.first_pay_date > x.snapshot + INTERVAL 2 MONTH OR (x.prior_default AND o.default_period > x.snapshot)""")[0][0]
        assert bad == 0


def test_mtm_ltv_moves_with_prices():
    m = pd.DataFrame(q(f"""SELECT year(snapshot), avg(mtm_ltv / ltv * 1.0 / upb_ratio) FROM '{GOLD}/snap_*.parquet'
                          GROUP BY 1 ORDER BY 1"""), columns=["y", "r"]).set_index("y")["r"]
    assert m[2011] > m[2006 + 1] and m[2021] < m[2011]     # prices fell to 2011, rose after
