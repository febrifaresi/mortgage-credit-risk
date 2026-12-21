"""Gold: the 12-month PD modelling table, one row per performing loan per December snapshot.

At each snapshot s (December 2007 ... December 2024) a loan enters if it is reported that month, is not
terminated and is less than 90 days past due. The target is default (90+ days past due, REO acquired or a
loss-type zero-balance code) in months s+1 ... s+12. Loans that prepay in the window count as non-defaults.

Features use only information known at s:
  origination: FICO, DTI, LTV, CLTV, MI, rate, term, purpose, occupancy, channel, property type, units,
               borrowers, first-time buyer, state, loan size
  behaviour:   loan age, months past due now, number of 30+ months and worst status in the last 12 months,
               earlier default that cured, modification, forbearance now, share of the balance repaid
  collateral:  mark-to-market LTV = current balance / (original value x state house-price index now /
               index at origination), FHFA all-transactions index; US index for territories
  market:      rate gap = loan rate - average rate on new loans in the 3 months to s (from this sample);
               a positive gap means the borrower pays above market but could not refinance
"""
import json

import duckdb

from config import BOOK_DATES, DEFAULT_DPD, GOLD, SILVER, SNAPSHOTS, ZB_LOSS


def build() -> dict:
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    loss = "(" + ",".join(f"'{c}'" for c in ZB_LOSS) + ")"
    # market rate proxy: mean note rate of loans whose first payment falls in each month
    con.execute(f"""CREATE TEMP TABLE mkt AS
        SELECT first_pay_date AS m, avg(orig_rate) AS rate, count(*) AS n
        FROM '{SILVER}/loans.parquet' GROUP BY 1""")
    con.execute(f"COPY mkt TO '{GOLD}/market_rate.parquet' (FORMAT parquet)")
    con.execute(f"CREATE TEMP TABLE o AS SELECT loan_id, default_period FROM '{GOLD}/loan_outcomes.parquet'")
    con.execute(f"CREATE TEMP TABLE hpi AS SELECT * FROM '{SILVER}/hpi_state.parquet'")
    # house-price index at origination (quarter of the month before the first payment), state or US fallback
    con.execute(f"""CREATE TEMP TABLE lh AS
        SELECT l.loan_id, coalesce(hs.hpi, hu.hpi) AS hpi_orig, CASE WHEN hs.hpi IS NULL THEN 'US' ELSE l.state END AS hpi_state
        FROM '{SILVER}/loans.parquet' l
        LEFT JOIN hpi hs ON hs.state = l.state AND hs.quarter = date_trunc('quarter', l.first_pay_date - INTERVAL 1 MONTH)
        LEFT JOIN hpi hu ON hu.state = 'US' AND hu.quarter = date_trunc('quarter', l.first_pay_date - INTERVAL 1 MONTH)""")
    parts = []

    def write(s, out, include_defaulted=False):
        keep = "" if include_defaulted else f"AND coalesce(n_dq, 0) < {DEFAULT_DPD}"
        con.execute(f"""
        COPY (
          WITH w AS (
            SELECT * FROM '{SILVER}/perf_*.parquet'
            WHERE period BETWEEN DATE '{s}' - INTERVAL 11 MONTH AND DATE '{s}' + INTERVAL 12 MONTH),
          now AS (SELECT *, dq_num AS n_dq FROM w WHERE period = DATE '{s}' AND zb_code IS NULL AND upb > 0),
          hist AS (SELECT loan_id, sum((dq_num >= 1)::INT) AS n30_12m, max(dq_num) AS worst_12m,
                          bool_or(modified) AS modified_12m
                   FROM w WHERE period <= DATE '{s}' GROUP BY 1),
          fut AS (SELECT loan_id,
                         bool_or(dq_num >= {DEFAULT_DPD} OR zb_code IN {loss}) AS default_12m,
                         bool_or(zb_code = '01') AS prepaid_12m
                  FROM w WHERE period > DATE '{s}' GROUP BY 1),
          m AS (SELECT avg(rate) AS mkt_rate FROM mkt WHERE m BETWEEN DATE '{s}' - INTERVAL 2 MONTH AND DATE '{s}')
          SELECT DATE '{s}' AS snapshot, n.loan_id, l.vintage,
                 l.fico, l.dti, l.ltv, l.cltv, l.mi_pct, l.orig_rate, l.orig_term, l.orig_upb, l.purpose, l.occupancy,
                 l.channel, l.property_type, l.units, l.n_borrowers, l.first_time_buyer, l.state,
                 n.age, coalesce(n.dq_num, 0) AS dq_now, n.forbearance AS forbearance_now, n.modified AS modified_now,
                 n.rate AS cur_rate, n.upb, n.upb / l.orig_upb AS upb_ratio, n.eltv,
                 h.n30_12m, coalesce(h.worst_12m, 0) AS worst_12m, h.modified_12m,
                 (o.default_period IS NOT NULL AND o.default_period <= DATE '{s}') AS prior_default,
                 n.rate - (SELECT mkt_rate FROM m) AS rate_gap,
                 (SELECT mkt_rate FROM m) AS mkt_rate,
                 hn.hpi / lh.hpi_orig - 1 AS hpi_change,
                 100 * n.upb / (l.orig_upb / (l.ltv / 100.0) * hn.hpi / lh.hpi_orig) AS mtm_ltv,
                 coalesce(f.default_12m, false) AS default_12m, coalesce(f.prepaid_12m, false) AS prepaid_12m
          FROM (SELECT * FROM now WHERE true {keep}) n
          JOIN '{SILVER}/loans.parquet' l USING (loan_id)
          LEFT JOIN hist h USING (loan_id)
          LEFT JOIN fut f USING (loan_id)
          LEFT JOIN o USING (loan_id)
          LEFT JOIN lh USING (loan_id)
          LEFT JOIN hpi hn ON hn.state = lh.hpi_state AND hn.quarter = date_trunc('quarter', DATE '{s}')
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")

    for s in SNAPSHOTS:
        out = GOLD / f"snap_{s[:4]}.parquet"
        write(s, out)
        r = con.execute(f"SELECT count(*), avg(default_12m::INT), avg(prepaid_12m::INT) FROM '{out}'").fetchone()
        parts.append({"snapshot": s, "loans": r[0], "default_rate_12m": r[1], "prepay_rate_12m": r[2]})
        print(parts[-1], flush=True)
    # reporting books for the ECL: every active loan, defaulted ones included (stage 3)
    for s in BOOK_DATES:
        write(s, GOLD / f"book_{s[:7]}.parquet", include_defaulted=True)
    (GOLD / "_snapshots_summary.json").write_text(json.dumps(parts, indent=1, default=float))
    return {"snapshots": parts}


if __name__ == "__main__":
    build()
