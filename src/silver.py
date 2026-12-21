"""Silver: typed loans (one row per loan) and loan-months (one row per loan per month).

Loans: sentinels (FICO 9999, DTI/LTV/CLTV/MI 999, borrowers 99) become missing; vintage = the sample file's
origination year; first payment date parsed.
Loan-months: dates parsed; dq_num = months past due (RA, REO acquired, = 99; XX, unknown, = missing); flags for modification,
forbearance (borrower assistance F), disaster delinquency; money fields as doubles.
"""
import json

import duckdb

from config import BRONZE, SENTINELS, SILVER, VINTAGES


def build() -> dict:
    SILVER.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    orig = ", ".join(f"'{BRONZE}/orig_{y}.parquet'" for y in VINTAGES)
    nullif = lambda c, t: f"NULLIF(TRY_CAST({c} AS {t}), {SENTINELS[c]}) AS {c}" if c in SENTINELS else f"TRY_CAST({c} AS {t}) AS {c}"  # noqa: E731
    con.execute(f"""
    COPY (
      SELECT loan_id,
             CAST(regexp_extract(filename, 'orig_([0-9]+)[.]parquet', 1) AS INT) AS vintage,
             CAST(substr(loan_id, 5, 1) AS INT) AS orig_quarter,
             strptime(first_pay, '%Y%m')::DATE AS first_pay_date,
             {nullif('fico', 'INT')}, {nullif('dti', 'INT')}, {nullif('ltv', 'INT')}, {nullif('cltv', 'INT')},
             {nullif('mi_pct', 'INT')}, {nullif('n_borrowers', 'INT')},
             TRY_CAST(orig_upb AS DOUBLE) AS orig_upb, TRY_CAST(orig_rate AS DOUBLE) AS orig_rate,
             TRY_CAST(orig_term AS INT) AS orig_term, TRY_CAST(units AS INT) AS units,
             NULLIF(first_time_buyer, '9') AS first_time_buyer, occupancy, channel, purpose, property_type,
             state, zip3, msa, seller, product, super_conforming, program, relief_refi, valuation_method
      FROM read_parquet([{orig}], filename=true)
    ) TO '{SILVER}/loans.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    money = ["upb", "deferred_upb", "mi_rec", "nsp", "non_mi_rec", "expenses", "actual_loss", "zb_removal_upb",
             "delinquent_interest", "rate"]
    for y in VINTAGES:
        con.execute(f"""
        COPY (
          SELECT loan_id, {y} AS vintage,
                 strptime(period, '%Y%m')::DATE AS period,
                 TRY_CAST(age AS INT) AS age,
                 dq,
                 CASE WHEN dq = 'RA' THEN 99 ELSE TRY_CAST(dq AS INT) END AS dq_num,
                 coalesce(mod_flag IN ('Y', 'P'), false) AS modified,
                 coalesce(assistance = 'F', false) AS forbearance,
                 assistance AS assistance,
                 coalesce(disaster = 'Y', false) AS disaster,
                 deferral IS NOT NULL AS deferral,
                 zb_code,
                 TRY_STRPTIME(zb_date, '%Y%m')::DATE AS zb_date,
                 NULLIF(TRY_CAST(eltv AS INT), 999) AS eltv,
                 {", ".join(f"TRY_CAST({c} AS DOUBLE) AS {c}" for c in money)}
          FROM '{BRONZE}/perf_{y}.parquet'
        ) TO '{SILVER}/perf_{y}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    stats = con.execute(f"""
      SELECT (SELECT count(*) FROM '{SILVER}/loans.parquet'),
             (SELECT count(DISTINCT loan_id) FROM '{SILVER}/loans.parquet'),
             (SELECT count(*) FROM '{SILVER}/perf_*.parquet'),
             (SELECT count(*) FROM (SELECT loan_id, period FROM '{SILVER}/perf_*.parquet' GROUP BY 1, 2 HAVING count(*) > 1)),
             (SELECT count(*) FROM '{SILVER}/perf_*.parquet' WHERE dq_num IS NULL),
             (SELECT min(period) FROM '{SILVER}/perf_*.parquet'), (SELECT max(period) FROM '{SILVER}/perf_*.parquet'),
             (SELECT count(*) FROM '{SILVER}/loans.parquet' WHERE fico IS NULL),
             (SELECT count(*) FROM '{SILVER}/loans.parquet' WHERE dti IS NULL),
             (SELECT count(*) FROM '{SILVER}/loans.parquet' l WHERE NOT EXISTS
                 (SELECT 1 FROM '{SILVER}/perf_*.parquet' p WHERE p.loan_id = l.loan_id))
    """).fetchone()
    keys = ["loans", "distinct_loans", "loan_months", "duplicate_loan_months", "dq_unparsed", "first_period",
            "last_period", "fico_missing", "dti_missing", "loans_without_performance"]
    out = dict(zip(keys, map(str, stats)))
    (SILVER / "_summary.json").write_text(json.dumps(out, indent=1))
    print(out)
    return out


if __name__ == "__main__":
    build()
