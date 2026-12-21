"""Gold: one row per loan with its lifetime outcome, and vintage default curves.

Default (regulatory style) = first month with 90+ days past due, REO acquired, or a loss-type zero-balance code.
A default "cures" if the loan is later reported current again. Loss severity (LGD) is measured on terminations
with a loss code: actual_loss / UPB in the month of default (exposure at default), floored at 0 and capped at 150 %
(lgd_raw keeps the uncapped ratio). Loans whose exposure at default is under 1,000 dollars are left out.
"""
import json

import duckdb

from config import DEFAULT_DPD, GOLD, SILVER, ZB_LOSS


def build() -> dict:
    GOLD.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    loss = "(" + ",".join(f"'{c}'" for c in ZB_LOSS) + ")"
    con.execute(f"""
    CREATE TEMP TABLE p AS SELECT * FROM '{SILVER}/perf_*.parquet';
    CREATE TEMP TABLE dflt AS
      SELECT loan_id, min(period) AS default_period
      FROM p WHERE dq_num >= {DEFAULT_DPD} OR zb_code IN {loss} GROUP BY 1;
    CREATE TEMP TABLE last AS
      SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY loan_id ORDER BY period DESC) rn FROM p) WHERE rn = 1;
    CREATE TEMP TABLE agg AS
      SELECT loan_id, count(*) AS months_observed, min(period) AS first_period, max(period) AS last_period,
             bool_or(modified) AS ever_modified, bool_or(forbearance) AS ever_forbearance,
             bool_or(dq_num >= 1) AS ever_30, bool_or(dq_num >= 2) AS ever_60
      FROM p GROUP BY 1;
    COPY (
      SELECT l.*, a.months_observed, a.first_period, a.last_period, a.ever_modified, a.ever_forbearance,
             a.ever_30, a.ever_60,
             d.default_period,
             date_diff('month', l.first_pay_date, d.default_period) + 1 AS default_age,
             (pd.forbearance OR pd.disaster) AS default_in_forbearance,
             pd.upb AS upb_at_default,
             EXISTS (SELECT 1 FROM p q WHERE q.loan_id = l.loan_id AND q.period > d.default_period AND q.dq_num = 0) AS cured,
             z.zb_code, z.zb_date,
             CASE WHEN z.zb_code IS NULL THEN 'active' WHEN z.zb_code = '01' THEN 'prepaid'
                  WHEN z.zb_code IN {loss} THEN 'loss' WHEN z.zb_code = '16' THEN 'reperforming_sale'
                  WHEN z.zb_code = '96' THEN 'repurchase' ELSE 'other' END AS termination,
             z.actual_loss, z.zb_removal_upb, z.delinquent_interest, z.expenses, z.nsp, z.mi_rec, z.non_mi_rec,
             CASE WHEN z.zb_code IN {loss} AND z.actual_loss IS NOT NULL AND coalesce(pd.upb, z.zb_removal_upb) >= 1000
                  THEN z.actual_loss / coalesce(pd.upb, z.zb_removal_upb) END AS lgd_raw,
             CASE WHEN z.zb_code IN {loss} AND z.actual_loss IS NOT NULL AND coalesce(pd.upb, z.zb_removal_upb) >= 1000
                  THEN LEAST(GREATEST(z.actual_loss / coalesce(pd.upb, z.zb_removal_upb), 0), 1.5) END AS lgd,
             z.dq AS last_dq, z.upb AS last_upb
      FROM '{SILVER}/loans.parquet' l
      LEFT JOIN agg a USING (loan_id)
      LEFT JOIN dflt d USING (loan_id)
      LEFT JOIN p pd ON pd.loan_id = l.loan_id AND pd.period = d.default_period
      LEFT JOIN (SELECT * FROM last) z ON z.loan_id = l.loan_id AND z.zb_code IS NOT NULL
    ) TO '{GOLD}/loan_outcomes.parquet' (FORMAT parquet, COMPRESSION zstd);
    """)
    # vintage curves: cumulative default rate by loan age (months since first payment), up to the observable age
    con.execute(f"""
    COPY (
      WITH v AS (SELECT vintage, count(*) n, max(date_diff('month', first_pay_date, DATE '2026-06-01') + 1) max_age
                 FROM '{GOLD}/loan_outcomes.parquet' GROUP BY 1),
      ages AS (SELECT vintage, n, unnest(range(1, LEAST(max_age, 240) + 1)) AS age FROM v)
      SELECT a.vintage, a.age, a.n,
             (SELECT count(*) FROM '{GOLD}/loan_outcomes.parquet' o WHERE o.vintage = a.vintage AND o.default_age <= a.age) / a.n AS cum_default,
             (SELECT count(*) FROM '{GOLD}/loan_outcomes.parquet' o WHERE o.vintage = a.vintage AND o.default_age <= a.age
                 AND NOT o.cured) / a.n AS cum_default_uncured
      FROM ages a ORDER BY 1, 2
    ) TO '{GOLD}/vintage_curves.parquet' (FORMAT parquet)""")
    s = con.execute(f"""
      SELECT vintage, count(*) n, avg((default_period IS NOT NULL)::INT) dr, avg(CASE WHEN default_period IS NOT NULL THEN cured::INT END) cure,
             avg((termination = 'loss')::INT) loss_term, median(lgd) med_lgd, avg(lgd) mean_lgd,
             avg(CASE WHEN default_period IS NOT NULL THEN default_in_forbearance::INT END) dflt_forb
      FROM '{GOLD}/loan_outcomes.parquet' GROUP BY 1 ORDER BY 1""").df()
    print(s.round(4).to_string(index=False))
    tot = con.execute(f"SELECT count(*), count(default_period), count(lgd), avg(lgd), median(lgd) FROM '{GOLD}/loan_outcomes.parquet'").fetchone()
    out = {"loans": tot[0], "defaults": tot[1], "loss_terminations_with_lgd": tot[2], "mean_lgd": tot[3], "median_lgd": tot[4]}
    (GOLD / "_outcomes_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(out)
    return out


if __name__ == "__main__":
    build()
