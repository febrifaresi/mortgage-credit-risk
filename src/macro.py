"""Macro inputs: FHFA all-transactions house price index by state (quarterly) and US unemployment (monthly).

Silver outputs:
  hpi_state.parquet  state, quarter start date, hpi (index), plus a US series ("US") = average of the
                     state indices weighted by each state's share of this sample's origination balance
  unrate.parquet     month, unemployment rate (%)
Loans in territories without an FHFA state index (PR, GU, VI) use the US series.
"""
import duckdb
import pandas as pd

from config import RAW, SILVER


def build() -> dict:
    h = pd.read_csv(RAW / "hpi_at_state.csv", header=None, names=["state", "year", "qtr", "hpi"])
    h["quarter"] = pd.to_datetime(dict(year=h.year, month=(h.qtr - 1) * 3 + 1, day=1))
    w = duckdb.sql(f"SELECT state, sum(orig_upb) w FROM '{SILVER}/loans.parquet' GROUP BY 1").df()
    hw = h.merge(w, on="state", how="left").fillna({"w": 0})
    us = (hw.groupby("quarter").apply(lambda g: (g.hpi * g.w).sum() / g.w.sum(), include_groups=False)
          .rename("hpi").reset_index().assign(state="US"))
    out = pd.concat([h[["state", "quarter", "hpi"]], us[["state", "quarter", "hpi"]]], ignore_index=True)
    out.to_parquet(SILVER / "hpi_state.parquet", index=False)
    u = pd.read_csv(RAW / "UNRATE.csv")
    u.columns = ["month", "unrate"]
    u["month"] = pd.to_datetime(u["month"])
    u.to_parquet(SILVER / "unrate.parquet", index=False)
    res = {"hpi_states": int(h.state.nunique()), "hpi_first": str(h.quarter.min().date()),
           "hpi_last": str(h.quarter.max().date()), "unrate_last": str(u.month.max().date()),
           "us_hpi_change_2006q2_2011q4": float(us.set_index("quarter").hpi[pd.Timestamp("2011-10-01")]
                                                / us.set_index("quarter").hpi[pd.Timestamp("2006-04-01")] - 1)}
    print(res)
    return res


if __name__ == "__main__":
    build()
