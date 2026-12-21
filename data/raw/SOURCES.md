# Raw data sources

Save the browser downloads in this folder, unchanged. Raw files are **not** committed to GitHub
(Freddie Mac's terms allow free non-commercial use but restrict redistribution); only derived, aggregated results are.
`ingest_bronze.py` records a SHA-256 for every file in `data/bronze/_manifest.json`.

| File | Source | Terms | Content |
|---|---|---|---|
| `sample_2005.zip` … `sample_2026.zip` (22 files, 913 MB) | Freddie Mac Single-Family Loan-Level Dataset (SFLLD), release R48, via Clarity Data Intelligence (claritydownload.fmapps.freddiemac.com, SFLLD Data page). Requires a free Freddie Mac account. | Free for non-commercial, academic/research and limited use; redistribution restricted. See freddiemac.com/research/datasets/sf-loanlevel-dataset. | 50,000-loan sample per full vintage year (25,000 for the half-year 2026): origination file (31 fields) and monthly performance file (35 fields), performance through 30 Jun 2026. |
| `UNRATE.csv` (14 KB) | U.S. Bureau of Labor Statistics, unemployment rate, seasonally adjusted, via FRED (fred.stlouisfed.org/series/UNRATE), CSV download. | Public domain (BLS). | Monthly, Jan 1948 – Nov 2026. Columns `observation_date,UNRATE`. |
| `hpi_at_state.csv` (189 KB) | FHFA House Price Index, all-transactions, by state (fhfa.gov, HPI datasets, "All-Transactions Indexes: States"). | Public domain (U.S. government). | Quarterly, 1975Q1 – 2026Q3, 51 states incl. DC. No header: `state, year, quarter, index`. |

Not needed in the end: FRED `CSUSHPINSA` (Case-Shiller national) and `MORTGAGE30US` (30-year mortgage rate).
The state FHFA index drives the mark-to-market LTV, and the market rate at origination is measured from the
sample itself (mean note rate of loans whose first payment falls in each month), which `gold_snapshots.py` writes to `market_rate.parquet`.

| File | Bytes |
|---|---:|
| sample_2005.zip | 57,057,291 |
| sample_2006.zip | 47,914,434 |
| sample_2007.zip | 45,825,700 |
| sample_2008.zip | 36,923,529 |
| sample_2009.zip | 47,340,824 |
| sample_2010.zip | 52,152,912 |
| sample_2011.zip | 55,817,888 |
| sample_2012.zip | 71,004,689 |
| sample_2013.zip | 66,495,375 |
| sample_2014.zip | 53,736,839 |
| sample_2015.zip | 56,023,644 |
| sample_2016.zip | 55,627,770 |
| sample_2017.zip | 46,631,238 |
| sample_2018.zip | 34,427,349 |
| sample_2019.zip | 33,101,938 |
| sample_2020.zip | 43,560,997 |
| sample_2021.zip | 43,915,123 |
| sample_2022.zip | 34,704,355 |
| sample_2023.zip | 24,651,747 |
| sample_2024.zip | 16,843,435 |
| sample_2025.zip | 8,436,255 |
| sample_2026.zip | 1,386,012 |
