# Data notes

What the Freddie Mac files contain, what was surprising in them, and how the pipeline handles it.

## Layers

| Layer | Where | What |
|---|---|---|
| raw | `data/raw/*.zip`, `*.csv` | the downloads, unchanged (not in git) |
| bronze | `data/bronze/{orig,perf}_YYYY.parquet` | the pipe-delimited text as typed parquet, one pair per vintage, SHA-256 of each zip in `_manifest.json` |
| silver | `data/silver/loans.parquet`, `perf_YYYY.parquet`, `hpi_state.parquet`, `unrate.parquet` | sentinels to null, delinquency status to a number, flags to booleans, macro series tidy |
| gold | `data/gold/` | one row per loan with its outcome; vintage curves; December snapshots 2007-2024; books at Dec 2007, 2019, 2025; PD scores; defaults with LGD; ECL per loan |
| app | `app/data/` | aggregates only (~100 KB): this is all that leaves the machine |

DuckDB does the heavy lifting; nothing loads 59.5 million rows into pandas.

## Origination file (31 fields)

* Sentinels: FICO 9999, DTI / LTV / CLTV / MI % 999, number of borrowers 99 → null. Tested: no value of 999 or more survives.
* **LTV above 105 is real.** HARP relief refinances (2009-2018) allowed loans on underwater homes; the maximum in the sample is 684. They are kept.
* The servicer field is absent from this release of the sample; seller name is present.
* The 2026 vintage has 25,000 loans (half a year) and at most six months of performance.

## Performance file (35 fields)

* 59,511,736 loan-months across 1,075,000 loans; one terminal record per loan (tested).
* Delinquency status: `0`…`n` payments behind, `RA` = REO acquired (coded 99), `XX` = unknown (null).
* **Recoveries are stored as negative numbers.** Actual loss = zero-balance removal UPB + delinquent accrued interest + expenses + MI recoveries + net sale proceeds + non-MI recoveries, which matches the file's own actual-loss field (tested).
* Some loans report a month or two before their first scheduled payment date. The no-look-ahead test allows the first payment up to two months after the snapshot.
* Forbearance and modification flags are blank when not applicable; they are coalesced to false in silver, otherwise `default_in_forbearance` comes out null for most defaults.

## Outcomes

| | 2005-2007 vintages | 2016-2019 vintages |
|---|---|---|
| ever 90+ days past due | 11-16.5 % | 4.7-5.9 % |
| of which cured | about 50 % | 94-97 % |
| of which in forbearance at default | about 2 % | 74-84 % |
| severity when liquidated | 47-56 % | 7-11 % |

This is the single most important fact in the data: a default stopped meaning a loss. It drives the two-part LGD and the separate crisis LGD.

## Macro

* FHFA all-transactions index, quarterly, by state. A national series is built by weighting states by origination balance in the sample; it falls 21.8 % from 2006Q2 to 2011Q4.
* BLS unemployment rate, monthly, seasonally adjusted. Each December snapshot gets the change over the following 12 months.
* House-price changes are joined by state and quarter to compute mark-to-market LTV at every snapshot and at default.

## Licence

Freddie Mac allows free non-commercial use of the dataset but restricts redistribution. The repository therefore contains code, fitted models, reports and aggregates, never loan-level rows. To reproduce, download the samples yourself (free account) and run `python run_all.py`.
