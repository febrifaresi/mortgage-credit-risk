# What would another 2008 cost a mortgage book today?

**Credit risk on 1.07 million Freddie Mac mortgages: PD scorecard, two-regime LGD and a PSAK 71 / IFRS 9 expected credit loss with stress scenarios, back-tested on the books of December 2007 and December 2019.**

[Live app](https://freddie-mortgage-risk.streamlit.app) · [Slides (PDF)](deck/mortgage-credit-risk.pdf) · [Model card](docs/model_card.md) · [Data notes](docs/data_notes.md) · [Notebooks](notebooks/)

![Python](https://img.shields.io/badge/python-3.11%2B-1E2B24) ![DuckDB](https://img.shields.io/badge/DuckDB-pipeline-1E2B24) ![tests](https://img.shields.io/badge/tests-21%20passing-1E2B24) ![Streamlit](https://img.shields.io/badge/app-Streamlit-B3261E)

---

## The answer

For the **345,080 loans still active in December 2025 ($81.6bn)**, the probability-weighted expected credit loss is **$130.5m, 0.16 % of the balance**. A 2008-style year (unemployment +4.5 points, house prices −15 %, crisis-era loss severity) takes it to **$557m, 4.3 times the provision**.

The book is cheap to provision because it is safe today: average mark-to-market LTV is under 50 % after a decade of rising prices, and most loans carry rates far below the market. The severe scenario is where that changes: PDs more than double and loss severity moves from the post-2012 pattern back to the crisis pattern.

| Scenario | Unemployment | House prices | LGD | Weight | ECL | Coverage |
|---|---:|---:|---|---:|---:|---:|
| upside | −0.3 pp | +5 % | base | 15 % | $28m | 0.03 % |
| base | +0.3 pp | +2 % | base | 45 % | $35m | 0.04 % |
| downside | +2.0 pp | −5 % | blend | 30 % | $183m | 0.22 % |
| severe | +4.5 pp | −15 % | downturn | 10 % | $557m | 0.68 % |
| **probability-weighted** | | | | | **$131m** | **0.16 %** |

| Stage | Loans | Balance | ECL | Coverage |
|---|---:|---:|---:|---:|
| 1 | 327,485 | $77.8bn | $64m | 0.08 % |
| 2 | 15,443 | $3.2bn | $39m | 1.22 % |
| 3 | 2,152 | $0.5bn | $28m | 5.10 % |

## Does it work on years it never saw?

The same machinery applied to past books, compared with the losses eventually booked on loans that defaulted in the following 12 months:

| Book | Macro that followed | Flat macro | As it happened | As it happened, crisis LGD | Realised |
|---|---|---:|---:|---:|---:|
| Dec 2007 | +2.3 pp, −10 % | $63m | **$172m** | $326m | **$171m** |
| Dec 2019 | +3.1 pp, +6 % | $51m | **$55m** | $193m | **$33m** |

December 2007 lands on the realised loss, but honestly by two errors that offset: twice as many defaults predicted as happened, and severity too low. December 2019 overstates because the COVID defaults were forbearance that cured.

![Back-test](reports/figures/fig6_backtest.png)

## What the data showed

**1. A default stopped meaning a loss.** The 2005-2007 vintages defaulted at 11-16.5 %; half cured and the rest lost about half the balance. The 2016-2019 vintages defaulted at 5-6 %, mostly in COVID forbearance, and 94-97 % cured.

![Vintage curves](reports/figures/fig1_vintage_curves.png)
![Default against loss](reports/figures/fig2_default_vs_loss.png)

**2. The PD model ranks well out of time, except for a pandemic.** A WoE scorecard (champion, Gini 0.72-0.78 per December out of time) against gradient boosting (challenger, 0.78-0.86), trained on December 2007-2015. December 2019 breaks both (Gini 0.44): observed default 4.1 % against 0.7 % predicted. Nothing in a borrower's file predicts COVID; that is the job of the macro scenarios.

![PD performance](reports/figures/fig3_pd_performance.png)

**3. A crisis LGD badly overstates modern losses, so the ECL keeps two.** A model fitted on 2005-2011 defaults predicts 46 % of modern defaults would be liquidated; 17 % were. Base LGD is fitted on defaults since 2012, downturn LGD on 2005-2011, and the scenario chooses. Both rise steeply with mark-to-market LTV.

![LGD by LTV](reports/figures/fig4_lgd_by_ltv.png)

**4. The macro link is the weakest piece, and it is stated.** log(observed / predicted default) = 0.108 + 0.195 × change in unemployment (p = 0.01, R² 0.35, 18 Decembers). Without December 2019 the slope is 0.06 and not significant.

![ECL scenarios](reports/figures/fig5_ecl_scenarios.png)

## Method

| Step | Detail |
|---|---|
| Data | Freddie Mac Single-Family Loan-Level Dataset R48, 50,000-loan sample per vintage 2005-2026: 1,075,000 loans, 59.5 million loan-months to June 2026. FHFA state house-price index; BLS unemployment via FRED. |
| Default | 90+ days past due, REO acquired, or short sale / third-party sale / REO disposition / note sale. |
| PD | Every performing loan each December 2007-2024; target default within 12 months. 25 features incl. SATO (rate spread at origination), payments behind, prior default, forbearance, and **mark-to-market LTV** from the state HPI. WoE scorecard: 600 points at 50:1, 20 points to double the odds. |
| LGD | P(liquidation given default) × severity (actual loss / balance at default, capped at 150 %). Base (2012+) and downturn (2005-2011) versions. |
| Staging | Stage 3: 90+ DPD. Stage 2: 30-89 DPD, forbearance, modification, prior default, or 12-month PD ≥ 3× origination PD and ≥ 1 %. Stage 1: the rest. |
| ECL | Stage 1: 12-month PD × LGD × EAD. Stage 2: lifetime, with a hazard term structure from 2009-2015 cohorts, 7.3 % prepayment a year, discounted at the loan rate. Stage 3: LGD × EAD. |
| Scenarios | Unemployment moves PD through the satellite; house prices move mark-to-market LTV, which feeds PD and LGD. Four weighted paths. |

## The app

Seven steps, styled as a continuous-form bank printout: the summary, vintages, PD model, LGD, a **scenario desk** (pick any unemployment and house-price path and an LGD regime; the ECL is re-read from a pre-computed grid over the real book), a **scorecard calculator** (score one loan by hand, with each feature's points), and notes. It reads only `app/data/`, about 100 KB of aggregates.

## Repository

```
├── run_all.py               # whole pipeline, stage by stage (--from, --only)
├── src/
│   ├── config.py            # paths, column layouts, sentinels, snapshot dates
│   ├── ingest_bronze.py     # zip → parquet + SHA-256 manifest
│   ├── silver.py            # typed loans and loan-months
│   ├── macro.py             # FHFA HPI by state (+ national), unemployment
│   ├── gold_outcomes.py     # one row per loan: default, cure, loss, LGD; vintage curves
│   ├── gold_snapshots.py    # December snapshots and books with mark-to-market LTV
│   ├── scorecard.py         # WoE scorecard class
│   ├── pd_model.py          # champion vs challenger, out-of-time tests, PSI
│   ├── lgd_model.py         # two-part LGD, base and downturn
│   ├── ecl.py               # staging, satellite, term structure, scenarios, back-tests
│   ├── figures.py
│   └── export_app_data.py   # aggregates for the app
├── tests/                   # 21 tests: integrity, no look-ahead, model checks
├── notebooks/               # 01 data & vintages, 02 PD, 03 LGD, ECL & stress
├── models/                  # fitted scorecard, boosting and LGD models
├── reports/                 # metrics JSON, scorecard points, figures
├── app/                     # Streamlit app, its data and fonts
├── docs/                    # model card, data notes
└── deck/                    # slides as PDF
```

## Reproduce

```bash
pip install -r requirements.txt
# download sample_2005.zip … sample_2026.zip from Freddie Mac (free account), see data/raw/SOURCES.md
python run_all.py            # bronze → silver → gold → models → reports → app data → notebooks
streamlit run app/app.py
```

## Data and licence

The Freddie Mac Single-Family Loan-Level Dataset is free for non-commercial use, but redistribution is restricted, so **no loan-level data is in this repository**: only code, fitted models, reports and aggregates. House prices: FHFA. Unemployment: U.S. Bureau of Labor Statistics via FRED. Fonts in `app/fonts`: Source Serif 4 and IBM Plex Mono, SIL Open Font License.

## Limits

US GSE conforming mortgages, not an Indonesian bank book: the method transfers to PSAK 71, the parameters do not. Scenario weights and paths are assumptions. LGD ignores the time value of the workout. The sample starts in 2005, so the December 2007 book holds only 2005-2007 vintages. The satellite rests on 18 points.
