# Model card: mortgage PD, LGD and ECL (PSAK 71 / IFRS 9)

Portfolio project. Not a production model, not validated by an independent function, not for any lending or provisioning decision.

## 1. Purpose

Estimate the expected credit loss of a book of US fixed-rate mortgages under PSAK 71 / IFRS 9, and show how much it moves in a 2008-style year. Three models feed it:

| Model | Output | Used for |
|---|---|---|
| PD scorecard (champion) | 12-month probability of 90+ days past due | stage 1 ECL, SICR test, lifetime PD (with term structure) |
| PD gradient boosting (challenger) | same | benchmark only |
| LGD, two parts | P(liquidation given default) × severity | all stages; base and downturn versions |
| Macro satellite | PD multiplier from the unemployment change | scenarios |

## 2. Data

Freddie Mac Single-Family Loan-Level Dataset, release R48: the 50,000-loan sample of each vintage 2005-2026 (25,000 for 2026), 1,075,000 loans and 59.5 million loan-months, performance to June 2026. FHFA all-transactions state house-price index (quarterly) and the BLS unemployment rate via FRED (monthly). See `data/raw/SOURCES.md` and `docs/data_notes.md`.

Excluded by the data itself: adjustable-rate loans, government-insured loans, loans not sold to Freddie Mac. The 50,000-loan sample per vintage is not weighted to volume, so 2026 and 2005 count as much as 2021 in any pooled number.

## 3. Definitions

* **Default:** 90+ days past due (delinquency status ≥ 3), or status RA (REO acquired), or zero-balance code 02 (third-party sale), 03 (short sale), 09 (REO disposition) or 15 (note sale). First occurrence only.
* **Cure:** the loan is reported current again after default.
* **Severity:** actual loss / unpaid balance at default, floored at 0 and capped at 1.5, only for loans with a loss record and a balance at default of at least $1,000. Actual loss = removal balance + delinquent interest + expenses − MI, net sale and other recoveries (recoveries are negative in the file).
* **LGD given default:** P(liquidation | default) × severity.
* **Mark-to-market LTV:** current balance / (original value × state HPI now / state HPI at origination). Original value = original balance / original LTV.
* **SATO:** note rate minus the mean note rate of loans with a first payment in the same month (from the sample). Replaces the raw note rate, which otherwise encodes the origination year.

## 4. PD model

**Rows:** every loan performing (current or 1-2 payments behind) at each December 2007-2024. **Target:** default within the next 12 months. **Train:** December 2007-2015 (1,749,261 rows). **Out of time:** December 2016-2024 (2,588,989 rows). No row uses information after its snapshot (tested).

**Features (25):** FICO, DTI, LTV, CLTV, MI %, SATO, original term, original balance, units, number of borrowers, loan age, payments behind now, balance ratio, months 30+ days late in the last 12, worst status in the last 12, rate gap to today's market, mark-to-market LTV, forbearance now, modified now, prior default, purpose, occupancy, channel, property type, first-time buyer.

**Champion:** WoE logistic scorecard. Continuous features are cut at up to 8 training quantiles; discrete features get one bin per value; missing values get their own bin. Points: 600 at 50:1 good:bad odds, 20 points to double the odds. **Challenger:** `HistGradientBoostingClassifier` on the raw features (346 iterations, early stopping).

| | Gini train | Gini out of time (pooled) | KS out of time | mean PD out of time | observed out of time |
|---|---:|---:|---:|---:|---:|
| WoE scorecard | 0.804 | 0.622 | 0.458 | 0.75 % | 1.22 % |
| Gradient boosting | 0.868 | 0.669 | 0.500 | 0.80 % | 1.22 % |

By December, out of time: scorecard Gini 0.72-0.78 and boosting 0.78-0.86 in every year except **December 2019** (0.44 / 0.46), when the next 12 months were COVID: observed default 4.08 % against a mean PD of 0.74 %. The pooled Gini is pulled down by mixing years with different base rates.

Top information values: payments behind now 1.80, FICO 0.95, mark-to-market LTV 0.64, prior default 0.48, channel 0.45.

**Stability:** PSI of the score against training is 0.23-0.62 out of time (above the usual 0.25 alarm from 2017). The 2020s book has lower rates and far more home equity than 2007-2015. The scorecard also under-predicts the level for 2020-2024 (observed 0.76-1.04 % against 0.56-0.77 %). Both are handled by the macro scalar, whose intercept (+0.11 log-points) lifts the PD, and are reported rather than tuned away.

**Why the scorecard stays champion:** 0.05 Gini less, but each point is traceable to a bin, monotone where it should be, and it can be reproduced from `reports/scorecard_points.csv` alone.

## 5. LGD model

Two `HistGradientBoosting` models: a classifier for liquidation given default and a regressor for severity, on mark-to-market LTV at default, forbearance at default, FICO, MI %, balance at default, owner-occupied, condo or manufactured housing, and a state severity effect shrunk towards the mean (50-loan credibility).

* **Base LGD:** fitted on defaults since 2012.
* **Downturn LGD:** fitted on 2005-2011 defaults.

| Out-of-time test | liquidated | predicted | AUC | severity | predicted | MAE | MAE of the mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| crisis model on 2012+ defaults | 17.1 % | 46.0 % | 0.75 | 40.4 % | 54.3 % | 0.255 | 0.307 |
| 2012-17 model on 2018+ defaults | 4.6 % | 11.3 % | 0.84 | 26.8 % | 34.9 % | 0.252 | 0.334 |

Both versions rank well and both are conservative on the level. LGD given default by mark-to-market LTV: crisis 16 % (< 60) to 40 % (120+); since 2012, 2 % to 30 %.

## 6. ECL

* **Staging.** Stage 3: 90+ days past due. Stage 2: 30-89 days past due, forbearance, modification, a prior default that cured, or 12-month PD ≥ 3× the PD at origination and ≥ 1 %. Stage 1: the rest.
* **Stage 1:** 12-month PD × LGD × balance. **Stage 2:** Σ over years (marginal PD × LGD × survival × discount), up to 30 years, with a relative hazard term structure measured on the 2009-2015 cohorts with windows ending by December 2019 (year 2 0.95, year 5 0.62, year 10 0.28 of year 1), prepayment 7.34 % a year, discounting at the loan rate. **Stage 3:** LGD × balance.
* **Satellite:** across the 18 December snapshots, log(observed / predicted default rate) = 0.108 + 0.195 × change in unemployment over the next 12 months (p = 0.01, R² 0.35). The full shift applies in year 1 and half of it in year 2. House prices act only through mark-to-market LTV (a direct HPI term took the wrong sign). Without December 2019 the unemployment coefficient is 0.06 and not significant: this is the largest model risk in the provision.
* **Scenarios:** upside (unemployment −0.3 pp, HPI +5 %, base LGD, weight 15 %), base (+0.3 pp, +2 %, base, 45 %), downside (+2.0 pp, −5 %, half base half downturn, 30 %), severe (+4.5 pp, −15 %, downturn, 10 %). Weights and paths are assumptions.

**Result, December 2025 book** (345,080 loans, $81.6bn): weighted ECL $130.5m (0.16 %). Stage 1 $64m (0.08 %), stage 2 $39m (1.22 %, 15,443 loans), stage 3 $28m (5.10 %, 2,152 loans). Upside $28m, base $35m, downside $183m, severe $557m (4.3× the weighted ECL).

**Back-tests** (12-month expected loss against losses eventually booked on loans that defaulted in the next 12 months):

| Book | Macro next year | Flat | As happened | As happened, crisis LGD | Realised |
|---|---|---:|---:|---:|---:|
| Dec 2007 | +2.3 pp, −10 % | $63m | $172m | $326m | $171m |
| Dec 2019 | +3.1 pp, +6 % | $51m | $55m | $193m | $33m |

December 2007 lands on the realised loss, but by two offsetting errors: 6,335 predicted defaults against 2,960, and severity too low. December 2019 under-counts defaults (5,701 against 13,323) but over-states the loss because COVID defaults were forbearance that cured.

## 7. Limits and risks

* US GSE conforming mortgages, not an Indonesian bank book. The method transfers; the parameters do not.
* The satellite rests on 18 points and is driven by one (December 2019).
* LGD ignores the time value of the workout and uses the loss as reported in the file.
* The sample starts in 2005, so the December 2007 book holds only 2005-2007 vintages.
* The 2026 vintage has at most six months of history.
* Scenario weights are judgement, not estimated.

## 8. Reproduce

`python run_all.py` with the raw files in `data/raw`. Tests: `pytest tests` (21 tests: data integrity, no look-ahead, out-of-time performance, saved scorecard reproduces scores, LGD monotone in LTV, ECL ordering, back-test within a factor of 2). Seed 20261221.
