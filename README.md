# Application Credit Scorecard — *Give Me Some Credit* (Kaggle)

A bank-style **points-based credit scorecard** built end-to-end on the Kaggle
[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) dataset
(150,000 US borrowers). The model predicts the probability that a borrower experiences
**90+ days past due delinquency within two years** and converts it into a
transparent score that a credit officer or decision engine can apply rule by rule.

The workflow follows the classical industry methodology (Siddiqi, *Credit Risk Scorecards*):
**coarse classing → Weight of Evidence → Information Value → logistic regression → points scaling → validation.**

| Holdout metric | Value | Benchmark |
|---|---:|---|
| **Gini** | **0.698** | > 0.60 is strong for an application scorecard |
| **KS** | **0.551** | > 0.40 is strong |
| AUC | 0.849 | |
| PSI (development → holdout score) | 0.0003 | < 0.10 = stable |
| Max CSI (any characteristic) | 0.0004 | < 0.10 = stable |
| Characteristics in final card | 6 | of 10 candidates |

Development sample Gini is 0.688, so the model does not overfit.

### Interactive dashboard
**[Open the live dashboard](https://bks1984.github.io/credit-scorecard-give-me-some-credit/)** ([`docs/index.html`](docs/index.html)).
Filter by sample, score band or any scorecard attribute. Gini, KS, AUC, PSI/CSI, bad rate by band, ROC, the KS curve and the cut-off trade-off are all recomputed live from 149,390 account-level scores.

Run it locally:
```bash
python export_dashboard_data.py           # rebuilds docs/data/dashboard.json
python -m http.server 8000 --directory docs
```

---

## 1. Business problem

A lender has to decide **whether to approve an application and how to price it**.
Regulators and model-risk teams expect the model to be:

* **Interpretable** – every applicant's score must be explainable, characteristic by characteristic (adverse-action reasons).
* **Monotonic** – risk must move in a logical direction (e.g. more past-due events ⇒ fewer points).
* **Stable** – the score distribution must not drift between development and production.
* **Implementable** – deployable as a lookup table in a rules engine, without a Python runtime.

A WoE-logistic scorecard meets all four. This repo shows the full build plus the validation pack a model-risk reviewer would ask for.

## 2. Data

| Field | Description |
|---|---|
| `SeriousDlqin2yrs` | **Target** – 90+ DPD within 2 years (bad = 1). Bad rate 6.7% |
| `RevolvingUtilizationOfUnsecuredLines` | Balance on cards / personal lines ÷ credit limits |
| `age` | Borrower age in years |
| `NumberOfTime30-59DaysPastDueNotWorse` | # times 30–59 DPD in last 2 years |
| `NumberOfTime60-89DaysPastDueNotWorse` | # times 60–89 DPD in last 2 years |
| `NumberOfTimes90DaysLate` | # times 90+ DPD |
| `DebtRatio` | Monthly debt payments ÷ gross monthly income |
| `MonthlyIncome` | Monthly income (19.8% missing) |
| `NumberOfOpenCreditLinesAndLoans` | Open loans and lines of credit |
| `NumberRealEstateLoansOrLines` | Mortgage and real-estate loans |
| `NumberOfDependents` | Dependents (2.6% missing) |

**Data treatment**
* Removed 1 record with `age = 0` and 609 exact duplicates → 149,390 records.
* Values **96 / 98** in the three past-due counters are reporting codes, not counts. They get their own *special* bins instead of being capped or dropped.
* Missing values get their own *Missing* bin (missingness is informative: missing income has a below-average bad rate).
* 70/30 stratified split into **development** (104,573) and **holdout** (44,817).

## 3. Methodology

### 3.1 Coarse classing (binning)
For each characteristic ([`src/scorecard/binning.py`](src/scorecard/binning.py)):
1. A shallow decision tree proposes up to 6 split points, with every bin holding at least 5% of the population.
2. Adjacent bins are **merged until the bad rate is monotonic** in the direction implied by the Spearman correlation.
3. Missing and special values are kept as separate attributes.

### 3.2 Weight of Evidence & Information Value

$$\text{WoE}_i = \ln\frac{\%\text{Good}_i}{\%\text{Bad}_i}, \qquad \text{IV} = \sum_i (\%\text{Good}_i - \%\text{Bad}_i)\cdot \text{WoE}_i$$

![IV ranking](reports/figures/iv_ranking.png)

### 3.3 Characteristic selection
[`reports/feature_selection_log.csv`](reports/feature_selection_log.csv) records every decision:

| Characteristic | IV | Decision |
|---|---:|---|
| RevolvingUtilizationOfUnsecuredLines | 1.116 | ✅ kept |
| NumberOfTimes90DaysLate | 0.845 | ✅ kept |
| NumberOfTime30-59DaysPastDueNotWorse | 0.716 | ✅ kept |
| age | 0.262 | ✅ kept |
| NumberOfOpenCreditLinesAndLoans | 0.087 | ❌ wrong coefficient sign (suppressor effect) |
| MonthlyIncome | 0.071 | ✅ kept |
| NumberRealEstateLoansOrLines | 0.043 | ❌ wrong coefficient sign |
| NumberOfTime60-89DaysPastDueNotWorse | 0.038 | ❌ wrong coefficient sign (collinear with the other delinquency counters) |
| NumberOfDependents | 0.038 | ✅ kept |
| DebtRatio | 0.018 | ❌ IV < 0.02 (U-shaped relationship; flattened once monotonicity is enforced) |

Rules: IV ≥ 0.02; pairwise |ρ(WoE)| ≤ 0.6; all logistic coefficients must be negative (with WoE = ln(G/B) and target = bad). A positive coefficient would mean a *better* attribute earns *fewer* points, which can't be defended to a reviewer.

> The top utilisation / delinquency IVs exceed 0.5, which usually means "check for leakage". Here they are genuine behavioural bureau variables measured before the outcome window, and they are the strongest predictors in any bureau score.

![WoE by bin](reports/figures/woe_bins.png)

### 3.4 Logistic regression & scaling
Logistic regression on the WoE-encoded characteristics, then the standard log-odds-to-points transform:

$$\text{Score} = \text{Offset} + \text{Factor}\cdot\ln(\text{odds}_{good}),\quad \text{Factor} = \frac{\text{PDO}}{\ln 2},\quad \text{Offset} = 600 - \text{Factor}\cdot\ln 50$$

* **600 points = 50 : 1 good/bad odds**, **20 points to double the odds (PDO)** → Factor = 28.85, Offset = 487.12.
* Points per attribute: `points = Offset/n − Factor · (β·WoE + α/n)` with the intercept spread evenly across the *n* characteristics.

## 4. The scorecard

| Characteristic | Attribute (bin) | Bad rate | Points |
|---|---|---:|---:|
| RevolvingUtilizationOfUnsecuredLines | `(-inf, 0.131332]` | 1.8% | 120 |
|  | `(0.131332, 0.324607]` | 3.6% | 106 |
|  | `(0.324607, 0.506967]` | 5.9% | 96 |
|  | `(0.506967, 0.698937]` | 9.9% | 86 |
|  | `(0.698937, 0.936219]` | 15.6% | 75 |
|  | `(0.936219, +inf)` | 23.0% | 66 |
| NumberOfTimes90DaysLate | `(-inf, 0.5]` | 4.6% | 100 |
|  | `(0.5, +inf)` | 41.5% | 55 |
|  | `Special=96` | 66.7% | 40 |
|  | `Special=98` | 60.1% | 42 |
| NumberOfTime30-59DaysPastDueNotWorse | `(-inf, 0.5]` | 4.1% | 103 |
|  | `(0.5, 1.5]` | 14.8% | 79 |
|  | `(1.5, +inf)` | 31.3% | 62 |
|  | `Special=96` | 66.7% | 40 |
|  | `Special=98` | 60.1% | 41 |
| age | `(-inf, 37.5]` | 10.8% | 87 |
|  | `(37.5, 43.5]` | 9.2% | 90 |
|  | `(43.5, 54.5]` | 7.8% | 92 |
|  | `(54.5, 62.5]` | 5.1% | 97 |
|  | `(62.5, 67.5]` | 3.4% | 102 |
|  | `(67.5, +inf)` | 2.2% | 108 |
| MonthlyIncome | `(-inf, 3459.5]` | 9.1% | 91 |
|  | `(3459.5, 4815.5]` | 8.3% | 92 |
|  | `(4815.5, 5516.5]` | 7.2% | 93 |
|  | `(5516.5, 7656.5]` | 6.3% | 94 |
|  | `(7656.5, +inf)` | 4.7% | 97 |
|  | `Missing` | 5.5% | 95 |
| NumberOfDependents | `(-inf, 0.5]` | 5.8% | 95 |
|  | `(0.5, 1.5]` | 7.5% | 93 |
|  | `(1.5, 2.5]` | 8.0% | 92 |
|  | `(2.5, +inf)` | 9.4% | 91 |
|  | `Missing` | 4.6% | 97 |

**Score = sum of points across the six characteristics** (holdout range 418–623).
Machine-readable version: [`reports/scorecard.json`](reports/scorecard.json).

*Worked example:* a 45-year-old with 25% utilisation, no past-due events, $6,000 income and 1 dependent scores
106 + 100 + 103 + 92 + 94 + 93 = **588** ⇒ implied PD ≈ 2.9%.

## 5. Validation (holdout sample)

<p float="left">
  <img src="reports/figures/roc_curve.png" width="38%"/>
  <img src="reports/figures/ks_curve.png" width="58%"/>
</p>

![Score distribution](reports/figures/score_distribution.png)

### Rank ordering and calibration by score band
![Bad rate by band](reports/figures/bad_rate_by_band.png)

| Score band | Accounts | % accounts | Observed bad rate | Score-implied PD | Cum. bads captured |
|---|---:|---:|---:|---:|---:|
| < 460 | 169 | 0.4% | 61.5% | 82.4% | 3.5% |
| 460–480 | 537 | 1.2% | 52.7% | 64.0% | 12.9% |
| 480–500 | 577 | 1.3% | 47.0% | 46.4% | 21.9% |
| 500–520 | 1,439 | 3.2% | 36.1% | 31.3% | 39.2% |
| 520–540 | 1,738 | 3.9% | 22.5% | 18.5% | 52.2% |
| 540–560 | 5,583 | 12.5% | 11.2% | 10.2% | 73.1% |
| 560–580 | 6,772 | 15.1% | 5.6% | 5.4% | 85.6% |
| 580–600 | 10,598 | 23.6% | 2.5% | 2.7% | 94.5% |
| 600–620 | 14,829 | 33.1% | 1.0% | 1.5% | 99.6% |
| ≥ 620 | 2,575 | 5.7% | 0.5% | 0.9% | 100.0% |

* **Bad rates fall monotonically in every band**, so rank ordering holds.
* Calibration is close across the 540–620 core, where 84% of applicants sit. The model **over-predicts PD in the sparse tail below 480** (1.6% of accounts). The Hosmer-Lemeshow test rejects perfect calibration (χ² = 39.4), which is expected with 45k observations. If the PD feeds IFRS 9 / pricing, recalibrate (e.g. Platt scaling on the score) before use.

### Cut-off strategy illustration
| Cut-off | Applications declined | Bads avoided |
|---|---:|---:|
| 540 | 10.0% | 52.2% |
| 560 | 22.5% | 73.1% |
| 580 | 37.6% | 85.6% |

Declining the bottom 10% of applicants removes **over half of all future defaults**.

### Stability
* Score PSI development → holdout = **0.0003**. CSI for every characteristic is < 0.001 ([`reports/csi_holdout.csv`](reports/csi_holdout.csv)).
* Note: the split is random, not out-of-time (the dataset has no application dates), so this is an in-time stability check. In production you would monitor PSI and CSI monthly against these development distributions.

## 6. Repository structure

```
├── run_pipeline.py          # end-to-end build: data -> scorecard -> validation pack
├── score_applicants.py      # deploys scorecard.json on new data (no model object needed)
├── export_dashboard_data.py # account-level data for the interactive dashboard
├── docs/                    # interactive d3.js dashboard (GitHub Pages)
├── src/scorecard/
│   ├── binning.py           # monotonic supervised binning, WoE / IV
│   ├── model.py             # selection, sign-constrained logistic regression, points scaling
│   ├── validation.py        # Gini, KS, PSI, CSI, Hosmer-Lemeshow, score bands
│   └── plots.py             # report figures
├── reports/                 # generated artefacts (tables, JSON scorecard, figures)
├── tests/                   # pytest unit tests on synthetic data
└── scripts/download_data.sh
```

## 7. Reproduce

```bash
pip install -r requirements.txt
# needs a Kaggle API token in ~/.kaggle/kaggle.json
bash scripts/download_data.sh
python run_pipeline.py                 # builds the scorecard and writes reports/
python score_applicants.py             # scores the 101,503 Kaggle test applicants
pytest -q                              # unit tests (no data needed)
```

## 8. Limitations & next steps
* **Reject inference** – the data only covers booked accounts. A real application scorecard would augment it with rejected applicants (parcelling or fuzzy augmentation).
* **Out-of-time validation** – not possible without dates; required before production.
* **Calibration** – recalibrate PD in the tails before using it for pricing or provisioning.
* **Challenger model** – benchmark against gradient boosting (e.g. LightGBM with monotone constraints) to measure how much performance interpretability costs.
* **Fairness review** – `age` is predictive but is a sensitive characteristic whose use is restricted in some jurisdictions (e.g. ECOA in the US, which forbids penalising older applicants). Run a disparate-impact review, or build a variant without it, before deployment.

## License
Code is MIT-licensed. Data belongs to the Kaggle *Give Me Some Credit* competition and is **not redistributed** here; download it from Kaggle.
