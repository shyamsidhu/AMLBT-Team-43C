# Beyond Clicks — AMLBT Project, Team 43C (final submission)

Explainable purchase-intent prediction on the UCI Online Shoppers Purchasing Intention dataset,
with an explicit scoring-time audit, calibrated probabilities, bootstrap uncertainty and a
scenario analysis that keeps assumed intervention effects separate from measured outcomes.

Team: Samarth Narang (B2026146), Shyam Sitharrth E (B2026125), Yash Bansal (B2026160),
Goa Institute of Management, Big Data Analytics, Section C.

## Reproduce every number in the paper

```bash
git clone https://github.com/shyamsidhu/AMLBT-Team-43C.git
cd AMLBT-Team-43C
pip install -r requirements.txt          # Python 3.13; exact versions pinned
python pipeline.py online_shoppers_intention.csv
```

Runtime: about 8 minutes on two CPU cores. Seed: 42.
All outputs go to `overleaf_files/`:

| File | Content |
|---|---|
| `results_macros.tex` | every number quoted in the paper, as LaTeX macros |
| `table_timing.tex`, `table_models.tex`, `table_tiers.tex` | Tables I–III |
| `fig_models.png`, `fig_shap.png`, `fig_strategy.png` | Figures 1–3 |
| `results.json` | all metrics, confidence intervals and scenario values |
| `feature_timing.csv` | the feature-timing audit (source and computation window of every field) |
| `environment.txt` | Python/package versions, platform, data SHA-256, runtime |

The LaTeX source of the paper is `paper/main.tex`. To rebuild the PDF, run the pipeline, copy the
contents of `overleaf_files/` next to `main.tex` (locally or in Overleaf) and compile with pdflatex.

## Data

`online_shoppers_intention.csv` is the unmodified UCI file
(<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>),
SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.
The script removes the 125 exact duplicate rows (12,205 sessions remain).

## Feature timing (scoring timestamp and computation windows)

`t0` = first page request of the session, `tend` = last page request.
The public file has one aggregated row per session and no page timestamps, so no
intermediate cutoff can be rebuilt. The `FEATURE_TIMING` dictionary in `pipeline.py`
records, for every field, when it is known, its source and its computation window:

* **arrival** (known at `t0`): Month, SpecialDay, Weekend (calendar), VisitorType (cookie),
  OperatingSystems, Browser (user agent), Region (IP), TrafficType (referrer / campaign);
* **session** (known at `tend`, computed from the session's own pages only): the three page counts
  and three durations;
* **page-agg** (known at `tend`): BounceRates, ExitRates, PageValues are Google Analytics
  page-level statistics averaged over the visited pages; the period over which GA aggregated
  them is not documented.

| Branch | Features | Scored at | Valid claim |
|---|---|---|---|
| Start | arrival fields | t0 | prospective (session start) |
| Own (sensitivity, GB only) | Start + own-session counts/durations | tend | retrospective; no page statistics of unknown window |
| No-PV | Start + counts/durations + BounceRates, ExitRates | tend | retrospective session classification |
| Full | No-PV + PageValues | tend | retrospective; PageValues is outcome-proximal |

`Revenue` is the same-session outcome. A remarketing use of completed sessions would need a
different, future outcome (e.g. purchase within H days after a non-purchasing session), which
this dataset cannot provide.

## Method summary

* 80/20 stratified split; all fitting, calibration and thresholds use training data only.
* Four models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) on every branch.
* Isotonic calibration (5-fold, training only); F1-optimal threshold from nested out-of-fold
  calibrated predictions.
* 5-fold CV spread, 2,000-resample test bootstrap (paired across models), month-blocked forward
  check (train Feb–Oct, test Nov–Dec).
* TreeSHAP for Gradient Boosting; propensity tiers on calibrated probabilities.
* TreeSHAP explains the *raw* GB in log-odds; tiers use the *calibrated* model. The script reports
  rank agreement, distinct calibrated values (isotonic ties), ties at the budget cut and tier
  agreement; ties in any ranking are broken by the raw GB score.
* Scenario analysis with *assumed* effects `dp = min(tau*[(1-w)(1-p) + w*p], 1-p)`, `0 <= tau <= 1`,
  so `0 <= p + dp <= 1` in every scenario (asserted in the code). Strategies A (top p),
  B (top p(1-p)) and random targeting. Bootstrap bands are sampling uncertainty *conditional on
  the assumed mechanism*. No uplift is observed in the data.
* Frozen forward check: model, calibration, threshold and tiers fixed on Feb–Oct, applied unchanged
  to Nov–Dec.

## Version history

* **v1** (first review): Full-feature models, PageValues ablation, SHAP, two-strategy simulation.
* **v2** (second review): feature-timing audit and three fully evaluated branches, calibration,
  confidence intervals, forward check, random-targeting reference, environment logging.
* **final**: computation windows for every field and an own-session sensitivity branch; bounded
  scenario effects; raw-vs-calibrated diagnostics; frozen forward check; paper source in `paper/`.
  All V2 numbers are reproduced unchanged.
# Beyond Clicks — AMLBT Project, Team 43C (Version 2)

Explainable purchase-intent prediction on the UCI Online Shoppers Purchasing Intention dataset,
with an explicit scoring-time audit, calibrated probabilities, bootstrap uncertainty and a
scenario analysis that keeps assumed intervention effects separate from measured outcomes.

Team: Samarth Narang (B2026146), Shyam Sitharrth E (B2026125), Yash Bansal (B2026160),
Goa Institute of Management, Big Data Analytics, Section C.

## Reproduce every number in the paper

```bash
git clone https://github.com/shyamsidhu/AMLBT-Team-43C.git
cd AMLBT-Team-43C
pip install -r requirements.txt          # Python 3.13; exact versions pinned
python pipeline.py online_shoppers_intention.csv
```

Runtime: about 8 minutes on two CPU cores. Seed: 42.
All outputs go to `overleaf_files/`:

| File | Content |
|---|---|
| `results_macros.tex` | every number quoted in the paper, as LaTeX macros |
| `table_timing.tex`, `table_models.tex`, `table_tiers.tex` | Tables I–III |
| `fig_models.png`, `fig_shap.png`, `fig_strategy.png` | Figures 1–3 |
| `results.json` | all metrics, confidence intervals and scenario values |
| `feature_timing.csv` | the feature-timing audit |
| `environment.txt` | Python/package versions, platform, data SHA-256, runtime |

Copy the contents of `overleaf_files/` next to `main.tex` in Overleaf and recompile.

## Data

`online_shoppers_intention.csv` is the unmodified UCI file
(<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>),
SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.
The script removes the 125 exact duplicate rows (12,205 sessions remain).

## Feature timing (scoring timestamp)

`t0` = first page request of the session, `tend` = last page request.
The public file has one aggregated row per session and no page timestamps, so no
intermediate cutoff can be rebuilt. The `FEATURE_TIMING` dictionary in `pipeline.py`
defines three branches:

| Branch | Features | Scored at | Valid claim |
|---|---|---|---|
| Start | Month, SpecialDay, Weekend, VisitorType, OperatingSystems, Browser, Region, TrafficType | t0 | prospective (session start) |
| No-PV | Start + page counts/durations, BounceRates, ExitRates | tend | retrospective session classification |
| Full | No-PV + PageValues | tend | retrospective; PageValues is outcome-proximal |

## Method summary

* 80/20 stratified split; all fitting, calibration and thresholds use training data only.
* Four models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) on every branch.
* Isotonic calibration (5-fold, training only); F1-optimal threshold from nested out-of-fold
  calibrated predictions.
* 5-fold CV spread, 2,000-resample test bootstrap (paired across models), month-blocked forward
  check (train Feb–Oct, test Nov–Dec).
* TreeSHAP for Gradient Boosting; propensity tiers on calibrated probabilities.
* Scenario analysis with *assumed* effects `dp = tau*[(1-w)(1-p) + w*p]`, Strategies A (top p),
  B (top p(1-p)) and random targeting, with bootstrap bands. No uplift is observed in the data.

## Version history

* **v1** (first review): Full-feature models, PageValues ablation, SHAP, two-strategy simulation.
* **v2** (second review): feature-timing audit and three fully evaluated branches, calibration,
  confidence intervals, forward check, random-targeting reference, environment logging.
