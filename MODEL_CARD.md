# Model card - LoanLens

Version 1.0, dated 2026-12-19. Team Saarthi360, LoanLens case study.
Code in `train.py` and `src/features.py`. Reproduce with `python train.py`.

## 1. What these models do

Two models are trained on the same loan application record and answer two
different questions.

| | Model A | Model B |
|---|---|---|
| Task | regression | binary classification |
| Target | `interest_rate`, annual rate offered in percent | `default_12m`, default within 12 months |
| Output | a number from 7 to 19 | a probability from 0 to 1 |
| Used for | pricing a loan | ranking and screening applications |
| Main metric | R2 = 0.9617, RMSE 0.47 points | ROC-AUC = 0.7889, Gini 0.578 |

Both are blends of several model families, weighted on out-of-fold predictions.

## 2. Intended use

In scope: pricing a personal or secured loan for an applicant whose features look
like the training population, ranking an application queue by default risk, and
explaining to a credit officer which features drove the price.

Out of scope: automatic decline decisions, collections prioritisation, pricing
for products outside the six purposes in the data, and any use where a wrong
answer causes direct financial harm without human review.

## 3. Data

| | |
|---|---|
| Source | LoanLens `train.csv` and `test.csv`, Saarthi360 hackathon |
| Rows | 4000 train, 1500 test |
| Features | 16, of which 13 numeric and 2 categorical, plus `id` |
| Default rate | 9.75 percent of train rows |
| Missing values | `credit_score` missing for 220 train rows (5.5 percent) and 87 test rows (5.8 percent) |

The missingness is meaningful. A blank credit score means a new-to-credit
borrower, not a data error. They price about 1.2 points higher and default at
14.5 percent against 9.5 percent for scored borrowers. The pipeline keeps a
`cs_missing` flag rather than imputing the gap away.

The data is synthetic. It was generated for a teaching hackathon and has not been
validated on a real loan book.

## 4. How the models were built

1. Feature engineering in `src/features.py`, all stateless: the credit score band
   as six 50 point steps plus a new-to-credit flag, affordability ratios (EMI,
   FOIR, loan to income, income per dependent), behaviour flags for delinquency
   and utilisation, and stability ratios.
2. One Pipeline per model, doing impute, scale and one-hot encoding, fitted on
   training folds only. Nothing is computed on the full dataset before splitting.
3. 5-fold cross validation for every candidate. Regression uses KFold and
   classification uses StratifiedKFold.
4. Blend the candidates by hill climbing non-negative weights on out-of-fold
   predictions.
5. Refit the blend on all 4000 rows and predict the 1500 test rows.

## 5. Metrics

### interest_rate, 5-fold cross validation

| Model | R2 | RMSE | MAE | CV mean and std |
|---|---|---|---|---|
| Linear (OLS) | 0.9559 | 0.503 | 0.398 | 0.9558 +/- 0.0040 |
| Ridge (alpha=1) | 0.9532 | 0.518 | 0.409 | 0.9531 +/- 0.0041 |
| Lasso (alpha=0.01) | 0.9470 | 0.551 | 0.438 | 0.9469 +/- 0.0035 |
| ElasticNet (0.01, 0.5) | 0.9449 | 0.562 | 0.447 | 0.9448 +/- 0.0028 |
| Polynomial-2 + Ridge | 0.9439 | 0.567 | 0.438 | 0.9437 +/- 0.0064 |
| Decision Tree (depth 9) | 0.9271 | 0.646 | 0.509 | 0.9269 +/- 0.0068 |
| Bagging (50 trees) | 0.9382 | 0.595 | 0.468 | 0.9380 +/- 0.0069 |
| Random Forest (300) | 0.9506 | 0.532 | 0.421 | 0.9504 +/- 0.0054 |
| AdaBoost (200) | 0.9156 | 0.695 | 0.554 | 0.9154 +/- 0.0080 |
| XGBoost | 0.9605 | 0.476 | 0.379 | 0.9604 +/- 0.0035 |
| LightGBM | 0.9595 | 0.482 | 0.383 | 0.9593 +/- 0.0038 |
| MLP (64-32) | 0.9271 | 0.646 | 0.507 | 0.9269 +/- 0.0032 |
| Blend (final) | 0.9617 | 0.469 | 0.373 | not applicable |

### default_12m, 5-fold stratified cross validation

| Model | ROC-AUC | Gini | Accuracy | Precision | Recall | F1 | CV mean and std |
|---|---|---|---|---|---|---|---|
| Logistic (C=0.01) | 0.7875 | 0.5751 | 0.915 | 0.802 | 0.167 | 0.276 | 0.7887 +/- 0.0187 |
| Logistic (C=0.3) | 0.7841 | 0.5681 | 0.915 | 0.748 | 0.197 | 0.312 | 0.7843 +/- 0.0178 |
| Decision Tree (depth 4) | 0.7314 | 0.4628 | 0.754 | 0.219 | 0.595 | 0.320 | 0.7316 +/- 0.0227 |
| Bagging (50 trees) | 0.7606 | 0.5213 | 0.912 | 0.689 | 0.182 | 0.288 | 0.7647 +/- 0.0299 |
| Random Forest (400) | 0.7650 | 0.5301 | 0.912 | 0.697 | 0.177 | 0.282 | 0.7687 +/- 0.0316 |
| AdaBoost (200) | 0.7545 | 0.5089 | 0.915 | 0.845 | 0.154 | 0.260 | 0.7591 +/- 0.0265 |
| XGBoost | 0.7775 | 0.5550 | 0.912 | 0.697 | 0.177 | 0.282 | 0.7788 +/- 0.0315 |
| LightGBM | 0.7793 | 0.5585 | 0.913 | 0.705 | 0.190 | 0.299 | 0.7806 +/- 0.0326 |
| MLP (32-16) | 0.7638 | 0.5277 | 0.912 | 0.670 | 0.192 | 0.299 | 0.7649 +/- 0.0175 |
| Blend (final) | 0.7889 | 0.5779 | 0.915 | 0.791 | 0.174 | 0.286 | not applicable |

Exact numbers are in `reports/model_table.csv` and the headline numbers are in
`reports/metrics.json`.

## 6. Why these models and not bigger ones

For the rate target, the data is almost a formula: base plus credit band plus
purpose premium plus employment premium plus 0.58 times delinquencies plus 0.017
times utilisation plus noise. The residual is Gaussian with a standard deviation
of about 0.48 points and shows no remaining structure against any feature. R2 of
about 0.96 is the ceiling rather than a tuning gap.

For the default target, the relationship is additive. Every tree model
underperforms logistic regression, which only happens when there are no
meaningful interactions to find. Binning the features makes it worse, which
confirms the signal is smooth.

## 7. Limits and known failure modes

1. The base rate is 10 percent. At any single threshold the model catches roughly
   a quarter of defaulters. It is a ranking tool, not an oracle.
2. Calibration drifts in thin segments. Gig workers and tier 3 cities have few
   rows and predicted risk there is noisier than the headline AUC suggests.
3. The data is synthetic. The credit score step function and the purpose premiums
   are artefacts of a generator. Retrain on real data before any production use.
4. There are no macro features. Income shocks, rate cycles and unemployment are
   absent, so the model cannot anticipate a downturn.
5. The rate model is not a risk-based pricing policy. It learns what the bank did,
   including any historical bias in that.
6. If a new employment category or loan purpose appears, the one-hot encoder will
   drop it silently. Refit before using on new categories.

## 8. Fairness

Checked on out-of-fold predictions, approving if risk is below 0.50. Full table in
`reports/fairness.csv`.

| group | n | actual default | mean predicted risk | calibration gap | approval rate | within-group AUC |
|---|---|---|---|---|---|---|
| Business | 688 | 8.1% | 8.5% | +0.3 | 98.8% | 0.772 |
| Gig worker | 399 | 16.3% | 15.8% | -0.5 | 94.0% | 0.864 |
| Salaried | 2179 | 8.5% | 9.4% | +0.8 | 98.3% | 0.766 |
| Self-employed | 734 | 11.3% | 11.5% | +0.2 | 97.6% | 0.783 |
| Tier 1 | 1857 | 9.4% | 9.8% | +0.5 | 98.4% | 0.767 |
| Tier 2 | 1317 | 9.9% | 10.6% | +0.8 | 97.2% | 0.826 |
| Tier 3 | 826 | 10.4% | 10.6% | +0.1 | 97.3% | 0.777 |

Calibration is within one percentage point in every group, so no segment is
systematically over- or under-charged. Gig workers have the highest within-group
AUC at 0.864, so the model is more reliable for them, not less.

The approval gap is small and tracks real risk. Gig workers are approved at 94.0
percent against 98.8 percent for business owners, a 4.8 point gap against a
two-fold difference in actual default rate of 16.3 against 8.1 percent. City tier
barely moves anything, at 98.4 percent in tier 1 against 97.3 percent in tier 3.

What still needs governance. `employment` and `city_tier` are legitimate credit
variables, but in India they correlate with caste, community and region in ways
this dataset cannot reveal. The model is not discriminatory on the evidence
available, which is not the same as proving it will not be in production. Group
level monitoring, a documented appeal route and a periodic audit of approval
rates by employment type and city tier would all be needed.

## 9. Ethical and legal notes

This is not a credit decision system. A human must review any decline.

The rate model learns the bank's past pricing. If that pricing was unfair, the
model reproduces the unfairness faithfully.

Applicants should be told which factors drove their rate. The rate model is
linear plus a step function, so that explanation is available exactly.

## 10. Maintenance

| trigger | action |
|---|---|
| any quarter where the default rate falls outside 8 to 12 percent | recalibrate the classifier |
| a new loan purpose or employment category appears | refit, since the encoder will drop unseen levels |
| AUC on fresh labelled data drops below 0.75 | retrain before further use |
| any regulatory change to pricing rules | review the rate model's purpose premiums |

## 11. Files

| file | contents |
|---|---|
| `models/rate_model.joblib` | fitted blend for `interest_rate` |
| `models/default_model.joblib` | fitted blend for `default_12m` |
| `reports/model_table.csv` | every model, every metric, CV mean and std |
| `reports/metrics.json` | headline numbers and blend weights |
| `reports/fairness.csv` | group level fairness table |
| `reports/threshold_analysis.csv` | cost curve over approval thresholds |
| `reports/figures/` | ROC, confusion matrix, residuals, importances, tree, fairness, threshold |
