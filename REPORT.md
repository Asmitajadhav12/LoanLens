# LoanLens - findings and evaluation

Every number here comes from `python train.py` and `python fairness.py`.
Cross validation is 5-fold on all 4000 training rows unless stated otherwise.

## 1. EDA and data quality

The training file has 4000 applications, 16 features and two targets. The default
rate is 9.75 percent (390 of 4000), which is imbalanced but not extreme.
`interest_rate` runs from 7.20 to 19.25 percent, with a mean of 11.32 and a
standard deviation of 2.40.

Five things in the data changed how the models were built.

**The missing credit score is a customer segment, not a data gap.**
`credit_score` is blank for 220 rows in train (5.5 percent) and 87 in test
(5.8 percent), and the blanks are spread evenly across employment types and loan
purposes. These borrowers are new to credit. They price 1.2 percentage points
higher (12.42 against 11.23) and default at 14.5 percent against 9.5 percent.
Imputing the median would have removed the clearest signal in the column, so the
pipeline keeps a `cs_missing` flag and treats the blank as its own credit band.

**Interest rate is a step function of credit score, not a line.**
Purpose-adjusted rate by credit band:

| credit score | 525-625 | 650-675 | 700-725 | 750-775 | 800-825 | 850-900 |
|---|---|---|---|---|---|---|
| adjusted rate | 14.40 | 12.65 | 11.30 | 10.45 | 9.68 | 9.55 |

The rate is flat inside each 50 point band and drops at the boundary. A linear
`credit_score` term therefore fits badly: it explains 0.91 of the variance where
the correct specification explains 0.96. This was worth more than every tuning
run that followed.

**Loan purpose is the second biggest price driver, and it is not ordered.**
Mean rate by purpose: Personal 13.75, Business 13.12, Education 10.75, Car 10.12,
Gold 9.87, Home 9.38. That is a 4.4 point spread between identical borrowers.
The order is not alphabetical and not by risk. Home is the cheapest to price but
the most likely to default (13.2 percent) because it is a secured loan. Encoding
purpose as an integer instead of one-hot costs about 0.51 of R2.

**Employment type barely moves the price but moves default a lot.**
Rate by employment spans 11.17 to 11.56 (0.4 points). Default rate spans 8.1
percent for Business to 16.3 percent for Gig worker, a factor of two. The two
targets are driven by different things, which is why one model cannot serve both.

**The outliers are real loans.**
`loan_amount_lakh` reaches 213 (the 99th percentile is 56) and `income_lakh`
reaches 48.6. These are large Home and Business loans and the rate model handles
them linearly. Winsorising them made cross validation worse. The only transform
that helped was `log` on loan amount, worth 0.0004 of R2.

Default rate by segment, which is the pattern a credit officer would expect:

| segment | default rate |
|---|---|
| credit score below 650 | 23.2% |
| credit score 650-700 | 13.4% |
| credit score 700-750 | 9.4% |
| credit score 750-800 | 6.5% |
| credit score above 800 | 4.0% |
| Gig worker with a Home loan | 26.2% |
| Salaried with a Home loan | 11.4% |
| credit utilisation above 56% | 14.9% |
| credit utilisation below 18% | 5.8% |
| 12 month tenure | 17.9% |
| 60 month tenure | 5.4% |

On skew: `interest_rate` has a skew of 0.09, so no log transform is needed, and
`log(interest_rate)` in fact scored worse (R2 0.9433 against 0.9533).
`default_12m` is a 90/10 split, so accuracy is misleading here (always predicting
good scores 90.3 percent) and ROC-AUC is used throughout.

## 2. Feature engineering

All of it lives in `src/features.py` as pure functions of the input row, so it is
safe inside a Pipeline that is fitted on training folds only.

| feature | why it is there |
|---|---|
| `cs_band` (six steps) and `cs_missing` | the actual shape of the rate curve |
| `emi` | standard reducing-balance EMI on the requested loan |
| `foir` = EMI / monthly income, plus 3 percent per existing EMI | the affordability ratio a lender underwrites on |
| `loan_to_income` | leverage |
| `income_per_head` | income divided by dependents plus one |
| `delinq_flag`, `delinq_x_util`, `util_band`, `high_util` | repayment behaviour |
| `exp_ratio`, `age_minus_exp`, `rel_per_age`, `no_rel` | stability |
| `emp_risk`, `purpose_risk` | the risk ordering from EDA as a single number |

The engineered set lifts logistic regression AUC from 0.7578 on raw features to
0.7875, which is a bigger gain than any model family gave.

## 3. Regression family for interest_rate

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

Raw against log target: `log(interest_rate)` scored 0.9433 against 0.9533 for the
raw target. The target is close to symmetric, so the log only distorts it.

Polynomial-2 lost. With 43 engineered features the pairwise expansion adds about
900 collinear columns, and regularisation cannot rescue that on 4000 rows.

Reading the coefficients. The OLS coefficients on the well specified model are
the pricing formula in plain sight:

```
rate = 15.57
     - 1.60 x [score 650-700]   - 2.87 x [700-750]   - 3.68 x [750-800]
     - 4.45 x [800-850]         - 4.50 x [850+]      - 1.63 x [new to credit]
     - 3.93 x [Home]  - 3.29 x [Gold]  - 2.99 x [Car]  - 2.48 x [Education]  + 0.59 x [Personal]
     + 0.30 x [Gig worker]
     + 0.58 x past_delinquencies
     + 0.017 x credit_utilisation_pct
     + 0.009 x loan_amount_lakh
     - 0.010 x income_lakh
     - 0.041 x bank_relationship_yrs
     + noise (standard deviation 0.48)
```

That reads like a credit policy. The rate rises with delinquency and utilisation,
falls with score and relationship length, and secured purposes are cheaper. The
residual is Gaussian with a standard deviation of about 0.48 points and shows no
structure against any feature, which is why R2 stops at 0.96.

## 4. Trees, bagging and boosting

| Model | interest_rate R2 | default_12m AUC |
|---|---|---|
| Decision tree, tuned depth | 0.9271 (depth 9) | 0.7316 (depth 4) |
| Bagging, 50 trees | 0.9382 | 0.7606 |
| Random forest, 300 or 400 trees | 0.9506 | 0.7650 |
| AdaBoost, 200 | 0.9156 | 0.7545 |
| XGBoost | 0.9605 | 0.7775 |
| LightGBM | 0.9595 | 0.7793 |

Depth tuning. Depth 9 was best for the rate tree, and depth 4 for the default
tree. Both were picked from a grid run inside cross validation, in
`steps/04_trees.py`. The depth 3 tree drawn for the plot splits first on purpose
and then on credit score. It reads `1000 / credit_score` and cuts at 1.33, 1.43 and 1.54, which are
the 650, 700 and 750 band boundaries found in EDA. The tree found the step
function on its own. The rules are in `reports/decision_tree_rules.txt` and the
plot is in `reports/figures/decision_tree.png`.

Bagging and random forest help the rate model a little but not the default model.
Random forest reaches 0.9506 on rate, below plain OLS at 0.9559, because a step
function is easier to fit with an explicit dummy than with hundreds of
axis-aligned cuts.

The result worth pointing at is that on `default_12m` logistic regression at
0.7875 beats every tree, every ensemble and both boosters. That only happens when
the true relationship is additive. Binning the features made it worse (0.758) and
adding all pairwise interactions made it worse too (0.775).

## 5. Neural network

`MLPRegressor` (64-32) and `MLPClassifier` (32-16), with inputs standard-scaled
inside the pipeline and `early_stopping=True` on a 15 percent internal validation
split. The learning curve is the early stopping trace.

The network reaches R2 0.9271 on the rate target, below plain OLS at 0.9559, and
AUC 0.7638 on default, below logistic regression at 0.7875. That is the expected
result for 4000 rows of mostly linear signal. A network needs either far more
data or a genuinely non-linear boundary to beat a well specified linear model.

## 6. Final models

Both final models are blends, weighted by hill climbing on out-of-fold
predictions.

| | interest_rate | default_12m |
|---|---|---|
| Weights | OLS 0.22, Ridge 0.06, RF 0.03, XGBoost 0.58, LightGBM 0.06, MLP 0.04 | Logistic C=0.01 0.64, Logistic C=0.3 0.18, LightGBM 0.14, MLP 0.02, XGBoost 0.02 |
| Cross validated score | R2 0.9617 | AUC 0.7889, Gini 0.578 |

Projected leaderboard score is 50 x 0.9617 + 50 x 0.578, which is 77.0 out of 100.

About 82 percent of the default blend is logistic regression, across the two
regularisation settings. The trees are there for a small amount of diversity, not
because they earned a larger share on their own.

## 7. Error analysis

Rate model. Residuals have a standard deviation of 0.47 points, skew 0.13 and
excess kurtosis 0.15, which is close to Gaussian. Binned residual means against
every feature are all within plus or minus 0.15 points, which is inside sampling
noise. There is no systematic blind spot left, and the remaining error is the
noise the bank put into its own pricing.

Default model. At the 0.50 threshold:

| | predicted good | predicted default |
|---|---|---|
| actual good | 3591 | 19 |
| actual default | 321 | 69 |

Precision 0.78, recall 0.18, F1 0.29. Of the 88 applications flagged, 69 really
would default, but we still miss 321 of the 390 defaulters. The model ranks well
(AUC 0.79) and the 10 percent base rate is what makes any single cut-off
lopsided.

At a threshold of 0.23 the picture is very different:

| | predicted good | predicted default |
|---|---|---|
| actual good | 3423 | 187 |
| actual default | 234 | 156 |

Precision 0.46, recall 0.40, F1 0.43. We now catch 156 defaulters instead of 69,
at the cost of referring 187 good borrowers. That trade is the subject of the
next section.

## 8. The approval threshold

Approving a borrower who defaults costs the loss given default. Approving one who
repays earns net interest income. Rejecting anyone earns nothing. So expected
profit is (1 - PD) x net interest income - PD x LGD x principal.

Using LGD of 60 percent of principal, a 7 percent funding cost and a 55 percent
average outstanding balance, net interest income works out at about 8.6 percent of
principal. That puts the break-even borrower at a default probability of 12.6
percent.

| threshold | approval rate | defaults approved | good borrowers rejected | interest income | default loss | net profit |
|---|---|---|---|---|---|---|
| 0.05 | 37.5% | 41 | 2151 | 12.7 cr | 1.5 cr | 11.2 cr |
| 0.11 | 73.9% | 136 | 789 | 31.0 cr | 5.8 cr | 25.2 cr |
| 0.17 | 86.4% | 200 | 354 | 36.9 cr | 9.1 cr | 27.9 cr |
| 0.23 | 91.4% | 234 | 187 | 40.1 cr | 10.8 cr | **29.2 cr** |
| 0.29 | 94.4% | 268 | 104 | 41.6 cr | 13.9 cr | 27.7 cr |
| 0.35 | 95.7% | 281 | 63 | 42.4 cr | 14.9 cr | 27.6 cr |
| 0.50 | 97.8% | 321 | 19 | 43.4 cr | 19.2 cr | 24.2 cr |

Full curve in `reports/threshold_analysis.csv`. All figures are rupees crore on
the 4000 row training sample.

At the naive 0.50 threshold the bank approves 97.8 percent of applications and
books 24.2 crore of profit. Tightening to 0.23 turns away 6.4 percent of
applicants, cuts default losses from 19.2 crore to 10.8 crore and books 29.2
crore. That is a gain of 5.0 crore, about 21 percent, on the same book.

The break-even borrower sits at a default probability of about 12.6 percent.
Below that the bank makes money on average and above it the bank loses. The
profit-maximising cut-off lands above the break-even point because the loans most
likely to default are also the smallest ones, so declining them costs little
income and saves real loss.

The optimal threshold moves with the assumptions. Better recovery on default
pushes it up, a thinner margin or cheaper funding pushes it down. The number 0.23
is less important than the fact that 0.50 was never a business decision.

## 9. Fairness

Out-of-fold predictions, approve if risk is below 0.50. Full table in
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

The model is well calibrated for every group and the gaps are all under one
percentage point, so no segment is systematically over- or under-charged. Gig
workers have the highest within-group AUC at 0.864, so the model is more reliable
for them than for anyone else.

The approval gap is small and follows real risk. Gig workers are approved at 94.0
percent against 98.8 percent for business owners, a 4.8 point gap against a
two-fold difference in actual default rate. City tier barely matters: 98.4
percent in tier 1 against 97.3 percent in tier 3.

What still needs governance. `employment` and `city_tier` are legitimate credit
variables, but in India they correlate with caste, community and region in ways
this dataset cannot reveal. The model is not discriminatory on the evidence
available, which is not the same as proving it will not be. Production use would
need group level monitoring, a documented appeal route and a periodic audit of
approval rates by employment type and city tier.

## 10. What we would do with more time

1. Stop tuning the rate model. It is at the noise ceiling and further work there
   does not pay.
2. Get more default labels. The AUC learning curve is still rising at 4000 rows,
   and the binding constraint is 390 positive examples rather than model capacity.
3. Replace the flat margin assumption with a real profit and loss calculation,
   using expected loss as PD x LGD x exposure against interest income net of
   funding cost, and set the threshold per product instead of globally.
4. Test a two-stage decision, where high risk applicants are priced rather than
   declined, and measure whether the extra margin covers the extra loss.
