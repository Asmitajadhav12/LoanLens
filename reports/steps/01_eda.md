# Step 1 - EDA and data quality

Train: 4000 rows, 18 columns. Test: 1500 rows, 16 columns.
Targets: `interest_rate` (regression) and `default_12m` (binary).

## Missing values

| column | train_missing | train_pct | test_missing |
|---|---|---|---|
| credit_score | 220 | 5.5 | 87 |

Only `credit_score` has gaps, and the rate is the same in train and test, so the missingness is not a train/test artefact. These rows are new-to-credit borrowers rather than errors, which is checked in insight 1 below.

## Outliers (values above Q3 + 1.5 IQR)

| column | min | p99 | max | iqr_outliers | pct |
|---|---|---|---|---|---|
| age | 21 | 60.0 | 60 | 0 | 0.0 |
| income_lakh | 1.0 | 28.67 | 48.59 | 186 | 4.65 |
| experience_yrs | 0 | 37.0 | 38 | 0 | 0.0 |
| credit_score | 529.0 | 900.0 | 900.0 | 0 | 0.0 |
| existing_emis | 0 | 4.0 | 5 | 236 | 5.9 |
| loan_amount_lakh | 0.22 | 56.01 | 213.41 | 329 | 8.22 |
| tenure_months | 12 | 240.0 | 240 | 0 | 0.0 |
| city_tier | 1 | 3.0 | 3 | 0 | 0.0 |
| dependents | 0 | 4.0 | 4 | 0 | 0.0 |
| owns_house | 0 | 1.0 | 1 | 0 | 0.0 |
| past_delinquencies | 0 | 2.0 | 4 | 13 | 0.32 |
| credit_utilisation_pct | 0 | 82.0 | 98 | 4 | 0.1 |
| bank_relationship_yrs | 0 | 14.0 | 21 | 84 | 2.1 |

`loan_amount_lakh` reaches 213 against a 99th percentile of 56, and `income_lakh` reaches 48.6. These are large Home and Business loans. Winsorising them made cross validation worse, so they were kept as they are.

## Target distribution and skew

| target | mean | std | skew | kurtosis | min | max |
|---|---|---|---|---|---|---|
| interest_rate | 11.295 | 2.394 | 0.346 | -0.542 | 7.2 | 19.25 |

`interest_rate` has a skew of 0.346, so it is close to symmetric and a log transform is not needed. This was confirmed later: `log(interest_rate)` scored worse than the raw target (R2 0.9433 against 0.9533).

## Class balance for `default_12m`

| class | count | pct |
|---|---|---|
| 0 | 3610 | 90.25 |
| 1 | 390 | 9.75 |

The split is 90.2 / 9.8, so accuracy is a misleading metric here: predicting "good" for every row already scores 90.2%. ROC-AUC is used throughout instead.

## Correlations

Strongest against `interest_rate` (negative means cheaper):

| column | corr_with_interest_rate |
|---|---|
| credit_score | -0.54 |
| loan_amount_lakh | -0.146 |
| age | -0.077 |
| experience_yrs | -0.076 |
| bank_relationship_yrs | -0.042 |

Strongest against `default_12m`:

| column | corr_with_default |
|---|---|
| dependents | 0.03 |
| credit_utilisation_pct | 0.09 |
| past_delinquencies | 0.127 |
| interest_rate | 0.14 |
| loan_amount_lakh | 0.182 |

No pair of features is strongly collinear, so nothing had to be dropped for that reason.

## Rate and default by credit score band

| band | mean_rate | default_rate | n |
|---|---|---|---|
| <650 | 14.296 | 0.2339 | 342 |
| 650-700 | 12.597 | 0.1326 | 626 |
| 700-750 | 11.308 | 0.0956 | 1025 |
| 750-800 | 10.513 | 0.0643 | 996 |
| 800-850 | 9.691 | 0.038 | 553 |
| 850+ | 9.467 | 0.0504 | 238 |

## By loan purpose

| loan_purpose | mean_rate | default_rate | n |
|---|---|---|---|
| Home | 9.379 | 0.132 | 1032 |
| Gold | 9.874 | 0.051 | 314 |
| Car | 10.124 | 0.08 | 727 |
| Education | 10.749 | 0.075 | 387 |
| Business | 13.124 | 0.087 | 471 |
| Personal | 13.752 | 0.103 | 1069 |

## By employment type

| employment | mean_rate | default_rate | n |
|---|---|---|---|
| Business | 11.169 | 0.081 | 688 |
| Salaried | 11.276 | 0.085 | 2179 |
| Self-employed | 11.33 | 0.113 | 734 |
| Gig worker | 11.556 | 0.163 | 399 |

## Five insights that changed the model

**1. The missing credit score is a customer segment, not a data gap.**
220 train rows (5.5%) and 87 test rows (5.8%) have no credit score, spread evenly
across employment and purpose. Those borrowers price 1.2 points higher (12.42
against 11.23) and default at 14.5% against 9.5%. Imputing the median would
remove the clearest signal in the column, so the pipeline keeps a `cs_missing`
flag and treats a blank as its own credit band.

**2. Interest rate is a step function of credit score, not a line.**
Looking at the band table above, the rate is flat inside each 50 point band and
drops at the boundary. A linear `credit_score` term explains 0.91 of the variance
where the correct specification explains 0.96. This one finding was worth more
than every tuning run that followed.

**3. Loan purpose is the second biggest price driver, and it is not ordered.**
The spread runs from Personal at 13.75 down to Home at 9.38, a 4.4 point gap
between otherwise identical borrowers. The order is neither alphabetical nor by
risk: Home is the cheapest to price but the most likely to default, because it is
secured. Encoding purpose as an integer instead of one-hot costs about 0.51 of R2.

**4. Employment type barely moves the price but moves default a lot.**
Rate by employment spans only 0.4 points, while default rate spans 8.1% for
Business to 16.3% for Gig worker, a factor of two. The two targets are driven by
different things, which is why one model cannot serve both.

**5. The outliers are real loans, not errors.**
`loan_amount_lakh` reaches 213 and `income_lakh` reaches 48.6. These are large
Home and Business loans and the rate model handles them linearly. Winsorising
them made cross validation worse. The only transform that helped was `log` on
loan amount, worth 0.0004 of R2.

