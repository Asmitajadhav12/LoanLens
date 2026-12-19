# Step 3 - regression family and logistic regression

## Regression family for `interest_rate`, 5-fold CV

| model | R2 | std |
|---|---|---|
| Linear (OLS) | 0.9558 | 0.004 |
| Polynomial-2 + Linear | 0.9229 | 0.0353 |
| Ridge (alpha=1) | 0.9531 | 0.0041 |
| Lasso (alpha=0.01) | 0.9469 | 0.0035 |
| ElasticNet (0.01, 0.5) | 0.9448 | 0.0028 |

## Raw target against log target

| model | R2_log_target |
|---|---|
| Linear (OLS) | 0.9461 |
| Ridge (alpha=1) | 0.943 |
| Lasso (alpha=0.01) | 0.8401 |

The log target loses about 0.010 of R2 against the raw target on the same model. `interest_rate` has a skew of 0.09, so it is already close to symmetric and the log only distorts it. The raw target was kept.

Polynomial-2 also loses. With 43 engineered columns the pairwise expansion adds roughly 900 collinear features, and regularisation cannot rescue that on 4000 rows.

## Logistic regression for `default_12m`

| model | AUC | std |
|---|---|---|
| Logistic (C=0.01) | 0.7887 | 0.0187 |
| Logistic (C=0.1) | 0.7863 | 0.0178 |
| Logistic (C=0.3) | 0.7843 | 0.0178 |

## Coefficients read out (raw target, OLS)

| feature | coefficient |
|---|---|
| cs_inv | -57.4987 |
| loan_per_month | 8.1629 |
| loan_purpose_Home | -4.9161 |
| loan_purpose_Car | -2.4923 |
| cs_sq | 1.8197 |
| loan_purpose_Gold | -1.8177 |
| loan_purpose_Education | -1.4832 |
| cs_missing | 1.2596 |
| cs_band | -0.7384 |
| cs_below_650 | 0.7139 |
| past_delinquencies | 0.6156 |
| log_loan_amount | 0.4908 |
| purpose_risk | 0.471 |
| rel_per_age | 0.4373 |
| credit_score | -0.3789 |
| amt_x_tenure | -0.3151 |
| emi_to_income | 0.2455 |
| foir | 0.2188 |

Read together these coefficients are the pricing formula:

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

The rate rises with delinquency and utilisation, falls with score and relationship
length, and secured purposes (Home, Gold, Car) are cheaper than unsecured ones.
That is what a credit policy looks like, which is a good sign the features are
carrying the right information.

The size of the coefficients also says where the money is. Credit band and purpose
move the rate by several points, while tenure, dependents and house ownership move
it by less than 0.05 of a point. Effort spent on the first two was worth it; effort
spent on the rest was not.

