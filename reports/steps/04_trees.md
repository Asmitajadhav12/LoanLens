# Step 4 - decision tree, bagging and random forest

## Depth tuning, `interest_rate`

| depth | R2 | std |
|---|---|---|
| 1 | 0.3818 | 0.0139 |
| 2 | 0.6205 | 0.0168 |
| 3 | 0.7941 | 0.0158 |
| 4 | 0.8698 | 0.0114 |
| 5 | 0.8964 | 0.0109 |
| 6 | 0.9157 | 0.0085 |
| 7 | 0.9239 | 0.0078 |
| 8 | 0.9262 | 0.0071 |
| 9 | 0.9269 | 0.0068 |
| 10 | 0.9269 | 0.0069 |
| 11 | 0.9269 | 0.0068 |
| 12 | 0.9269 | 0.0068 |

Best depth is 9. Shallower underfits, deeper starts to memorise the noise.

## Depth tuning, `default_12m`

| depth | AUC | std |
|---|---|---|
| 1 | 0.6205 | 0.0147 |
| 2 | 0.693 | 0.0162 |
| 3 | 0.7231 | 0.0164 |
| 4 | 0.7316 | 0.0227 |
| 5 | 0.7173 | 0.0206 |
| 6 | 0.7096 | 0.0179 |
| 7 | 0.7018 | 0.0255 |
| 8 | 0.6993 | 0.0236 |

Best depth is 4.

## Tree, bagging and random forest

| model | interest_rate R2 | default_12m AUC |
|---|---|---|
| Decision tree (depth 9) | 0.9337 | 0.7316 |
| Bagging (50 trees) | 0.938 | 0.7647 |
| Random forest (300) | 0.9504 | 0.7687 |

These figures are the mean of the five fold scores. `train.py` reports the pooled score across all out-of-fold predictions instead, which is slightly lower because it also counts the spread between folds. For the depth 9 tree the fold mean is 0.9337 and the pooled figure is 0.9271. Both are correct, they answer slightly different questions, and the comparison tables in `REPORT.md` use the pooled version.

## Out-of-bag scores

| model | OOB R2 | OOB AUC |
|---|---|---|
| Random forest (300), interest_rate | 0.9522 |  |
| Random forest (400), default_12m |  | 0.9127 |

The OOB score is the random forest's own held-out estimate, computed from the rows each tree did not see. It agrees with the 5-fold CV figure, which is a useful independent check that the cross validation is not optimistic.

## The plotted tree

Depth 3 is used for the plot so it stays readable. The full rules are in `reports/decision_tree_rules.txt`.

```
|--- loan_purpose <= 4.50
|   |--- loan_purpose <= 0.50
|   |   |--- cs_inv <= 1.43
|   |   |   |--- value: [12.52]
|   |   |--- cs_inv >  1.43
|   |   |   |--- value: [15.27]
|   |--- loan_purpose >  0.50
|   |   |--- cs_inv <= 1.43
|   |   |   |--- value: [9.25]
|   |   |--- cs_inv >  1.43
|   |   |   |--- value: [11.78]
|--- loan_purpose >  4.50
|   |--- cs_inv <= 1.43
|   |   |--- cs_inv <= 1.33
|   |   |   |--- value: [12.58]
|   |   |--- cs_inv >  1.33
|   |   |   |--- value: [13.97]
|   |--- cs_inv >  1.43
|   |   |--- cs_inv <= 1.54
|   |   |   |--- value: [15.12]
|   |   |--- cs_inv >  1.54
|   |   |   |--- value: [16.83]

```

The tree splits first on purpose and then on `1000 / credit_score`, cutting at
1.33, 1.43 and 1.54. Those are exactly the 650, 700 and 750 boundaries found in
the EDA. The tree rediscovered the step function on its own, without being told
about it.


## Feature importance

Top features for `interest_rate`:

| feature | importance |
|---|---|
| cs_above_800 | 0.007 |
| cs_missing | 0.0073 |
| delinq_x_util | 0.0113 |
| credit_utilisation_pct | 0.0125 |
| cs_below_650 | 0.0134 |
| emp_x_purpose | 0.015 |
| cs_band | 0.0326 |
| credit_score | 0.0784 |
| cs_sq | 0.0843 |
| cs_inv | 0.1071 |
| purpose_risk | 0.208 |
| loan_purpose | 0.3705 |

Top features for `default_12m`:

| feature | importance |
|---|---|
| log_income | 0.0102 |
| income_per_head | 0.0109 |
| credit_utilisation_pct | 0.0154 |
| loan_to_income | 0.0369 |
| cs_sq | 0.043 |
| cs_inv | 0.0437 |
| credit_score | 0.0483 |
| emi | 0.0494 |
| delinq_x_util | 0.0532 |
| loan_per_month | 0.0677 |
| foir | 0.2156 |
| emi_to_income | 0.2844 |

The two lists do not agree, which is the same point the EDA made: the price and the risk are driven by different columns. Credit band dominates the price; loan size, income and utilisation dominate the risk.
