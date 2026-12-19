# Step 2 - features and the leak-free pipeline

`src/features.py` builds 43 columns from the 16 raw ones. Every transformation there is a pure function of the input row, so it can be applied before splitting without leaking.

## The pipeline

```python
Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical_columns),
    ])),
    ("model", LogisticRegression(C=0.01, max_iter=8000)),
])
```

The imputer, the scaler and the encoder are all fitted inside each training fold. Nothing is fitted on the validation fold and nothing is fitted on the whole dataset before splitting.

## Engineered features

| feature | why |
|---|---|
| credit_score band and cs_missing | the rate moves in 50 point steps, and a blank score is its own segment |
| emi | reducing balance EMI on the requested loan |
| foir | EMI over monthly income, plus 3 percent per existing EMI |
| loan_to_income | leverage |
| income_per_head | income divided by dependents plus one |
| delinq_flag, delinq_x_util | repayment behaviour |
| util_band, high_util | credit card behaviour |
| exp_ratio, rel_per_age | stability |
| emp_risk, purpose_risk | the risk ordering found in EDA, as one number |

## 5-fold CV, everything inside the pipeline

ROC-AUC 0.7887 +/- 0.0187 across the five folds.

## What leakage would have cost

To show the difference, the same model was refitted after scaling on all 4000 rows before splitting, which is the mistake this step is checking for.

| setup | auc |
|---|---|
| scaler fitted inside the pipeline (correct) | 0.7887 |
| scaler fitted on all rows before splitting (leaky) | 0.7884 |

The gap is small here because scaling carries almost no information from the validation fold. That is exactly why leakage is dangerous: it does not announce itself, and on a target encoder or a target-derived feature the same mistake would inflate the score by a lot while looking perfectly normal.

## Applied to test

After fitting on all 4000 rows the pipeline scores the 1500 test rows directly, with no manual preprocessing step in between. Mean predicted risk on test is 0.101 against 0.098 in train.
