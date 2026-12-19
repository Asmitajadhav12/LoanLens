# LoanLens - retail lending: interest rate and default risk

Case study for the Saarthi360 hackathon. Two models are trained on the same loan
application record:

| target | type | what it means | metric |
|---|---|---|---|
| `interest_rate` | regression | annual rate we would offer, in percent | R2, RMSE, MAE |
| `default_12m` | classification | 1 if the borrower defaults within 12 months (about 10% of rows) | ROC-AUC, F1 |

The leaderboard score is 50 x R2 + 50 x Gini, where Gini = 2 x AUC - 1.

The original project overview is kept in `docs/PROJECT_OVERVIEW.md`.

## Results

All numbers are 5-fold cross validation on the 4000 training rows.

| target | best single model | final blend |
|---|---|---|
| `interest_rate` | XGBoost, R2 = 0.9605 | **R2 = 0.9617**, RMSE 0.469, MAE 0.373 |
| `default_12m` | Logistic regression, AUC = 0.7875 | **AUC = 0.7887**, Gini 0.577 |

Projected leaderboard score is about 77 out of 100. The public leaderboard is
scored on 750 rows, so one submission carries roughly plus or minus 1.5 points
of sampling noise.

## Running it

```
pip install -r requirements.txt
./run_all.sh             # every step, then the submission and the fairness check
```

Or one piece at a time:

```
python steps/01_eda.py               # EDA
python steps/02_pipeline.py          # pipeline and leakage check
python steps/03_regression_family.py # linear models, raw vs log, coefficients
python steps/04_trees.py             # tree, bagging, random forest, OOB
python steps/05_boosting.py          # AdaBoost and XGBoost
python steps/06_ann.py               # neural network
python train.py                      # everything together, writes submission.csv
python steps/07_evaluation.py        # comparison table and figures
python fairness.py                   # fairness and threshold
streamlit run app.py                 # the demo app
```

`train.py` is deterministic (random_state = 42) and takes about three minutes.
It writes:

```
submission.csv                 leaderboard file, 1500 rows
reports/model_table.csv        every model, every metric, CV mean and std
reports/metrics.json           headline numbers and blend weights
reports/figures/               ROC, confusion matrix, residuals, importances, tree
models/rate_model.joblib       fitted blend for interest_rate
models/default_model.joblib    fitted blend for default_12m
```

## Folder structure

```
steps/01_eda.py             EDA and data quality, writes reports/steps/01_eda.md
steps/02_pipeline.py        the ColumnTransformer, CV, and a leakage demonstration
steps/03_regression_family.py  linear, polynomial, Ridge, Lasso, Elastic Net, raw vs log, coefficients
steps/04_trees.py           depth tuning, plotted tree, bagging, random forest, OOB, importances
steps/05_boosting.py        AdaBoost, XGBoost with random search and early stopping
steps/06_ann.py             MLP for both targets, learning curves
steps/07_evaluation.py      comparison table, confusion matrix, ROC, residuals, threshold
steps/_common.py            shared helpers for the step scripts

train.py             all models together, blending, submission.csv
fairness.py          fairness check and approval threshold analysis
app.py               Streamlit app for one applicant
src/features.py      all feature engineering
src/blend.py         the weighted-average model object
run_all.sh           runs every step in order
reports/steps/       one markdown report per step
reports/figures/     every figure
models/              saved models used by the app
REPORT.md            the combined write-up
MODEL_CARD.md        data, models, metrics, limits, fairness
```

Each step script is standalone: run any one of them on its own and it produces its
own report and figures. `run_all.sh` runs them all in order.

## Step by step

`STEPS.md` maps each checklist item to the script that proves it. Each step script
writes its own report into `reports/steps/`.

## What the write-up covers

1. EDA and data quality
2. Feature engineering and the leak-free pipeline
3. Regression family for `interest_rate`
4. Decision tree, bagging and random forest
5. Boosting (AdaBoost, XGBoost, LightGBM)
6. The neural network
7. Evaluation, error analysis and the approval threshold

`REPORT.md` has the tables and the reasoning behind each choice. `MODEL_CARD.md`
has the summary a reviewer would ask for.

## Two things worth knowing before reading the numbers

The `interest_rate` target is very close to a deterministic formula plus noise.
Once the credit score is modelled as a step function instead of a straight line,
R2 reaches about 0.96 and stops. The residual is Gaussian with a standard
deviation of about 0.48 percentage points and shows no structure against any
feature, so there is not much left to tune.

The `default_12m` target is additive. Logistic regression beats every tree,
forest and booster on it, which only happens when there are no interactions
worth finding.
