# How to push this to GitHub

This zip has no .git folder, so pick one of the two routes below.

## Route 1: drag and drop (fastest, no terminal)

1. Unzip this folder.
2. Open https://github.com/Asmitajadhav12/LoanLens
3. Click **Add file** then **Upload files**.
4. Drag everything from inside the unzipped folder onto the page.
5. Commit with a message like "Add models, evaluation and app".

Files that already exist will be replaced, which is what you want here.

## Route 2: git from a terminal

```bash
git clone https://github.com/Asmitajadhav12/LoanLens.git
cd LoanLens
# copy the contents of this zip over the clone, keeping docs/PROJECT_OVERVIEW.md
git add -A
git commit -m "Add LoanLens models, evaluation and app"
git push origin main
```

## What is in here

```
README.md            project write-up and results
STEPS.md             which script proves which checklist step
REPORT.md            EDA, comparison tables, error analysis, threshold, fairness
MODEL_CARD.md        data, models, metrics, limits, fairness
PUSH.md              this file
run_all.sh           runs every step in order

steps/01_eda.py            EDA and data quality
steps/02_pipeline.py       pipeline and leakage check
steps/03_regression_family.py
steps/04_trees.py          tree, bagging, random forest, OOB
steps/05_boosting.py       AdaBoost, XGBoost, random search, early stopping
steps/06_ann.py            neural network and learning curves
steps/07_evaluation.py     comparison table and figures
steps/_common.py           shared helpers

train.py             all models together, blending, writes submission.csv
fairness.py          fairness table and approval threshold cost curve
app.py               Streamlit app, one applicant, both targets
requirements.txt     dependencies
src/features.py      feature engineering
src/blend.py         the weighted average model object
train.csv            training data
test.csv             test data
sample_submission.csv
submission.csv       the leaderboard file
models/              fitted models used by the app
reports/steps/       one markdown report per step
reports/figures/     every figure
docs/PROJECT_OVERVIEW.md   the original project overview
```

## Running it

```bash
pip install -r requirements.txt
./run_all.sh          # every step, then submission.csv, then the fairness check
streamlit run app.py
```

Note: `train.py` needs the `libgomp` shared library for LightGBM on a bare
Debian box. On Windows or macOS the pip wheels bring it, so nothing to do.
