# Which script proves which step

Each row maps a step on the hackathon checklist to the script that produces its
evidence and the file the evidence lands in. Every script is standalone.

| step | script | evidence it writes |
|---|---|---|
| 1. EDA and data quality | `steps/01_eda.py` | `reports/steps/01_eda.md` with missing values, outliers, distributions, target skew, class balance, correlations and five written insights; `reports/figures/eda_*.png` |
| 2. Features and leak-free pipeline | `steps/02_pipeline.py` | `reports/steps/02_pipeline.md` with the ColumnTransformer, 5-fold CV, and a leakage demonstration |
| 3. Regression family | `steps/03_regression_family.py` | `reports/steps/03_regression_family.md` with Linear, Polynomial, Ridge, Lasso, Elastic Net, raw vs log target, the coefficients read out, and logistic regression |
| 4. Tree, bagging, random forest | `steps/04_trees.py` | `reports/steps/04_trees.md` with the depth grid, plotted tree, OOB scores and importances; `reports/figures/tree_depth_tuning.png`, `decision_tree.png`, `rf_feature_importance.png` |
| 5. Boosting | `steps/05_boosting.py` | `reports/steps/05_boosting.md` with AdaBoost, XGBoost under `RandomizedSearchCV`, and early stopping |
| 6. Neural network | `steps/06_ann.py` | `reports/steps/06_ann.md` with both MLPs, learning curves and the comparison against the trees; `reports/figures/ann_learning_curves.png`, `ann_size_curve.png` |
| 7. Evaluation and selection | `steps/07_evaluation.py` | `reports/steps/07_evaluation.md` with the full comparison table, confusion matrices, ROC, residuals and the threshold analysis; `reports/model_table.csv`, `reports/metrics.json` |
| Final. Model card and app | `MODEL_CARD.md`, `app.py` | the model card, and a Streamlit app that loads `models/` and scores one applicant on both targets |

## Running everything

```bash
./run_all.sh
```

Or one at a time, in this order:

```bash
python steps/01_eda.py
python steps/02_pipeline.py
python steps/03_regression_family.py
python steps/04_trees.py
python steps/05_boosting.py
python steps/06_ann.py
python train.py
python steps/07_evaluation.py
python fairness.py
```

`train.py` has to run before `steps/07_evaluation.py`, because step 7 reads
`reports/model_table.csv` and the saved models in `models/`.
