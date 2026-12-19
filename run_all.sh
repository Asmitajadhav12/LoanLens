#!/usr/bin/env bash
# Runs the seven step scripts in order, then the master pipeline and the fairness check.
# Each step writes its own report to reports/steps/ and its figures to reports/figures/.
set -e

echo "Step 1 - EDA and data quality"
python steps/01_eda.py

echo "Step 2 - features and the leak-free pipeline"
python steps/02_pipeline.py

echo "Step 3 - regression family and logistic regression"
python steps/03_regression_family.py

echo "Step 4 - decision tree, bagging and random forest"
python steps/04_trees.py

echo "Step 5 - AdaBoost and XGBoost"
python steps/05_boosting.py

echo "Step 6 - neural network"
python steps/06_ann.py

echo "Master pipeline - all models, blending, submission"
python train.py

echo "Step 7 - evaluation and model selection"
python steps/07_evaluation.py

echo "Fairness and approval threshold"
python fairness.py

echo
echo "Done. submission.csv is in the repo root, reports in reports/."
