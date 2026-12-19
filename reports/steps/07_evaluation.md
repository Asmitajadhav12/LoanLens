# Step 7 - evaluation and model selection

## Every model, every metric

### `interest_rate`, 5-fold CV

| model | R2 | RMSE | MAE | CV mean | CV std |
|---|---|---|---|---|---|
| Linear (OLS) | 0.9559 | 0.503 | 0.398 | 0.9558 | 0.004 |
| Ridge (alpha=1) | 0.9532 | 0.518 | 0.409 | 0.9531 | 0.0041 |
| Lasso (alpha=0.01) | 0.947 | 0.551 | 0.438 | 0.9469 | 0.0035 |
| ElasticNet (0.01, 0.5) | 0.9449 | 0.562 | 0.447 | 0.9448 | 0.0028 |
| Polynomial-2 + Ridge | 0.9439 | 0.567 | 0.438 | 0.9437 | 0.0064 |
| Decision Tree (depth 9) | 0.9271 | 0.646 | 0.509 | 0.9269 | 0.0068 |
| Bagging (50 trees) | 0.9382 | 0.595 | 0.468 | 0.938 | 0.0069 |
| Random Forest (300) | 0.9506 | 0.532 | 0.421 | 0.9504 | 0.0054 |
| AdaBoost (200) | 0.9156 | 0.695 | 0.554 | 0.9154 | 0.008 |
| XGBoost | 0.9605 | 0.476 | 0.379 | 0.9604 | 0.0035 |
| LightGBM | 0.9595 | 0.482 | 0.383 | 0.9593 | 0.0038 |
| MLP (64-32) | 0.9271 | 0.646 | 0.507 | 0.9269 | 0.0032 |
| BLEND (final) | 0.9617 | 0.469 | 0.373 | 0.9617 | - |

### `default_12m`, 5-fold stratified CV

| model | AUC | Gini | acc | prec | rec | F1 | CV mean | CV std |
|---|---|---|---|---|---|---|---|---|
| Logistic (C=0.01) | 0.7875 | 0.5751 | 0.915 | 0.802 | 0.167 | 0.276 | 0.7887 | 0.0187 |
| Logistic (C=0.3) | 0.7841 | 0.5681 | 0.915 | 0.748 | 0.197 | 0.312 | 0.7843 | 0.0178 |
| Decision Tree (depth 4) | 0.7314 | 0.4628 | 0.754 | 0.219 | 0.595 | 0.32 | 0.7316 | 0.0227 |
| Bagging (50 trees) | 0.7606 | 0.5213 | 0.912 | 0.689 | 0.182 | 0.288 | 0.7647 | 0.0299 |
| Random Forest (400) | 0.765 | 0.5301 | 0.912 | 0.697 | 0.177 | 0.282 | 0.7687 | 0.0316 |
| AdaBoost (200) | 0.7545 | 0.5089 | 0.915 | 0.845 | 0.154 | 0.26 | 0.7591 | 0.0265 |
| XGBoost | 0.7775 | 0.555 | 0.912 | 0.697 | 0.177 | 0.282 | 0.7788 | 0.0315 |
| LightGBM | 0.7793 | 0.5585 | 0.913 | 0.705 | 0.19 | 0.299 | 0.7806 | 0.0326 |
| MLP (32-16) | 0.7638 | 0.5277 | 0.912 | 0.67 | 0.192 | 0.299 | 0.7649 | 0.0175 |
| BLEND (final) | 0.7889 | 0.5779 | 0.915 | 0.791 | 0.174 | 0.286 | 0.7889 | - |

Metrics are computed on out-of-fold predictions, so no row is scored by a model that saw it. `CV mean` and `CV std` are the fold-to-fold mean and standard deviation of the primary metric.

## Confusion matrix

At the 0.50 threshold:

|  | predicted good | predicted default |
|---|---|---|
| actual good | 3592 | 18 |
| actual default | 322 | 68 |

Precision 0.791, recall 0.174, F1 0.286.

## Threshold choice

The threshold is a business decision, not a modelling one. Expected profit per application is (1 - PD) x net interest income - PD x LGD x principal, with LGD at 60 percent of principal, a 7 percent funding cost and a 55 percent average outstanding balance.

| threshold | approval_rate | income_cr | loss_cr | net_cr |
|---|---|---|---|---|
| 0.05 | 0.37 | 12.65 | 1.45 | 11.2 |
| 0.1 | 0.704 | 28.77 | 5.38 | 23.39 |
| 0.15 | 0.837 | 35.49 | 8.2 | 27.29 |
| 0.2 | 0.893 | 38.72 | 9.97 | 28.75 |
| 0.25 | 0.929 | 40.8 | 12.33 | 28.47 |
| 0.3 | 0.947 | 41.66 | 14.16 | 27.5 |
| 0.35 | 0.958 | 42.44 | 14.96 | 27.48 |
| 0.4 | 0.968 | 42.98 | 17.33 | 25.66 |
| 0.45 | 0.974 | 43.2 | 18.59 | 24.61 |
| 0.5 | 0.978 | 43.67 | 19.32 | 24.35 |
| 0.55 | 0.98 | 43.72 | 19.69 | 24.03 |
| 0.6 | 0.984 | 43.86 | 21.59 | 22.28 |

The best threshold on this sample is **0.23**, with a net profit of 29.03 crore against 24.35 crore at the naive 0.50.

The best-F1 threshold is 0.19, which is a different answer, and the reason the two disagree is worth stating: F1 treats a missed default and a rejected good borrower as equally bad, and they are not. A missed default costs about seven times as much.

## Residuals

Residual standard deviation is 0.471 points, skew 0.014, excess kurtosis 0.011. That is close to Gaussian, and binned residual means against every feature stay inside sampling noise. The rate model has no systematic blind spot left.

## Final model and why

| target | final model | score | metric |
|---|---|---|---|
| interest_rate | blend of OLS, Ridge, RF, XGBoost, LightGBM, MLP | 0.9617 | R2 |
| default_12m | blend of two logistics, LightGBM, MLP, tree, XGBoost | 0.789 | ROC-AUC |

The rate model is a blend because six models with different error patterns average
to something slightly better than any one of them, and because the target is close
to a formula that several of them can approximate.

The default model is a blend weighted heavily towards logistic regression (about
80 percent across the two logistics), because the relationship really is additive.
The trees are in there for a small amount of diversity, not because they earned
their place on their own.

Both choices are justified by the table above rather than by preference. Where a
simpler model scored the same or better, the simpler model was kept.

