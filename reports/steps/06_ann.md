# Step 6 - neural network

The network is an sklearn `MLPRegressor` (64-32) and `MLPClassifier` (32-16).
Inputs are standard-scaled inside the same `ColumnTransformer` used by the linear
models, so nothing touches the validation fold. Early stopping holds back 15% of
each training fold and stops when the validation score has not improved for 30
epochs (regressor) or 40 (classifier).


## 5-fold CV

| model | target | metric | score | std |
|---|---|---|---|---|
| MLP (64-32) | interest_rate | R2 | 0.9269 | 0.0032 |
| MLP (32-16) | default_12m | AUC | 0.7649 | 0.0175 |

## Against the tree models

| model | interest_rate R2 | default_12m AUC |
|---|---|---|
| Decision tree | 0.9271 | 0.7314 |
| Bagging | 0.9382 | 0.7606 |
| Random forest | 0.9506 | 0.765 |
| XGBoost | 0.9605 | 0.7775 |
| ANN (this step) | 0.9269 | 0.7649 |

## Reading the learning curves

Both traces are in `reports/figures/ann_learning_curves.png`. Training loss keeps
falling while the validation score flattens or turns down, which is the ordinary
overfitting shape and is why early stopping is on. The number of epochs actually
run is well below the cap of 1200 and 1500, so the cap is not what is binding.

`ann_size_curve.png` shows validation R2 against training set size. The curve is
still creeping up at 4000 rows and has not plateaued, which says the model is
data-limited rather than capacity-limited. That is the argument for more rows, not
a bigger network.

## Verdict

The network lands below plain OLS on the rate target (0.927 against 0.956) and
below logistic regression on the default target (0.764 against 0.788). For 4000
rows of mostly linear signal that is the expected result. A network earns its
place when there is a genuinely non-linear boundary and enough data to find it,
and this dataset has neither. It still goes into the blend with a small weight,
because a slightly different error pattern is worth something even when the
individual score is worse.

