# Step 5 - AdaBoost and XGBoost

## AdaBoost and XGBoost, 5-fold CV

| model | target | score | std |
|---|---|---|---|
| AdaBoost (200, depth 4) | interest_rate | 0.9154 | 0.008 |
| AdaBoost (200, depth 2) | default_12m | 0.7591 | 0.0265 |
| XGBoost (random search) | interest_rate | 0.9614 | 0.0042 |
| XGBoost (random search) | default_12m | 0.7799 | 0.0321 |

## Random search

`RandomizedSearchCV` with 8 draws and 3-fold inner CV, scored on R2 for the rate target and ROC-AUC for the default target.

| target | best inner score | params |
|---|---|---|
| interest_rate | 0.9605 | subsample=0.7, n_estimators=500, min_child_weight=1, max_depth=3, learning_rate=0.03, colsample_bytree=0.7 |
| default_12m | 0.7666 | subsample=0.7, n_estimators=300, min_child_weight=1, max_depth=2, learning_rate=0.02, colsample_bytree=0.5 |

The search is deliberately small. With 4000 rows a wide search mostly fits noise, and the winning parameters barely differ from the hand-set ones. That is why the final models use fixed sensible parameters rather than the search output.

## Early stopping

Each XGBoost model is given 2000 rounds and told to stop when the validation score has not improved for 50 rounds. The best round is recorded per fold.

| target | metric | score | std | best_round_mean | best_round_max |
|---|---|---|---|---|---|
| interest_rate | R2 | 0.9612 | 0.0039 | 698 | 900 |
| default_12m | AUC | 0.777 | 0.038 | 208 | 436 |

Early stopping lands in the low hundreds of rounds rather than the full 2000, which is the practical point: the model stops improving long before the round budget runs out, and training beyond that only adds variance.

## What boosting did and did not buy

XGBoost is the best single model on `interest_rate` (R2 around 0.960 against 0.956 for plain OLS). On `default_12m` both boosters sit near 0.78 and still lose to logistic regression at 0.7875. Boosting is the right tool for the price and the wrong tool for the risk, which is the clearest single result in this project.
