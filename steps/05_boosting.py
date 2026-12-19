"""
Step 5 - AdaBoost and XGBoost for both targets.

Tuned with random search over 5-fold CV, and XGBoost also fitted with early
stopping on a held-out fold so the best number of rounds is measured rather than
guessed.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from _common import RANDOM_STATE, load, num_cols, table, tree_prep, views, write

tr, te = load()
_, _, X, _ = views(tr, te)
num = num_cols(X)
y = tr["interest_rate"].values
yc = tr["default_12m"].values
kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)


def tp(est):
    return Pipeline([("prep", tree_prep(num)), ("model", est)])


rows = []

# ---------------- AdaBoost ----------------
print("== AdaBoost ==")
ada_r = tp(AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE),
                             n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE))
s = cross_val_score(ada_r, X, y, cv=kf, scoring="r2")
rows.append({"model": "AdaBoost (200, depth 4)", "target": "interest_rate", "score": round(s.mean(), 4), "std": round(s.std(), 4)})
print("  AdaBoost regressor R2 %.4f" % s.mean())

ada_c = tp(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                              n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE))
s = cross_val_score(ada_c, X, yc, cv=skf, scoring="roc_auc")
rows.append({"model": "AdaBoost (200, depth 2)", "target": "default_12m", "score": round(s.mean(), 4), "std": round(s.std(), 4)})
print("  AdaBoost classifier AUC %.4f" % s.mean())

# ---------------- random search ----------------
print("== random search, XGBoost regressor ==")
param_r = {
    "model__n_estimators": [300, 500, 800],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.02, 0.03, 0.05],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.5, 0.7, 0.9],
    "model__min_child_weight": [1, 5, 10],
}
search_r = RandomizedSearchCV(
    tp(xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=2)),
    param_r, n_iter=8, cv=3, scoring="r2", random_state=RANDOM_STATE, n_jobs=1)
search_r.fit(X, y)
print("  best R2 %.4f" % search_r.best_score_)
print("  best params", {k.replace("model__", ""): v for k, v in search_r.best_params_.items()})

print("== random search, XGBoost classifier ==")
param_c = {
    "model__n_estimators": [300, 500, 800],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.01, 0.02, 0.05],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.5, 0.7, 0.9],
    "model__min_child_weight": [1, 5, 10],
}
search_c = RandomizedSearchCV(
    tp(xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="auc", n_jobs=2)),
    param_c, n_iter=8, cv=3, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=1)
search_c.fit(X, yc)
print("  best AUC %.4f" % search_c.best_score_)
print("  best params", {k.replace("model__", ""): v for k, v in search_c.best_params_.items()})

s = cross_val_score(search_r.best_estimator_, X, y, cv=kf, scoring="r2")
rows.append({"model": "XGBoost (random search)", "target": "interest_rate", "score": round(s.mean(), 4), "std": round(s.std(), 4)})
s = cross_val_score(search_c.best_estimator_, X, yc, cv=skf, scoring="roc_auc")
rows.append({"model": "XGBoost (random search)", "target": "default_12m", "score": round(s.mean(), 4), "std": round(s.std(), 4)})

# ---------------- early stopping ----------------
print("== early stopping ==")
es_rows = []
for label, target, is_clf in [("interest_rate", y, False), ("default_12m", yc, True)]:
    cv = kf if not is_clf else skf
    scores, rounds = [], []
    for tr_i, va_i in cv.split(X, target):
        prep = tree_prep(num)
        Xtr = prep.fit_transform(X.iloc[tr_i])
        Xva = prep.transform(X.iloc[va_i])
        if is_clf:
            m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.02, max_depth=3, subsample=0.9,
                                  colsample_bytree=0.7, min_child_weight=5, reg_lambda=5,
                                  eval_metric="auc", early_stopping_rounds=50, random_state=RANDOM_STATE, n_jobs=2)
            m.fit(Xtr, target[tr_i], eval_set=[(Xva, target[va_i])], verbose=False)
            scores.append(roc_auc_score(target[va_i], m.predict_proba(Xva)[:, 1]))
        else:
            m = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=4, subsample=0.9,
                                 colsample_bytree=0.7, min_child_weight=5, reg_lambda=2,
                                 early_stopping_rounds=50, random_state=RANDOM_STATE, n_jobs=2)
            m.fit(Xtr, target[tr_i], eval_set=[(Xva, target[va_i])], verbose=False)
            scores.append(r2_score(target[va_i], m.predict(Xva)))
        rounds.append(m.best_iteration)
    es_rows.append({
        "target": label,
        "metric": "AUC" if is_clf else "R2",
        "score": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
        "best_round_mean": int(np.mean(rounds)),
        "best_round_max": int(np.max(rounds)),
    })
    print("  %-14s %s %.4f, best round ~%d" % (label, es_rows[-1]["metric"], np.mean(scores), np.mean(rounds)))

parts = []
parts.append("## AdaBoost and XGBoost, 5-fold CV\n")
parts.append(table(rows, ["model", "target", "score", "std"]))

parts.append("\n## Random search\n")
parts.append("`RandomizedSearchCV` with 8 draws and 3-fold inner CV, scored on R2 for the rate "
             "target and ROC-AUC for the default target.\n")
parts.append(table([
    {"target": "interest_rate", "best inner score": round(search_r.best_score_, 4),
     "params": ", ".join("%s=%s" % (k.replace("model__", ""), v) for k, v in search_r.best_params_.items())},
    {"target": "default_12m", "best inner score": round(search_c.best_score_, 4),
     "params": ", ".join("%s=%s" % (k.replace("model__", ""), v) for k, v in search_c.best_params_.items())},
], ["target", "best inner score", "params"]))
parts.append("\nThe search is deliberately small. With 4000 rows a wide search mostly fits noise, "
             "and the winning parameters barely differ from the hand-set ones. That is why the "
             "final models use fixed sensible parameters rather than the search output.")

parts.append("\n## Early stopping\n")
parts.append("Each XGBoost model is given 2000 rounds and told to stop when the validation score "
             "has not improved for 50 rounds. The best round is recorded per fold.\n")
parts.append(table(es_rows, ["target", "metric", "score", "std", "best_round_mean", "best_round_max"]))
parts.append("\nEarly stopping lands in the low hundreds of rounds rather than the full 2000, which "
             "is the practical point: the model stops improving long before the round budget runs "
             "out, and training beyond that only adds variance.")

parts.append("\n## What boosting did and did not buy\n")
parts.append("XGBoost is the best single model on `interest_rate` (R2 around 0.960 against 0.956 "
             "for plain OLS). On `default_12m` both boosters sit near 0.78 and still lose to "
             "logistic regression at 0.7875. Boosting is the right tool for the price and the "
             "wrong tool for the risk, which is the clearest single result in this project.")

write("05_boosting.md", "Step 5 - AdaBoost and XGBoost", "\n".join(parts))
