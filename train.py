"""
LoanLens - retail lending: interest rate and default risk.

One command reproduces every number in the report and rebuilds submission.csv:

    python train.py            # full run (~3-5 min)
    python train.py --fast     # skip the slow models

Outputs
-------
submission.csv               leaderboard file (id, interest_rate, default_12m)
reports/model_table.csv      every model, every metric, 5-fold CV mean +- std
reports/metrics.json         headline numbers used in the report and model card
reports/figures/*.png        ROC, confusion matrix, residuals, importances, tree
models/*.joblib              fitted final models + preprocessing (for the app)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import features as F  # noqa: E402
from blend import Blend  # noqa: E402

from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier, MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree  # noqa: E402

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402

RANDOM_STATE = 42
N_SPLITS = 5
CAT = ["employment", "loan_purpose", "tenure_cat"]
NUM = None  # filled after features are built

REPORT_DIR = os.path.join(HERE, "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
MODEL_DIR = os.path.join(HERE, "models")


# ----------------------------------------------------------------------------
# data + views
# ----------------------------------------------------------------------------
def load():
    train = pd.read_csv(os.path.join(HERE, "train.csv"))
    test = pd.read_csv(os.path.join(HERE, "test.csv"))
    return train, test


def make_views(train, test):
    """Two aligned views of the same engineered features.

    Xlin  -> object dtypes, one-hot encoded by a ColumnTransformer (linear models)
    Xtree -> integer codes (tree models, they split on ordinal position)
    """
    Xtr, Xte = F.build(train), F.build(test)
    num = [c for c in Xtr.columns if c not in CAT]
    global NUM
    NUM = num

    def lin_view(X):
        X = X.copy()
        for c in CAT:
            X[c] = X[c].astype(str)
        return X

    def tree_view(X):
        X = X.copy()
        for c in CAT:
            X[c] = pd.Categorical(X[c].astype(str)).codes
        return X

    return lin_view(Xtr), lin_view(Xte), tree_view(Xtr), tree_view(Xte), num


def linear_prep(num, cats=CAT, poly=False):
    steps = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cats),
    ]
    if poly:
        steps[0] = (
            "num",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("poly", PolynomialFeatures(2, include_bias=False, interaction_only=False)),
                ]
            ),
            num,
        )
    return ColumnTransformer(steps)


def lin_pipe(est, num, poly=False):
    return Pipeline([("prep", linear_prep(num, poly=poly)), ("model", est)])


def tree_prep(num):
    """Ordinal-encode the categoricals; trees only need an ordering, not dummies."""
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT,
            ),
        ]
    )


def tree_pipe(est, num):
    return Pipeline([("prep", tree_prep(num)), ("model", est)])


# ----------------------------------------------------------------------------
# model zoo
# ----------------------------------------------------------------------------
def regression_zoo(num, fast):
    z = {
        "Linear (OLS)": lin_pipe(LinearRegression(), num),
        "Ridge (alpha=1)": lin_pipe(Ridge(alpha=1.0, random_state=RANDOM_STATE), num),
        "Lasso (alpha=0.01)": lin_pipe(Lasso(alpha=0.01, max_iter=20000, random_state=RANDOM_STATE), num),
        "ElasticNet (0.01, 0.5)": lin_pipe(
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_STATE), num
        ),
        "Polynomial-2 + Ridge": lin_pipe(Ridge(alpha=50.0, random_state=RANDOM_STATE), num, poly=True),
        "Decision Tree (depth 9)": tree_pipe(DecisionTreeRegressor(max_depth=9, min_samples_leaf=40, random_state=RANDOM_STATE), num),
        "Bagging (50 trees)": tree_pipe(BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
            n_estimators=50,
            max_samples=0.8,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), num),
        "Random Forest (300)": tree_pipe(RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            max_features=0.4,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), num),
        "AdaBoost (200)": tree_pipe(AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE),
            n_estimators=200,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ), num),
        "XGBoost": tree_pipe(xgb.XGBRegressor(
            n_estimators=900,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_lambda=2,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), num),
        "LightGBM": tree_pipe(lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=2,
        ), num),
    }
    if not fast:
        z["MLP (64-32)"] = lin_pipe(
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                learning_rate_init=3e-3,
                max_iter=1200,
                early_stopping=True,
                n_iter_no_change=30,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            ),
            num,
        )
    return z


def classification_zoo(num, fast):
    z = {
        "Logistic (C=0.01)": lin_pipe(LogisticRegression(C=0.01, max_iter=8000, random_state=RANDOM_STATE), num),
        "Logistic (C=0.3)": lin_pipe(LogisticRegression(C=0.3, max_iter=8000, random_state=RANDOM_STATE), num),
        "Decision Tree (depth 4)": tree_pipe(DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=40, class_weight="balanced", random_state=RANDOM_STATE
        ), num),
        "Bagging (50 trees)": tree_pipe(BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=40, random_state=RANDOM_STATE),
            n_estimators=50,
            max_samples=0.8,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), num),
        "Random Forest (400)": tree_pipe(RandomForestClassifier(
            n_estimators=400,
            max_depth=6,
            min_samples_leaf=40,
            max_features=0.4,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), num),
        "AdaBoost (200)": tree_pipe(AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
            n_estimators=200,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ), num),
        "XGBoost": tree_pipe(xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.02,
            max_depth=2,
            subsample=0.9,
            colsample_bytree=0.5,
            min_child_weight=10,
            reg_lambda=5,
            random_state=RANDOM_STATE,
            eval_metric="auc",
            n_jobs=2,
        ), num),
        "LightGBM": tree_pipe(lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=4,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=5,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=2,
        ), num),
    }
    if not fast:
        z["MLP (32-16)"] = lin_pipe(
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=1e-2,
                learning_rate_init=3e-3,
                max_iter=1500,
                early_stopping=True,
                n_iter_no_change=40,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            ),
            num,
        )
    return z


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------
def evaluate_regression(models, X, y):
    kf = KFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows, oof = [], {}
    for name, m in models.items():
        t0 = time.time()
        pred = cross_val_predict(m, X, y, cv=kf, n_jobs=1)
        oof[name] = pred
        fold_r2 = []
        for tr_i, va_i in kf.split(X):
            mm = clone(m).fit(X.iloc[tr_i], y[tr_i])
            fold_r2.append(r2_score(y[va_i], mm.predict(X.iloc[va_i])))
        rows.append(
            {
                "target": "interest_rate",
                "model": name,
                "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
                "MAE": float(mean_absolute_error(y, pred)),
                "R2": float(r2_score(y, pred)),
                "cv_mean": float(np.mean(fold_r2)),
                "cv_std": float(np.std(fold_r2)),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(f"    {name:26s} R2={rows[-1]['R2']:.4f}  RMSE={rows[-1]['RMSE']:.4f}  ({rows[-1]['seconds']}s)")
    return pd.DataFrame(rows), oof


def evaluate_classification(models, X, y):
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows, oof = [], {}
    for name, m in models.items():
        t0 = time.time()
        prob = cross_val_predict(m, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
        oof[name] = prob
        pred = (prob >= 0.5).astype(int)
        fold_auc = []
        for tr_i, va_i in skf.split(X, y):
            mm = clone(m).fit(X.iloc[tr_i], y[tr_i])
            fold_auc.append(roc_auc_score(y[va_i], mm.predict_proba(X.iloc[va_i])[:, 1]))
        rows.append(
            {
                "target": "default_12m",
                "model": name,
                "accuracy": float(accuracy_score(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y, prob)),
                "gini": float(2 * roc_auc_score(y, prob) - 1),
                "cv_mean": float(np.mean(fold_auc)),
                "cv_std": float(np.std(fold_auc)),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(f"    {name:26s} AUC={rows[-1]['roc_auc']:.4f}  F1={rows[-1]['f1']:.4f}  ({rows[-1]['seconds']}s)")
    return pd.DataFrame(rows), oof


def tune_blend(oof, y, metric, maximize=True, steps=40):
    """Greedy hill-climb over non-negative weights on out-of-fold predictions."""
    names = list(oof.keys())
    P = np.column_stack([oof[n] for n in names])
    # start from the single best model
    scores = [metric(y, P[:, j]) for j in range(P.shape[1])]
    j0 = int(np.argmax(scores)) if maximize else int(np.argmin(scores))
    w = np.zeros(P.shape[1])
    w[j0] = 1.0
    best = scores[j0]
    for _ in range(steps):
        improved = False
        for j in range(P.shape[1]):
            for delta in (0.15, 0.07, 0.03):
                cand = w.copy()
                cand[j] += delta
                cand = cand / cand.sum()
                s = metric(y, P @ cand)
                better = s > best + 1e-7 if maximize else s < best - 1e-7
                if better:
                    best, w, improved = s, cand, True
        if not improved:
            break
    w = np.round(w, 3)
    w = w / w.sum()
    return {n: float(wi) for n, wi in zip(names, w) if wi > 1e-6}, best


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip MLP models")
    args = ap.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 72)
    print("LoanLens - interest rate (regression) + default risk (classification)")
    print("=" * 72)

    train, test = load()
    Xl_tr, Xl_te, Xt_tr, Xt_te, num = make_views(train, test)
    y_rate = train["interest_rate"].values
    y_def = train["default_12m"].values
    print(f"train {train.shape}   test {test.shape}   default rate {y_def.mean():.3%}")

    # ---------------- regression ----------------
    print("\n[1/6] Regression family - 5-fold CV")
    reg_zoo = regression_zoo(num, args.fast)
    reg_rows, reg_oof = evaluate_regression(reg_zoo, Xl_tr, y_rate)
    best_single_r2 = float(reg_rows["R2"].max())

    print("\n[2/6] Blending the best regressors (out-of-fold hill climb)")
    reg_w, reg_oof_r2 = tune_blend(reg_oof, y_rate, lambda t, p: r2_score(t, p), maximize=True)
    print("    weights:", reg_w, f"-> OOF R2 {reg_oof_r2:.4f}")
    reg_blend = Blend(models=[reg_zoo[k] for k in reg_w], weights=list(reg_w.values()), kind="regressor")
    reg_rows = pd.concat(
        [
            reg_rows,
            pd.DataFrame(
                [
                    {
                        "target": "interest_rate",
                        "model": "BLEND (final)",
                        "RMSE": float(np.sqrt(mean_squared_error(y_rate, np.column_stack([reg_oof[k] for k in reg_w]) @ np.array(list(reg_w.values()))))),
                        "MAE": float(mean_absolute_error(y_rate, np.column_stack([reg_oof[k] for k in reg_w]) @ np.array(list(reg_w.values())))),
                        "R2": float(reg_oof_r2),
                        "cv_mean": float(reg_oof_r2),
                        "cv_std": float("nan"),
                        "seconds": 0.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    # ---------------- classification ----------------
    print("\n[3/6] Classification family - 5-fold stratified CV")
    clf_zoo = classification_zoo(num, args.fast)
    clf_rows, clf_oof = evaluate_classification(clf_zoo, Xl_tr, y_def)
    best_single_auc = float(clf_rows["roc_auc"].max())

    print("\n[4/6] Blending the best classifiers (out-of-fold hill climb)")
    clf_w, clf_oof_auc = tune_blend(clf_oof, y_def, roc_auc_score, maximize=True)
    print("    weights:", clf_w, f"-> OOF AUC {clf_oof_auc:.4f}  (Gini {2*clf_oof_auc-1:.4f})")
    clf_blend = Blend(models=[clf_zoo[k] for k in clf_w], weights=list(clf_w.values()), kind="classifier")
    blend_prob = np.column_stack([clf_oof[k] for k in clf_w]) @ np.array(list(clf_w.values()))
    bpred = (blend_prob >= 0.5).astype(int)
    clf_rows = pd.concat(
        [
            clf_rows,
            pd.DataFrame(
                [
                    {
                        "target": "default_12m",
                        "model": "BLEND (final)",
                        "accuracy": float(accuracy_score(y_def, bpred)),
                        "precision": float(precision_score(y_def, bpred, zero_division=0)),
                        "recall": float(recall_score(y_def, bpred, zero_division=0)),
                        "f1": float(f1_score(y_def, bpred, zero_division=0)),
                        "roc_auc": float(clf_oof_auc),
                        "gini": float(2 * clf_oof_auc - 1),
                        "cv_mean": float(clf_oof_auc),
                        "cv_std": float("nan"),
                        "seconds": 0.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    table = pd.concat([reg_rows, clf_rows], ignore_index=True)
    table.to_csv(os.path.join(REPORT_DIR, "model_table.csv"), index=False)
    print(f"\n    comparison table -> reports/model_table.csv  ({len(table)} rows)")

    # ---------------- final fit + submission ----------------
    print("\n[5/6] Fitting final models on all 4000 rows and predicting test")
    reg_blend.fit(Xl_tr, y_rate)
    clf_blend.fit(Xl_tr, y_def)
    rate_hat = reg_blend.predict(Xl_te)
    prob_hat = clf_blend.predict_proba(Xl_te)[:, 1]

    sub = pd.DataFrame({"id": test["id"].values, "interest_rate": rate_hat, "default_12m": prob_hat})
    sample = pd.read_csv(os.path.join(HERE, "sample_submission.csv"))
    assert list(sub["id"]) == list(sample["id"]), "id order must match sample_submission"
    assert len(sub) == 1500 and sub[["interest_rate", "default_12m"]].notna().all().all()
    sub.to_csv(os.path.join(HERE, "submission.csv"), index=False)
    print(f"    submission.csv written - {len(sub)} rows, mean rate {rate_hat.mean():.2f}, mean risk {prob_hat.mean():.3f}")

    joblib.dump(reg_blend, os.path.join(MODEL_DIR, "rate_model.joblib"))
    joblib.dump(clf_blend, os.path.join(MODEL_DIR, "default_model.joblib"))

    # ---------------- figures + metrics ----------------
    print("\n[6/6] Figures and metrics")
    make_figures(train, y_rate, y_def, reg_oof, reg_w, clf_oof, clf_w, blend_prob, Xl_tr, reg_zoo, clf_zoo)

    metrics = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "default_rate": float(y_def.mean()),
        "rate_best_single_r2": best_single_r2,
        "rate_blend_r2": float(reg_oof_r2),
        "rate_blend_rmse": float(np.sqrt(mean_squared_error(y_rate, np.column_stack([reg_oof[k] for k in reg_w]) @ np.array(list(reg_w.values()))))),
        "default_best_single_auc": best_single_auc,
        "default_blend_auc": float(clf_oof_auc),
        "default_blend_gini": float(2 * clf_oof_auc - 1),
        "projected_leaderboard": float(50 * reg_oof_r2 + 50 * (2 * clf_oof_auc - 1)),
        "rate_weights": reg_w,
        "default_weights": clf_w,
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 72)
    print(f"  interest_rate   R2  {reg_oof_r2:.4f}   (best single {best_single_r2:.4f})")
    print(f"  default_12m     AUC {clf_oof_auc:.4f}   (best single {best_single_auc:.4f})")
    print(f"  projected leaderboard score  {metrics['projected_leaderboard']:.1f} / 100")
    print("=" * 72)


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def make_figures(train, y_rate, y_def, reg_oof, reg_w, clf_oof, clf_w, blend_prob, X, reg_zoo, clf_zoo):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    # --- ROC curve
    fpr, tpr, thr = roc_curve(y_def, blend_prob)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(fpr, tpr, lw=2, label=f"Blend  AUC={roc_auc_score(y_def, blend_prob):.3f}")
    for name in list(clf_oof)[:3]:
        f2, t2, _ = roc_curve(y_def, clf_oof[name])
        ax.plot(f2, t2, lw=1, alpha=0.7, label=f"{name}  AUC={roc_auc_score(y_def, clf_oof[name]):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - default within 12 months")
    ax.legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "roc_curve.png"))
    plt.close(fig)

    # --- confusion matrix at 0.5 and at the business threshold
    from sklearn.metrics import f1_score as _f1

    ths = np.linspace(0.02, 0.9, 200)
    f1s = [_f1(y_def, (blend_prob >= t).astype(int), zero_division=0) for t in ths]
    t_best = float(ths[int(np.argmax(f1s))])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, t, title in [(axes[0], 0.5, "threshold 0.50"), (axes[1], t_best, f"threshold {t_best:.2f} (best F1)")]:
        cm = confusion_matrix(y_def, (blend_prob >= t).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred good", "pred default"])
        ax.set_yticks([0, 1], ["actual good", "actual default"])
        ax.set_title(title)
    fig.suptitle("Confusion matrix - default_12m")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"))
    plt.close(fig)

    # --- residuals
    rate_pred = np.column_stack([reg_oof[k] for k in reg_w]) @ np.array(list(reg_w.values()))
    res = y_rate - rate_pred
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    axes[0].scatter(rate_pred, res, s=4, alpha=0.35)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("predicted interest rate (%)")
    axes[0].set_ylabel("residual")
    axes[0].set_title(f"Residuals vs fitted (sd={res.std():.2f})")
    axes[1].hist(res, bins=50, color="#4a7ebb")
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("residual")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "residuals.png"))
    plt.close(fig)

    # --- feature importance from the XGBoost models
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    for ax, (zoo, key, title) in zip(
        axes,
        [(reg_zoo, "XGBoost", "interest_rate - XGBoost gain"), (clf_zoo, "XGBoost", "default_12m - XGBoost gain")],
    ):
        m = clone(zoo[key]).fit(X, y_rate if "rate" in title else y_def)
        names = m.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(m.named_steps["model"].feature_importances_, index=names).nlargest(12)[::-1]
        imp.index = [i.split("__")[-1] for i in imp.index]
        ax.barh(imp.index, imp.values, color="#3f7d5a")
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "feature_importance.png"))
    plt.close(fig)

    # --- decision tree plot (top splits)
    dt = tree_pipe(DecisionTreeRegressor(max_depth=3, min_samples_leaf=60, random_state=RANDOM_STATE), NUM).fit(X, y_rate)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    plot_tree(
        dt.named_steps["model"],
        feature_names=[n.split("__")[-1] for n in dt.named_steps["prep"].get_feature_names_out()],
        filled=True,
        rounded=True,
        fontsize=5,
        ax=ax,
    )
    ax.set_title("Decision tree, depth 3 - how the rate splits on credit score and purpose")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "decision_tree.png"))
    plt.close(fig)

    with open(os.path.join(REPORT_DIR, "decision_tree_rules.txt"), "w") as f:
        f.write(
            export_text(
                dt.named_steps["model"],
                feature_names=[n.split("__")[-1] for n in dt.named_steps["prep"].get_feature_names_out()],
                max_depth=3,
            )
        )

    print(f"    figures -> reports/figures/ ({len(os.listdir(FIG_DIR))} files)")


if __name__ == "__main__":
    main()
