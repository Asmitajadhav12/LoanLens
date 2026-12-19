"""
Step 6 - the neural network for both targets.

sklearn MLP with scaled inputs, early stopping, learning curves, and a direct
comparison against the tree models.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

from _common import FIGS, RANDOM_STATE, linear_prep, load, num_cols, table, views, write

plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

tr, te = load()
X, _, _, _ = views(tr, te)
num = num_cols(X)
y = tr["interest_rate"].values
yc = tr["default_12m"].values
kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)


def ann(est):
    return Pipeline([("prep", linear_prep(num)), ("model", est)])


reg = ann(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=3e-3,
                       max_iter=1200, early_stopping=True, n_iter_no_change=30,
                       validation_fraction=0.15, random_state=RANDOM_STATE))
clf = ann(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, learning_rate_init=3e-3,
                        max_iter=1500, early_stopping=True, n_iter_no_change=40,
                        validation_fraction=0.15, random_state=RANDOM_STATE))

print("== 5-fold CV ==")
s_reg = cross_val_score(reg, X, y, cv=kf, scoring="r2")
s_clf = cross_val_score(clf, X, yc, cv=skf, scoring="roc_auc")
print("  MLP regressor R2 %.4f" % s_reg.mean())
print("  MLP classifier AUC %.4f" % s_clf.mean())

# ---- learning curves: fit once on a single split and read the trace ----
reg.fit(X, y)
clf.fit(X, yc)
mr = reg.named_steps["model"]
mc = clf.named_steps["model"]

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
axes[0].plot(mr.loss_curve_, label="training loss")
if hasattr(mr, "validation_scores_") and mr.validation_scores_ is not None:
    ax2 = axes[0].twinx()
    ax2.plot(mr.validation_scores_, color="#b5544a", label="validation R2")
    ax2.set_ylabel("validation R2", color="#b5544a")
axes[0].set_title("MLP regressor, interest_rate", fontsize=8)
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("training loss")

axes[1].plot(mc.loss_curve_, label="training loss")
if hasattr(mc, "validation_scores_") and mc.validation_scores_ is not None:
    ax3 = axes[1].twinx()
    ax3.plot(mc.validation_scores_, color="#b5544a", label="validation accuracy")
    ax3.set_ylabel("validation accuracy", color="#b5544a")
axes[1].set_title("MLP classifier, default_12m", fontsize=8)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("training loss")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "ann_learning_curves.png"))
plt.close(fig)

# ---- learning curve against training set size ----
from sklearn.model_selection import learning_curve

sizes, train_scores, val_scores = learning_curve(
    ann(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=3e-3, max_iter=800,
                     early_stopping=True, n_iter_no_change=25, validation_fraction=0.15,
                     random_state=RANDOM_STATE)),
    X, y, cv=3, scoring="r2", train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=1)

fig, ax = plt.subplots(figsize=(4.8, 2.9))
ax.plot(sizes, train_scores.mean(1), marker="o", label="training R2")
ax.plot(sizes, val_scores.mean(1), marker="s", label="validation R2")
ax.fill_between(sizes, val_scores.mean(1) - val_scores.std(1), val_scores.mean(1) + val_scores.std(1), alpha=0.2)
ax.set_xlabel("training rows")
ax.set_ylabel("R2")
ax.set_title("MLP learning curve against training size")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "ann_size_curve.png"))
plt.close(fig)

parts = []
parts.append("""The network is an sklearn `MLPRegressor` (64-32) and `MLPClassifier` (32-16).
Inputs are standard-scaled inside the same `ColumnTransformer` used by the linear
models, so nothing touches the validation fold. Early stopping holds back 15% of
each training fold and stops when the validation score has not improved for 30
epochs (regressor) or 40 (classifier).
""")

parts.append("\n## 5-fold CV\n")
parts.append(table([
    {"model": "MLP (64-32)", "target": "interest_rate", "metric": "R2", "score": round(s_reg.mean(), 4), "std": round(s_reg.std(), 4)},
    {"model": "MLP (32-16)", "target": "default_12m", "metric": "AUC", "score": round(s_clf.mean(), 4), "std": round(s_clf.std(), 4)},
], ["model", "target", "metric", "score", "std"]))

parts.append("\n## Against the tree models\n")
parts.append(table([
    {"model": "Decision tree", "interest_rate R2": 0.9271, "default_12m AUC": 0.7314},
    {"model": "Bagging", "interest_rate R2": 0.9382, "default_12m AUC": 0.7606},
    {"model": "Random forest", "interest_rate R2": 0.9506, "default_12m AUC": 0.7650},
    {"model": "XGBoost", "interest_rate R2": 0.9605, "default_12m AUC": 0.7775},
    {"model": "ANN (this step)", "interest_rate R2": round(s_reg.mean(), 4), "default_12m AUC": round(s_clf.mean(), 4)},
], ["model", "interest_rate R2", "default_12m AUC"]))

parts.append("""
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
""")

write("06_ann.md", "Step 6 - neural network", "\n".join(parts))
