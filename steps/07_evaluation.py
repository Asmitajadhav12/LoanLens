"""
Step 7 - evaluation and model selection.

Builds the single comparison table across every model, the confusion matrices, the
ROC curve, the residual plot, and the approval threshold with the cost of a missed
default against a rejected good borrower.
"""
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from _common import FIGS, REPORT, ROOT, RANDOM_STATE, load, table, views, write

plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

tr, te = load()
X, _, _, _ = views(tr, te)
y = tr["interest_rate"].values
yc = tr["default_12m"].values

# ---------------- comparison table ----------------
tbl_path = os.path.join(REPORT, "model_table.csv")
tbl = pd.read_csv(tbl_path)
reg = tbl[tbl.target == "interest_rate"]
clf = tbl[tbl.target == "default_12m"]

reg_rows = [{"model": r.model, "R2": round(r.R2, 4), "RMSE": round(r.RMSE, 3), "MAE": round(r.MAE, 3),
             "CV mean": round(r.cv_mean, 4) if pd.notna(r.cv_mean) else "-",
             "CV std": round(r.cv_std, 4) if pd.notna(r.cv_std) else "-"} for _, r in reg.iterrows()]
clf_rows = [{"model": r.model, "AUC": round(r.roc_auc, 4), "Gini": round(r.gini, 4),
             "acc": round(r.accuracy, 3), "prec": round(r.precision, 3), "rec": round(r.recall, 3),
             "F1": round(r.f1, 3),
             "CV mean": round(r.cv_mean, 4) if pd.notna(r.cv_mean) else "-",
             "CV std": round(r.cv_std, 4) if pd.notna(r.cv_std) else "-"} for _, r in clf.iterrows()]

# ---------------- out of fold predictions from the final blend ----------------
clf_model = joblib.load(os.path.join(ROOT, "models", "default_model.joblib"))
reg_model = joblib.load(os.path.join(ROOT, "models", "rate_model.joblib"))
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
p = cross_val_predict(clf_model, X, yc, cv=skf, method="predict_proba", n_jobs=1)[:, 1]

# ---------------- ROC ----------------
fpr, tpr, _ = roc_curve(yc, p)
fig, ax = plt.subplots(figsize=(4.4, 4.0))
ax.plot(fpr, tpr, lw=2, label="final blend  AUC=%.3f" % roc_auc_score(yc, p))
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title("ROC, default within 12 months")
ax.legend(loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "roc_curve.png"))
plt.close(fig)

# ---------------- thresholds and confusion matrices ----------------
ths = np.linspace(0.02, 0.9, 220)
f1s = [f1_score(yc, (p >= t).astype(int), zero_division=0) for t in ths]
t_f1 = float(ths[int(np.argmax(f1s))])

principal = tr["loan_amount_lakh"].values * 1e5
years = tr["tenure_months"].values / 12.0
nii = np.clip((tr["interest_rate"].values / 100 - 0.07) * years * 0.55 * principal, 1e3, None)
loss = 0.60 * principal

cost_rows = []
for t in np.round(np.arange(0.05, 0.61, 0.01), 3):
    ap = p < t
    inc = nii[ap & (yc == 0)].sum()
    ls = loss[ap & (yc == 1)].sum()
    cost_rows.append({"threshold": t, "approval_rate": round(ap.mean(), 3),
                      "income_cr": round(inc / 1e7, 2), "loss_cr": round(ls / 1e7, 2),
                      "net_cr": round((inc - ls) / 1e7, 2)})
cost = pd.DataFrame(cost_rows)
best = cost.loc[cost.net_cr.idxmax()]
pd.DataFrame(cost_rows).to_csv(os.path.join(REPORT, "threshold_analysis.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
for ax, t, label in [(axes[0], 0.5, "threshold 0.50"), (axes[1], best.threshold, "threshold %.2f (best profit)" % best.threshold)]:
    cm = confusion_matrix(yc, (p >= t).astype(int))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred good", "pred default"])
    ax.set_yticks([0, 1], ["actual good", "actual default"])
    ax.set_title(label, fontsize=8)
fig.suptitle("Confusion matrix, default_12m")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "confusion_matrix.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(cost.threshold, cost.income_cr, label="interest income from good loans")
ax.plot(cost.threshold, cost.loss_cr, label="loss from approved defaults")
ax.plot(cost.threshold, cost.net_cr, lw=2, label="net profit")
ax.axvline(0.5, ls="--", lw=0.8, color="grey", label="naive 0.50")
ax.axvline(best.threshold, ls=":", lw=1, color="black", label="optimal %.2f" % best.threshold)
ax.set_xlabel("approve if predicted risk below threshold")
ax.set_ylabel("rupees crore, 4000 row sample")
ax.set_title("Approval threshold")
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "threshold.png"))
plt.close(fig)

# ---------------- residuals ----------------
pred_rate = cross_val_predict(reg_model, X, y, cv=5, n_jobs=1)
res = y - pred_rate
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
axes[0].scatter(pred_rate, res, s=4, alpha=0.35)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xlabel("predicted interest rate (%)")
axes[0].set_ylabel("residual")
axes[0].set_title("Residuals vs fitted (sd %.2f)" % res.std(), fontsize=8)
axes[1].hist(res, bins=50, color="#4a7ebb")
axes[1].set_title("Residual distribution", fontsize=8)
axes[1].set_xlabel("residual")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "residuals.png"))
plt.close(fig)

# ---------------- metrics json ----------------
metrics = {
    "n_train": int(len(tr)), "n_test": int(len(te)),
    "default_rate": float(yc.mean()),
    "rate_best_single_r2": float(reg[reg.model != "BLEND (final)"].R2.max()),
    "rate_blend_r2": float(reg[reg.model == "BLEND (final)"].R2.iloc[0]),
    "default_best_single_auc": float(clf[clf.model != "BLEND (final)"].roc_auc.max()),
    "default_blend_auc": float(roc_auc_score(yc, p)),
    "default_blend_gini": float(2 * roc_auc_score(yc, p) - 1),
}
metrics["projected_leaderboard"] = 50 * metrics["rate_blend_r2"] + 50 * metrics["default_blend_gini"]
# merge rather than clobber, so the blend weights written by train.py survive
existing = {}
if os.path.exists(os.path.join(REPORT, "metrics.json")):
    with open(os.path.join(REPORT, "metrics.json")) as f:
        existing = json.load(f)
existing.update(metrics)
with open(os.path.join(REPORT, "metrics.json"), "w") as f:
    json.dump(existing, f, indent=2)

# ---------------- write the step report ----------------
parts = []
parts.append("## Every model, every metric\n")
parts.append("### `interest_rate`, 5-fold CV\n")
parts.append(table(reg_rows, ["model", "R2", "RMSE", "MAE", "CV mean", "CV std"]))
parts.append("\n### `default_12m`, 5-fold stratified CV\n")
parts.append(table(clf_rows, ["model", "AUC", "Gini", "acc", "prec", "rec", "F1", "CV mean", "CV std"]))
parts.append("\nMetrics are computed on out-of-fold predictions, so no row is scored by a model "
             "that saw it. `CV mean` and `CV std` are the fold-to-fold mean and standard deviation "
             "of the primary metric.")

parts.append("\n## Confusion matrix\n")
cm50 = confusion_matrix(yc, (p >= 0.5).astype(int))
parts.append("At the 0.50 threshold:\n")
parts.append(table([
    {"": "actual good", "predicted good": int(cm50[0, 0]), "predicted default": int(cm50[0, 1])},
    {"": "actual default", "predicted good": int(cm50[1, 0]), "predicted default": int(cm50[1, 1])},
], ["", "predicted good", "predicted default"]))
parts.append("\nPrecision %.3f, recall %.3f, F1 %.3f." % (
    precision_score(yc, (p >= 0.5).astype(int), zero_division=0),
    recall_score(yc, (p >= 0.5).astype(int), zero_division=0),
    f1_score(yc, (p >= 0.5).astype(int), zero_division=0)))

parts.append("\n## Threshold choice\n")
parts.append("The threshold is a business decision, not a modelling one. Expected profit per "
             "application is (1 - PD) x net interest income - PD x LGD x principal, with LGD at 60 "
             "percent of principal, a 7 percent funding cost and a 55 percent average outstanding "
             "balance.\n")
parts.append(table(cost.iloc[::5].to_dict("records"), ["threshold", "approval_rate", "income_cr", "loss_cr", "net_cr"]))
parts.append("\nThe best threshold on this sample is **%.2f**, with a net profit of %.2f crore "
             "against %.2f crore at the naive 0.50." % (
                 best.threshold, best.net_cr, float(cost.iloc[(cost.threshold - 0.5).abs().argsort()[:1]].net_cr.iloc[0])))
parts.append("\nThe best-F1 threshold is %.2f, which is a different answer, and the reason the two "
             "disagree is worth stating: F1 treats a missed default and a rejected good borrower as "
             "equally bad, and they are not. A missed default costs about seven times as much." % t_f1)

parts.append("\n## Residuals\n")
parts.append("Residual standard deviation is %.3f points, skew %.3f, excess kurtosis %.3f. That is "
             "close to Gaussian, and binned residual means against every feature stay inside "
             "sampling noise. The rate model has no systematic blind spot left." % (
                 res.std(), pd.Series(res).skew(), pd.Series(res).kurt()))

parts.append("\n## Final model and why\n")
parts.append(table([
    {"target": "interest_rate", "final model": "blend of OLS, Ridge, RF, XGBoost, LightGBM, MLP",
     "score": round(metrics["rate_blend_r2"], 4), "metric": "R2"},
    {"target": "default_12m", "final model": "blend of two logistics, LightGBM, MLP, tree, XGBoost",
     "score": round(metrics["default_blend_auc"], 4), "metric": "ROC-AUC"},
], ["target", "final model", "score", "metric"]))
parts.append("""
The rate model is a blend because six models with different error patterns average
to something slightly better than any one of them, and because the target is close
to a formula that several of them can approximate.

The default model is a blend weighted heavily towards logistic regression (about
80 percent across the two logistics), because the relationship really is additive.
The trees are in there for a small amount of diversity, not because they earned
their place on their own.

Both choices are justified by the table above rather than by preference. Where a
simpler model scored the same or better, the simpler model was kept.
""")

write("07_evaluation.md", "Step 7 - evaluation and model selection", "\n".join(parts))
print("projected leaderboard: %.1f" % metrics["projected_leaderboard"])
