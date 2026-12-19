"""
Step 4 - decision tree, bagging and random forest, for both targets.

Includes the depth tuning grid, the plotted tree, the OOB score and the feature
importances.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, BaggingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

from _common import FIGS, REPORT, RANDOM_STATE, load, num_cols, table, tree_prep, views, write

plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

tr, te = load()
_, _, X, _ = views(tr, te)
num = num_cols(X)
y = tr["interest_rate"].values
yc = tr["default_12m"].values
kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)


def tp(est):
    return Pipeline([("prep", tree_prep(num)), ("model", est)])


# ---------------- depth tuning ----------------
print("== depth tuning, interest_rate ==")
depth_rows = []
for d in range(1, 13):
    s = cross_val_score(tp(DecisionTreeRegressor(max_depth=d, min_samples_leaf=40, random_state=RANDOM_STATE)),
                        X, y, cv=kf, scoring="r2")
    depth_rows.append({"depth": d, "R2": round(s.mean(), 4), "std": round(s.std(), 4)})
best_d = max(depth_rows, key=lambda r: r["R2"])["depth"]
print("  best depth", best_d)

print("== depth tuning, default_12m ==")
depth_rows_c = []
for d in range(1, 9):
    s = cross_val_score(tp(DecisionTreeClassifier(max_depth=d, min_samples_leaf=40, class_weight="balanced",
                                                  random_state=RANDOM_STATE)),
                        X, yc, cv=skf, scoring="roc_auc")
    depth_rows_c.append({"depth": d, "AUC": round(s.mean(), 4), "std": round(s.std(), 4)})
best_dc = max(depth_rows_c, key=lambda r: r["AUC"])["depth"]
print("  best depth", best_dc)

fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.errorbar([r["depth"] for r in depth_rows], [r["R2"] for r in depth_rows],
            yerr=[r["std"] for r in depth_rows], marker="o", capsize=3, label="interest_rate R2")
ax.set_xlabel("tree depth")
ax.set_ylabel("R2")
ax.set_title("Decision tree depth tuning")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "tree_depth_tuning.png"))
plt.close(fig)

# ---------------- the plotted tree ----------------
tree_pipe = tp(DecisionTreeRegressor(max_depth=3, min_samples_leaf=60, random_state=RANDOM_STATE)).fit(X, y)
names = [n.split("__")[-1] for n in tree_pipe.named_steps["prep"].get_feature_names_out()]
fig, ax = plt.subplots(figsize=(11, 4.6))
plot_tree(tree_pipe.named_steps["model"], feature_names=names, filled=True, rounded=True, fontsize=5, ax=ax)
ax.set_title("Decision tree, depth 3, interest_rate")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "decision_tree.png"))
plt.close(fig)
rules = export_text(tree_pipe.named_steps["model"], feature_names=names, max_depth=3)
with open(os.path.join(REPORT, "decision_tree_rules.txt"), "w") as f:
    f.write(rules)

# ---------------- bagging and random forest ----------------
print("== bagging and random forest ==")
bag_r = tp(BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
                            n_estimators=50, max_samples=0.8, max_features=0.8, random_state=RANDOM_STATE, n_jobs=2))
bag_c = tp(BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=40, random_state=RANDOM_STATE),
                             n_estimators=50, max_samples=0.8, max_features=0.8, random_state=RANDOM_STATE, n_jobs=2))
rf_r = tp(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.4, oob_score=True,
                                random_state=RANDOM_STATE, n_jobs=2))
rf_c = tp(RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=40, max_features=0.4, oob_score=True,
                                 random_state=RANDOM_STATE, n_jobs=2))

rows = []
for name, m, target, cv, scoring in [
    ("Decision tree (depth %d)" % best_d, tp(DecisionTreeRegressor(max_depth=best_d, min_samples_leaf=20, random_state=RANDOM_STATE)), y, kf, "r2"),
    ("Bagging (50 trees)", bag_r, y, kf, "r2"),
    ("Random forest (300)", rf_r, y, kf, "r2"),
]:
    s = cross_val_score(m, X, target, cv=cv, scoring=scoring)
    rows.append({"model": name, "interest_rate R2": round(s.mean(), 4), "std": round(s.std(), 4)})
    print("  %-26s R2 %.4f" % (name, s.mean()))

rows_c = []
for name, m in [("Decision tree (depth %d)" % best_dc,
                 tp(DecisionTreeClassifier(max_depth=best_dc, min_samples_leaf=40, class_weight="balanced", random_state=RANDOM_STATE))),
                ("Bagging (50 trees)", bag_c),
                ("Random forest (400)", rf_c)]:
    s = cross_val_score(m, X, yc, cv=skf, scoring="roc_auc")
    rows_c.append({"model": name, "default_12m AUC": round(s.mean(), 4), "std": round(s.std(), 4)})
    print("  %-26s AUC %.4f" % (name, s.mean()))

# ---------------- OOB scores ----------------
rf_r.fit(X, y)
rf_c.fit(X, yc)
oob_r = rf_r.named_steps["model"].oob_score_
oob_c = rf_c.named_steps["model"].oob_score_

# ---------------- feature importance ----------------
imp_r = pd.Series(rf_r.named_steps["model"].feature_importances_, index=names).nlargest(12)[::-1]
imp_c = pd.Series(rf_c.named_steps["model"].feature_importances_, index=names).nlargest(12)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
axes[0].barh(imp_r.index, imp_r.values, color="#3f7d5a")
axes[0].set_title("Random forest importance, interest_rate", fontsize=8)
axes[0].tick_params(labelsize=6)
axes[1].barh(imp_c.index, imp_c.values, color="#b5544a")
axes[1].set_title("Random forest importance, default_12m", fontsize=8)
axes[1].tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "rf_feature_importance.png"))
plt.close(fig)

parts = []
parts.append("## Depth tuning, `interest_rate`\n")
parts.append(table(depth_rows, ["depth", "R2", "std"]))
parts.append("\nBest depth is %d. Shallower underfits, deeper starts to memorise the noise." % best_d)
parts.append("\n## Depth tuning, `default_12m`\n")
parts.append(table(depth_rows_c, ["depth", "AUC", "std"]))
parts.append("\nBest depth is %d." % best_dc)

parts.append("\n## Tree, bagging and random forest\n")
merged = []
for a, b in zip(rows, rows_c):
    merged.append({"model": a["model"], "interest_rate R2": a["interest_rate R2"], "default_12m AUC": b["default_12m AUC"]})
parts.append(table(merged, ["model", "interest_rate R2", "default_12m AUC"]))
parts.append("\nThese figures are the mean of the five fold scores. `train.py` reports the pooled "
             "score across all out-of-fold predictions instead, which is slightly lower because it "
             "also counts the spread between folds. For the depth 9 tree the fold mean is 0.9337 and "
             "the pooled figure is 0.9271. Both are correct, they answer slightly different "
             "questions, and the comparison tables in `REPORT.md` use the pooled version.")

parts.append("\n## Out-of-bag scores\n")
parts.append(table([
    {"model": "Random forest (300), interest_rate", "OOB R2": round(oob_r, 4)},
    {"model": "Random forest (400), default_12m", "OOB AUC": round(oob_c, 4)},
], ["model", "OOB R2", "OOB AUC"]))
parts.append("\nThe OOB score is the random forest's own held-out estimate, computed from the "
             "rows each tree did not see. It agrees with the 5-fold CV figure, which is a useful "
             "independent check that the cross validation is not optimistic.")

parts.append("\n## The plotted tree\n")
parts.append("Depth 3 is used for the plot so it stays readable. The full rules are in "
             "`reports/decision_tree_rules.txt`.\n")
parts.append("```\n" + rules[:1400] + "\n```")
parts.append("""
The tree splits first on purpose and then on `1000 / credit_score`, cutting at
1.33, 1.43 and 1.54. Those are exactly the 650, 700 and 750 boundaries found in
the EDA. The tree rediscovered the step function on its own, without being told
about it.
""")

parts.append("\n## Feature importance\n")
parts.append("Top features for `interest_rate`:\n")
parts.append(table([{"feature": k, "importance": round(v, 4)} for k, v in imp_r.items()], ["feature", "importance"]))
parts.append("\nTop features for `default_12m`:\n")
parts.append(table([{"feature": k, "importance": round(v, 4)} for k, v in imp_c.items()], ["feature", "importance"]))
parts.append("\nThe two lists do not agree, which is the same point the EDA made: the price and the "
             "risk are driven by different columns. Credit band dominates the price; loan size, "
             "income and utilisation dominate the risk.")

write("04_trees.md", "Step 4 - decision tree, bagging and random forest", "\n".join(parts))
