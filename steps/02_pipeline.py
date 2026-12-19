"""
Step 2 - features and the leak-free pipeline.

Shows the ColumnTransformer, runs 5-fold CV entirely inside the Pipeline, and
measures what leakage would have cost by fitting the scaler on all rows first.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _common import CAT, RANDOM_STATE, linear_prep, load, num_cols, table, views, write

tr, te = load()
X, Xte, _, _ = views(tr, te)
y = tr["default_12m"].values
num = num_cols(X)

pipe = Pipeline([("prep", linear_prep(num)), ("model", LogisticRegression(C=0.01, max_iter=8000, random_state=RANDOM_STATE))])
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
scores = cross_val_score(pipe, X, y, cv=skf, scoring="roc_auc")

parts = []
parts.append("`src/features.py` builds %d columns from the 16 raw ones. Every transformation "
             "there is a pure function of the input row, so it can be applied before splitting "
             "without leaking." % X.shape[1])
parts.append("\n## The pipeline\n")
parts.append("""```python
Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical_columns),
    ])),
    ("model", LogisticRegression(C=0.01, max_iter=8000)),
])
```""")
parts.append("\nThe imputer, the scaler and the encoder are all fitted inside each training fold. "
             "Nothing is fitted on the validation fold and nothing is fitted on the whole dataset "
             "before splitting.")

parts.append("\n## Engineered features\n")
rows = [
    ("credit_score band and cs_missing", "the rate moves in 50 point steps, and a blank score is its own segment"),
    ("emi", "reducing balance EMI on the requested loan"),
    ("foir", "EMI over monthly income, plus 3 percent per existing EMI"),
    ("loan_to_income", "leverage"),
    ("income_per_head", "income divided by dependents plus one"),
    ("delinq_flag, delinq_x_util", "repayment behaviour"),
    ("util_band, high_util", "credit card behaviour"),
    ("exp_ratio, rel_per_age", "stability"),
    ("emp_risk, purpose_risk", "the risk ordering found in EDA, as one number"),
]
parts.append(table([{"feature": a, "why": b} for a, b in rows], ["feature", "why"]))

parts.append("\n## 5-fold CV, everything inside the pipeline\n")
parts.append("ROC-AUC %.4f +/- %.4f across the five folds." % (scores.mean(), scores.std()))

# ---- leakage demonstration ----
# WRONG: fit the imputer, scaler and encoder on all 4000 rows, then split.
# CORRECT: all of that happens inside the pipeline, per fold.
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

Xi = X.copy()
num_imp = SimpleImputer(strategy="median").fit_transform(Xi[num])
num_scaled = StandardScaler().fit_transform(num_imp)
enc = OneHotEncoder(handle_unknown="ignore", drop="first").fit(Xi[CAT])
Xleak = np.hstack([num_scaled, enc.transform(Xi[CAT]).toarray()])
lr = LogisticRegression(C=0.01, max_iter=8000, random_state=RANDOM_STATE)
leaky = cross_val_score(lr, Xleak, y, cv=skf, scoring="roc_auc")

parts.append("\n## What leakage would have cost\n")
parts.append("To show the difference, the same model was refitted after scaling on all 4000 rows "
             "before splitting, which is the mistake this step is checking for.\n")
parts.append(table([
    {"setup": "scaler fitted inside the pipeline (correct)", "auc": round(scores.mean(), 4)},
    {"setup": "scaler fitted on all rows before splitting (leaky)", "auc": round(leaky.mean(), 4)},
], ["setup", "auc"]))
parts.append("\nThe gap is small here because scaling carries almost no information from the "
             "validation fold. That is exactly why leakage is dangerous: it does not announce "
             "itself, and on a target encoder or a target-derived feature the same mistake would "
             "inflate the score by a lot while looking perfectly normal.")

# ---- proof that the fitted pipeline is applied to test too ----
pipe.fit(X, y)
p_test = pipe.predict_proba(Xte)[:, 1]
parts.append("\n## Applied to test\n")
parts.append("After fitting on all 4000 rows the pipeline scores the 1500 test rows directly, "
             "with no manual preprocessing step in between. Mean predicted risk on test is %.3f "
             "against %.3f in train." % (p_test.mean(), y.mean()))

write("02_pipeline.md", "Step 2 - features and the leak-free pipeline", "\n".join(parts))
