"""Shared helpers for the step scripts. Each step script is standalone."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import features as F  # noqa: E402

REPORT = os.path.join(ROOT, "reports")
STEPS = os.path.join(REPORT, "steps")
FIGS = os.path.join(REPORT, "figures")
for _d in (REPORT, STEPS, FIGS):
    os.makedirs(_d, exist_ok=True)

CAT = ["employment", "loan_purpose", "tenure_cat"]
RANDOM_STATE = 42


def load():
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"))
    te = pd.read_csv(os.path.join(ROOT, "test.csv"))
    return tr, te


def views(tr, te):
    """Xlin keeps strings for one-hot encoding, Xtree uses integer codes."""
    Xtr, Xte = F.build(tr), F.build(te)

    def lin(X):
        X = X.copy()
        for c in CAT:
            X[c] = X[c].astype(str)
        return X

    def tree(X):
        X = X.copy()
        for c in CAT:
            X[c] = pd.Categorical(X[c].astype(str)).codes
        return X

    return lin(Xtr), lin(Xte), tree(Xtr), tree(Xte)


def num_cols(X):
    return [c for c in X.columns if c not in CAT]


def linear_prep(num):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT),
        ]
    )


def tree_prep(num):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
        ]
    )


def write(name, title, body):
    path = os.path.join(STEPS, name)
    with open(path, "w") as f:
        f.write("# " + title + "\n\n" + body + "\n")
    print("wrote reports/steps/" + name)


def table(rows, cols):
    """rows: list of dicts -> markdown table."""
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)
