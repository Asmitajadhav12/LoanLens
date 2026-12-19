"""Weighted average of fitted estimators - the final LoanLens model object.

Lives in its own module (not train.py) so that joblib can unpickle it from
fairness.py and app.py without needing __main__ to be train.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone


class Blend(BaseEstimator):
    def __init__(self, models=None, weights=None, kind="classifier"):
        self.models = models
        self.weights = weights
        self.kind = kind

    def fit(self, X, y):
        self.fitted_ = [clone(m).fit(X, y) for m in self.models]
        self.classes_ = np.array([0, 1])
        return self

    def _raw(self, X):
        if self.kind == "classifier":
            return np.column_stack([m.predict_proba(X)[:, 1] for m in self.fitted_])
        return np.column_stack([m.predict(X) for m in self.fitted_])

    def predict_proba(self, X):
        p = self._raw(X) @ np.asarray(self.weights)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        p = self._raw(X) @ np.asarray(self.weights)
        if self.kind == "classifier":
            return (p >= 0.5).astype(int)
        return p
