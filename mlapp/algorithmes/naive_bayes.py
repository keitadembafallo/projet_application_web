"""Classifieur naïf bayésien gaussien codé avec NumPy."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class NaiveBayesGaussienManuel(ClassifierMixin, BaseEstimator):
    """Applique le théorème de Bayes en supposant les variables indépendantes.

    Pour chaque classe c, on estime P(c) et, pour chaque variable, une loi
    normale (moyenne, variance). La classe prédite maximise
    log P(c) + Σ log N(x_j | μ_cj, σ²_cj).
    """

    def __init__(self, lissage_variance=1e-9):
        self.lissage_variance = lissage_variance

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        epsilon = self.lissage_variance * X.var(axis=0).max()
        self.moyennes_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.variances_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + epsilon
        self.a_priori_ = np.array([np.mean(y == c) for c in self.classes_])
        return self

    def _log_vraisemblance_jointe(self, X):
        X = np.asarray(X, dtype=float)
        scores = []
        for c in range(len(self.classes_)):
            log_densite = -0.5 * np.sum(
                np.log(2 * np.pi * self.variances_[c]) + (X - self.moyennes_[c]) ** 2 / self.variances_[c],
                axis=1,
            )
            scores.append(np.log(self.a_priori_[c]) + log_densite)
        return np.column_stack(scores)

    def predict_proba(self, X):
        S = self._log_vraisemblance_jointe(X)
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._log_vraisemblance_jointe(X), axis=1)]
