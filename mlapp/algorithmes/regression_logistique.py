"""Régression logistique (binaire et multiclasse) codée avec NumPy."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def softmax(Z: np.ndarray) -> np.ndarray:
    """Transforme des scores en probabilités (chaque ligne somme à 1)."""
    Z = Z - Z.max(axis=1, keepdims=True)  # évite les dépassements numériques
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class RegressionLogistiqueManuelle(ClassifierMixin, BaseEstimator):
    """Régression logistique entraînée par descente de gradient.

    Le modèle calcule un score linéaire par classe puis applique softmax ;
    avec deux classes, cela équivaut exactement à la sigmoïde. Le coût minimisé
    est l'entropie croisée, avec une pénalité L2 optionnelle.
    """

    def __init__(self, taux_apprentissage=0.1, iterations=1500, regularisation=0.0):
        self.taux_apprentissage = taux_apprentissage
        self.iterations = iterations
        self.regularisation = regularisation

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        n, k = X.shape[0], len(self.classes_)

        self.moyennes_ = X.mean(axis=0)
        self.ecarts_ = X.std(axis=0)
        self.ecarts_[self.ecarts_ == 0] = 1.0
        Xs = (X - self.moyennes_) / self.ecarts_

        Y = np.eye(k)[y_idx]  # encodage « one-hot » des classes
        W = np.zeros((X.shape[1], k))
        b = np.zeros(k)
        couts = []
        for _ in range(int(self.iterations)):
            P = softmax(Xs @ W + b)
            cout = -np.mean(np.log(P[np.arange(n), y_idx] + 1e-12))
            cout += 0.5 * self.regularisation * np.sum(W * W)
            couts.append(float(cout))
            G = (P - Y) / n
            W -= self.taux_apprentissage * (Xs.T @ G + self.regularisation * W)
            b -= self.taux_apprentissage * G.sum(axis=0)
        self.coef_, self.intercept_, self.historique_cout_ = W.T, b, couts
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, dtype=float) - self.moyennes_) / self.ecarts_
        return softmax(Xs @ self.coef_.T + self.intercept_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
