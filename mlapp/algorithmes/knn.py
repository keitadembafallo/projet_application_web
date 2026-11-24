"""K plus proches voisins (classification et régression) codé avec NumPy."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def matrice_distances(A: np.ndarray, B: np.ndarray, distance: str) -> np.ndarray:
    """Distances entre chaque ligne de A et chaque ligne de B."""
    if distance == "euclidienne":
        d2 = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))
    if distance == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    raise ValueError(f"Distance inconnue : {distance}")


class _KNNBase(BaseEstimator):
    def __init__(self, k=5, distance="euclidienne", ponderation="uniforme"):
        self.k = k
        self.distance = distance
        self.ponderation = ponderation

    def _memoriser(self, X, y):
        # KNN n'a pas de phase d'apprentissage : il mémorise les exemples.
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        self.n_features_in_ = self.X_.shape[1]
        if not 1 <= int(self.k) <= len(self.X_):
            raise ValueError("k doit être compris entre 1 et le nombre d'exemples d'entraînement.")

    def _voisins(self, X):
        """Renvoie, par blocs, (indices des k voisins, poids associés)."""
        X = np.asarray(X, dtype=float)
        k = int(self.k)
        # Blocs dimensionnés pour garder les matrices de distances sous ~60 Mo.
        cout_ligne = len(self.X_) * (self.X_.shape[1] if self.distance == "manhattan" else 1)
        taille_bloc = max(1, 8_000_000 // cout_ligne)
        for debut in range(0, len(X), taille_bloc):
            D = matrice_distances(X[debut : debut + taille_bloc], self.X_, self.distance)
            idx = np.argpartition(D, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(D, idx, axis=1)
            poids = 1.0 / (d + 1e-9) if self.ponderation == "distance" else np.ones_like(d)
            yield idx, poids


class KNNClassifieurManuel(ClassifierMixin, _KNNBase):
    """Classe un point selon le vote (éventuellement pondéré) de ses k voisins."""

    def fit(self, X, y):
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self._memoriser(X, y_idx)
        return self

    def predict_proba(self, X):
        blocs = []
        for idx, poids in self._voisins(X):
            votes = np.zeros((len(idx), len(self.classes_)))
            etiquettes = self.y_[idx]
            for c in range(len(self.classes_)):
                votes[:, c] = (poids * (etiquettes == c)).sum(axis=1)
            blocs.append(votes / votes.sum(axis=1, keepdims=True))
        return np.vstack(blocs)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNNRegresseurManuel(RegressorMixin, _KNNBase):
    """Prédit la moyenne (éventuellement pondérée) des valeurs des k voisins."""

    def fit(self, X, y):
        self._memoriser(X, np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        sorties = []
        for idx, poids in self._voisins(X):
            sorties.append((poids * self.y_[idx]).sum(axis=1) / poids.sum(axis=1))
        return np.concatenate(sorties)
