"""K-means (algorithme de Lloyd, initialisation k-means++) codé avec NumPy."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


def _distances_carrees(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d2 = (X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :] - 2 * X @ C.T
    return np.maximum(d2, 0.0)


class KMeansManuel(ClusterMixin, BaseEstimator):
    """Partitionne les données en k groupes en minimisant l'inertie intra-classe.

    1. choisir k centres (k-means++ : centres initiaux éloignés les uns des autres) ;
    2. affecter chaque point au centre le plus proche ;
    3. déplacer chaque centre à la moyenne de ses points ;
    4. répéter 2-3 jusqu'à stabilisation.

    L'algorithme est relancé ``n_initialisations`` fois ; on garde la meilleure inertie.
    """

    def __init__(self, k=3, iterations_max=300, n_initialisations=10, tolerance=1e-6, graine=42):
        self.k = k
        self.iterations_max = iterations_max
        self.n_initialisations = n_initialisations
        self.tolerance = tolerance
        self.graine = graine

    def _initialiser(self, X, rng):
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, int(self.k)):
            d2 = _distances_carrees(X, np.array(centres)).min(axis=1)
            total = d2.sum()
            proba = d2 / total if total > 0 else np.full(len(X), 1 / len(X))
            centres.append(X[rng.choice(len(X), p=proba)])
        return np.array(centres)

    def _une_execution(self, X, rng):
        centres = self._initialiser(X, rng)
        historique = []
        for iteration in range(1, int(self.iterations_max) + 1):
            D = _distances_carrees(X, centres)
            etiquettes = D.argmin(axis=1)
            historique.append(float(D[np.arange(len(X)), etiquettes].sum()))
            nouveaux = centres.copy()
            for c in range(int(self.k)):
                membres = X[etiquettes == c]
                # Un groupe vide récupère le point le plus mal représenté.
                nouveaux[c] = membres.mean(axis=0) if len(membres) else X[D.min(axis=1).argmax()]
            deplacement = float(np.sum((nouveaux - centres) ** 2))
            centres = nouveaux
            if deplacement <= self.tolerance:
                break
        D = _distances_carrees(X, centres)
        etiquettes = D.argmin(axis=1)
        inertie = float(D[np.arange(len(X)), etiquettes].sum())
        return centres, etiquettes, inertie, iteration, historique

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if not 1 <= int(self.k) <= len(X):
            raise ValueError("k doit être compris entre 1 et le nombre de lignes.")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.graine)
        meilleur = None
        for _ in range(int(self.n_initialisations)):
            resultat = self._une_execution(X, rng)
            if meilleur is None or resultat[2] < meilleur[2]:
                meilleur = resultat
        (self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_, self.historique_inertie_) = meilleur
        return self

    def predict(self, X):
        return _distances_carrees(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)
