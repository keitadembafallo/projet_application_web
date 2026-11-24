"""Régression linéaire simple, multiple et polynomiale codée avec NumPy."""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


def termes_polynomiaux(n_variables: int, degre: int) -> list[tuple[int, ...]]:
    """Liste les monômes de degré 1 à ``degre`` (indices des variables multipliées).

    Exemple avec 2 variables et degré 2 : x0, x1, x0², x0·x1, x1².
    """
    termes: list[tuple[int, ...]] = []
    for d in range(1, degre + 1):
        termes.extend(combinations_with_replacement(range(n_variables), d))
    return termes


def developper_polynome(X: np.ndarray, termes: list[tuple[int, ...]]) -> np.ndarray:
    """Construit la matrice des monômes à partir de la matrice des variables."""
    return np.column_stack([np.prod(X[:, list(t)], axis=1) for t in termes])


class RegressionLineaireManuelle(RegressorMixin, BaseEstimator):
    """Régression linéaire y = b + w·x résolue à la main.

    * 1 variable, degré 1  -> régression linéaire **simple**
    * p variables, degré 1 -> régression linéaire **multiple**
    * degré > 1            -> régression **polynomiale**

    Deux méthodes de résolution :

    ``equation_normale``
        Solution exacte des moindres carrés : w = (XᵀX)⁻¹ Xᵀy (pseudo-inverse).
    ``descente_gradient``
        Minimisation itérative de l'erreur quadratique moyenne ; l'historique
        du coût est conservé dans ``historique_cout_``.
    """

    def __init__(self, degre=1, methode="equation_normale", taux_apprentissage=0.05, iterations=2000):
        self.degre = degre
        self.methode = methode
        self.taux_apprentissage = taux_apprentissage
        self.iterations = iterations

    def _preparer(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return developper_polynome(X, self.termes_) if self.degre > 1 else X

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, dtype=float).ravel()
        self.n_features_in_ = X.shape[1]
        self.termes_ = termes_polynomiaux(X.shape[1], int(self.degre))
        Z = self._preparer(X)

        # Centrage-réduction interne : stabilise les deux méthodes numériquement.
        self.moyennes_ = Z.mean(axis=0)
        self.ecarts_ = Z.std(axis=0)
        self.ecarts_[self.ecarts_ == 0] = 1.0
        Zs = (Z - self.moyennes_) / self.ecarts_
        n = len(y)
        A = np.column_stack([np.ones(n), Zs])  # colonne de 1 pour l'ordonnée

        if self.methode == "equation_normale":
            theta = np.linalg.pinv(A.T @ A) @ A.T @ y
            self.historique_cout_ = []
        elif self.methode == "descente_gradient":
            theta = np.zeros(A.shape[1])
            couts = []
            for _ in range(int(self.iterations)):
                erreur = A @ theta - y
                couts.append(float(erreur @ erreur) / (2 * n))
                theta -= self.taux_apprentissage * (A.T @ erreur) / n
            self.historique_cout_ = couts
        else:
            raise ValueError(f"Méthode inconnue : {self.methode}")

        # Retour aux coefficients dans l'échelle d'origine des monômes.
        self.coef_ = theta[1:] / self.ecarts_
        self.intercept_ = float(theta[0] - np.sum(theta[1:] * self.moyennes_ / self.ecarts_))
        return self

    def predict(self, X):
        return self._preparer(X) @ self.coef_ + self.intercept_

    def noms_termes(self, noms_variables: list[str]) -> list[str]:
        """Nom lisible de chaque coefficient (ex. « age × bmi », « bmi^2 »)."""
        noms = []
        for terme in self.termes_:
            morceaux = []
            for i in sorted(set(terme)):
                puissance = terme.count(i)
                morceaux.append(noms_variables[i] + (f"^{puissance}" if puissance > 1 else ""))
            noms.append(" × ".join(morceaux))
        return noms
