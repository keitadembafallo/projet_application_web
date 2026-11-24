"""Algorithmes codés à la main avec NumPy.

Chaque classe respecte l'interface scikit-learn (``fit`` / ``predict``) afin de
pouvoir être évaluée, validée par validation croisée et sauvegardée exactement
comme un modèle scikit-learn.
"""

from .kmeans import KMeansManuel
from .knn import KNNClassifieurManuel, KNNRegresseurManuel
from .naive_bayes import NaiveBayesGaussienManuel
from .regression_lineaire import RegressionLineaireManuelle
from .regression_logistique import RegressionLogistiqueManuelle

__all__ = [
    "KMeansManuel",
    "KNNClassifieurManuel",
    "KNNRegresseurManuel",
    "NaiveBayesGaussienManuel",
    "RegressionLineaireManuelle",
    "RegressionLogistiqueManuelle",
]
