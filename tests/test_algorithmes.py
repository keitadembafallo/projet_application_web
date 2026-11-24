"""Les algorithmes codés à la main doivent retrouver les résultats de scikit-learn."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from mlapp.algorithmes import (
    KMeansManuel, KNNClassifieurManuel, KNNRegresseurManuel, NaiveBayesGaussienManuel,
    RegressionLineaireManuelle, RegressionLogistiqueManuelle,
)

X_iris, y_iris = load_iris(return_X_y=True)
X_diab, y_diab = load_diabetes(return_X_y=True)


def test_regression_simple_formule_fermee():
    x, y = X_diab[:, 2], y_diab
    pente = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    modele = RegressionLineaireManuelle().fit(x.reshape(-1, 1), y)
    assert modele.coef_[0] == pytest.approx(pente)
    assert modele.intercept_ == pytest.approx(y.mean() - pente * x.mean())


def test_regression_multiple_egale_sklearn():
    manuel, reference = RegressionLineaireManuelle().fit(X_diab, y_diab), LinearRegression().fit(X_diab, y_diab)
    assert np.allclose(manuel.coef_, reference.coef_)
    assert manuel.intercept_ == pytest.approx(reference.intercept_)


def test_descente_gradient_rejoint_equation_normale():
    X = X_diab[:, [2, 3, 8]]
    exact = RegressionLineaireManuelle().fit(X, y_diab)
    iteratif = RegressionLineaireManuelle(methode="descente_gradient", taux_apprentissage=0.1, iterations=3000).fit(X, y_diab)
    assert np.allclose(exact.predict(X), iteratif.predict(X), atol=1e-3)
    assert iteratif.historique_cout_[-1] < iteratif.historique_cout_[0]


@pytest.mark.parametrize("degre", [2, 3])
def test_regression_polynomiale_egale_sklearn(degre):
    X = X_diab[:, :3]
    manuel = RegressionLineaireManuelle(degre=degre).fit(X, y_diab)
    reference = make_pipeline(PolynomialFeatures(degre, include_bias=False), StandardScaler(), LinearRegression()).fit(X, y_diab)
    assert np.allclose(manuel.predict(X), reference.predict(X), atol=1e-6)
    assert len(manuel.noms_termes(["a", "b", "c"])) == len(manuel.coef_)


def test_regression_logistique_proche_sklearn():
    manuel = RegressionLogistiqueManuelle(taux_apprentissage=0.5, iterations=5000).fit(X_iris, y_iris)
    reference = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000)).fit(X_iris, y_iris)
    assert np.mean(manuel.predict(X_iris) == reference.predict(X_iris)) >= 0.98
    assert np.allclose(manuel.predict_proba(X_iris).sum(axis=1), 1)
    assert manuel.historique_cout_[-1] < manuel.historique_cout_[0]


def test_regression_logistique_etiquettes_texte():
    y = np.array(["oui", "non"])[(X_iris[:, 2] > 2.5).astype(int)]
    modele = RegressionLogistiqueManuelle().fit(X_iris, y)
    assert set(modele.predict(X_iris)) == {"oui", "non"}
    assert modele.score(X_iris, y) == 1.0


@pytest.mark.parametrize("distance,metrique", [("euclidienne", "euclidean"), ("manhattan", "manhattan")])
@pytest.mark.parametrize("ponderation,poids", [("uniforme", "uniform"), ("distance", "distance")])
def test_knn_egal_sklearn(distance, metrique, ponderation, poids):
    # k impair et pondération : pas d'égalité de votes possible avec 3 classes sur ce jeu.
    X_train, X_test = X_iris[::2], X_iris[1::2]
    manuel = KNNClassifieurManuel(5, distance, ponderation).fit(X_train, y_iris[::2])
    reference = KNeighborsClassifier(5, metric=metrique, weights=poids).fit(X_train, y_iris[::2])
    assert np.mean(manuel.predict(X_test) == reference.predict(X_test)) >= 0.98
    regresseur = KNNRegresseurManuel(5, distance, ponderation).fit(X_diab[::2], y_diab[::2])
    ref_reg = KNeighborsRegressor(5, metric=metrique, weights=poids).fit(X_diab[::2], y_diab[::2])
    assert np.allclose(regresseur.predict(X_diab[1::2]), ref_reg.predict(X_diab[1::2]))


def test_knn_k_invalide():
    with pytest.raises(ValueError):
        KNNClassifieurManuel(k=500).fit(X_iris, y_iris)


def test_naive_bayes_egal_sklearn():
    manuel, reference = NaiveBayesGaussienManuel().fit(X_iris, y_iris), GaussianNB().fit(X_iris, y_iris)
    assert np.array_equal(manuel.predict(X_iris), reference.predict(X_iris))
    assert np.allclose(manuel.predict_proba(X_iris), reference.predict_proba(X_iris), atol=1e-8)


def test_kmeans_egal_sklearn():
    X = StandardScaler().fit_transform(load_wine().data)
    manuel = KMeansManuel(k=3, graine=0).fit(X)
    reference = KMeans(3, n_init=10, random_state=0).fit(X)
    assert manuel.inertia_ == pytest.approx(reference.inertia_, rel=1e-3)
    assert len(np.unique(manuel.labels_)) == 3
    assert np.array_equal(manuel.predict(X), manuel.labels_)
    # L'inertie ne peut que décroître d'une itération à l'autre.
    assert all(a >= b - 1e-9 for a, b in zip(manuel.historique_inertie_, manuel.historique_inertie_[1:]))
