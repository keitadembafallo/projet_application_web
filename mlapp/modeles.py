"""Catalogue des algorithmes et entraînement des modèles.

Implémentation hybride :
* codés à la main avec NumPy : régressions linéaires (simple, multiple,
  polynomiale), régression logistique, KNN, naïf bayésien, K-means ;
* scikit-learn : arbre de décision, Random Forest, SVM, réseau de neurones.

Les algorithmes manuels proposent aussi leur équivalent scikit-learn, ce qui
permet de vérifier dans l'application que les deux donnent les mêmes résultats.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import evaluation
from . import types_variables as tv
from .algorithmes import (
    KMeansManuel, KNNClassifieurManuel, KNNRegresseurManuel, NaiveBayesGaussienManuel,
    RegressionLineaireManuelle, RegressionLogistiqueManuelle,
)

REGRESSION, CLASSIFICATION, CLUSTERING = "Régression", "Classification", "Clustering"
MANUELLE, SKLEARN = "Manuelle (NumPy)", "scikit-learn"


@dataclass
class Parametre:
    """Hyperparamètre réglable depuis l'interface."""
    cle: str
    libelle: str
    type: str  # "entier", "reel", "choix", "texte"
    defaut: object
    mini: float | None = None
    maxi: float | None = None
    choix: list | None = None
    aide: str = ""
    si_implementation: str | None = None  # paramètre propre à une implémentation


@dataclass
class Algorithme:
    cle: str
    nom: str
    taches: tuple
    implementations: tuple
    parametres: list = field(default_factory=list)
    standardiser: bool = False  # standardisation recommandée par défaut
    resume: str = ""
    quand_utiliser: str = ""  # phrase simple affichée à côté du nom


def _couches(texte) -> tuple:
    """« 64, 32 » -> (64, 32)."""
    try:
        couches = tuple(int(v) for v in str(texte).replace(";", ",").split(",") if v.strip())
    except ValueError as erreur:
        raise ValueError("Couches cachées : entiers séparés par des virgules, ex. « 64, 32 ».") from erreur
    if not couches or min(couches) < 1:
        raise ValueError("Indiquez au moins une couche cachée d'au moins 1 neurone.")
    return couches


_P_METHODE = Parametre("methode", "Méthode de résolution", "choix", "equation_normale",
                       choix=["equation_normale", "descente_gradient"], si_implementation=MANUELLE,
                       aide="Équation normale : solution exacte. Descente de gradient : solution itérative.")
_P_TAUX = Parametre("taux_apprentissage", "Taux d'apprentissage", "reel", 0.05, 0.0001, 1.0, si_implementation=MANUELLE,
                    aide="Taille du pas de la descente de gradient.")
_P_ITER = Parametre("iterations", "Itérations", "entier", 2000, 50, 20000, si_implementation=MANUELLE)
_P_PROFONDEUR = Parametre("max_depth", "Profondeur maximale (0 = illimitée)", "entier", 0, 0, 50,
                          aide="Limiter la profondeur réduit le sur-apprentissage.")

CATALOGUE: dict[str, Algorithme] = {a.cle: a for a in [
    Algorithme("reg_lin_simple", "Régression linéaire simple", (REGRESSION,), (MANUELLE, SKLEARN),
               [_P_METHODE, _P_TAUX, _P_ITER], resume="Une seule variable explicative : y = a·x + b.",
               quand_utiliser="Une seule variable explique la valeur à prédire, en ligne droite."),
    Algorithme("reg_lin_multiple", "Régression linéaire multiple", (REGRESSION,), (MANUELLE, SKLEARN),
               [_P_METHODE, _P_TAUX, _P_ITER], resume="Plusieurs variables explicatives : y = b + Σ wᵢ·xᵢ.",
               quand_utiliser="Premier essai pour prédire un nombre : simple, rapide et facile à expliquer."),
    Algorithme("reg_polynomiale", "Régression polynomiale", (REGRESSION,), (MANUELLE, SKLEARN),
               [Parametre("degre", "Degré du polynôme", "entier", 2, 2, 6, aide="Un degré élevé peut sur-apprendre."),
                _P_METHODE, _P_TAUX, _P_ITER], resume="Ajoute les puissances et produits des variables.",
               quand_utiliser="Le lien entre les variables et la valeur à prédire est courbe plutôt que droit."),
    Algorithme("reg_logistique", "Régression logistique", (CLASSIFICATION,), (MANUELLE, SKLEARN),
               [Parametre("taux_apprentissage", "Taux d'apprentissage", "reel", 0.1, 0.0001, 2.0, si_implementation=MANUELLE),
                Parametre("iterations", "Itérations", "entier", 1500, 50, 20000),
                Parametre("regularisation", "Régularisation L2", "reel", 0.0, 0.0, 10.0, si_implementation=MANUELLE),
                Parametre("C", "C (inverse de la régularisation)", "reel", 1.0, 0.001, 1000.0, si_implementation=SKLEARN)],
               standardiser=True, resume="Classification par probabilités (sigmoïde / softmax).",
               quand_utiliser="Premier essai pour prédire une catégorie : simple, rapide, et donne la probabilité de chaque réponse."),
    Algorithme("arbre_decision", "Arbre de décision", (CLASSIFICATION, REGRESSION), (SKLEARN,),
               [_P_PROFONDEUR,
                Parametre("min_samples_split", "Exemples minimum pour diviser", "entier", 2, 2, 100),
                Parametre("min_samples_leaf", "Exemples minimum par feuille", "entier", 1, 1, 100),
                Parametre("criterion", "Critère (classification)", "choix", "gini", choix=["gini", "entropy"])],
               resume="Suite de questions sur les variables, lisible comme un organigramme.",
               quand_utiliser="Vous voulez des règles lisibles, du type « si âge < 10 alors… »."),
    Algorithme("naive_bayes", "Naïf bayésien (gaussien)", (CLASSIFICATION,), (MANUELLE, SKLEARN),
               [Parametre("lissage_variance", "Lissage de la variance", "reel", 1e-9, 0.0, 1.0)],
               resume="Théorème de Bayes avec variables supposées indépendantes.",
               quand_utiliser="Peu de lignes ou besoin d'une réponse très rapide ; souvent un peu moins précis."),
    Algorithme("svm", "Support Vector Machine (SVM)", (CLASSIFICATION, REGRESSION), (SKLEARN,),
               [Parametre("kernel", "Noyau", "choix", "rbf", choix=["rbf", "linear", "poly", "sigmoid"]),
                Parametre("C", "C (pénalité des erreurs)", "reel", 1.0, 0.001, 1000.0),
                Parametre("gamma", "Gamma", "choix", "scale", choix=["scale", "auto"]),
                Parametre("degree", "Degré (noyau poly)", "entier", 3, 2, 6)],
               standardiser=True, resume="Cherche la frontière de marge maximale entre les classes.",
               quand_utiliser="Jeu de taille moyenne où les cas sont difficiles à séparer ; plus lent sur de gros volumes."),
    Algorithme("foret_aleatoire", "Random Forest", (CLASSIFICATION, REGRESSION), (SKLEARN,),
               [Parametre("n_estimators", "Nombre d'arbres", "entier", 100, 10, 1000), _P_PROFONDEUR,
                Parametre("min_samples_leaf", "Exemples minimum par feuille", "entier", 1, 1, 100),
                Parametre("max_features", "Variables testées par division", "choix", "sqrt", choix=["sqrt", "log2", "toutes"])],
               resume="Vote de nombreux arbres entraînés sur des échantillons aléatoires.",
               quand_utiliser="Souvent le plus précis sans réglage : un bon choix par défaut."),
    Algorithme("knn", "K plus proches voisins (KNN)", (CLASSIFICATION, REGRESSION), (MANUELLE, SKLEARN),
               [Parametre("k", "Nombre de voisins k", "entier", 5, 1, 100),
                Parametre("distance", "Distance", "choix", "euclidienne", choix=["euclidienne", "manhattan"]),
                Parametre("ponderation", "Pondération des voisins", "choix", "uniforme", choix=["uniforme", "distance"])],
               standardiser=True, resume="Prédit comme les k exemples les plus ressemblants.",
               quand_utiliser="Des cas qui se ressemblent ont la même réponse ; marche mieux avec peu de variables."),
    Algorithme("reseau_neurones", "Réseau de neurones (MLP)", (CLASSIFICATION, REGRESSION), (SKLEARN,),
               [Parametre("couches", "Couches cachées (neurones)", "texte", "64, 32", aide="Ex. « 64, 32 » = 2 couches."),
                Parametre("activation", "Fonction d'activation", "choix", "relu", choix=["relu", "tanh", "logistic"]),
                Parametre("learning_rate_init", "Taux d'apprentissage", "reel", 0.001, 0.00001, 1.0),
                Parametre("alpha", "Régularisation L2 (alpha)", "reel", 0.0001, 0.0, 10.0),
                Parametre("max_iter", "Époques maximum", "entier", 500, 50, 5000)],
               standardiser=True, resume="Couches de neurones entraînées par rétropropagation.",
               quand_utiliser="Beaucoup de lignes et des liens complexes ; plus long à entraîner et moins lisible."),
    Algorithme("kmeans", "K-means", (CLUSTERING,), (MANUELLE, SKLEARN),
               [Parametre("k", "Nombre de groupes k", "entier", 3, 2, 20),
                Parametre("iterations_max", "Itérations maximum", "entier", 300, 10, 2000),
                Parametre("n_initialisations", "Nombre d'initialisations", "entier", 10, 1, 50)],
               standardiser=True, resume="Regroupe les données en k groupes sans variable cible.",
               quand_utiliser="Regrouper des lignes qui se ressemblent, sans variable à prédire."),
]}


def algorithmes_pour(tache: str) -> list[Algorithme]:
    return [a for a in CATALOGUE.values() if tache in a.taches]


LIGNES_MAX_VALIDATION_CROISEE, PLIS_RECHERCHE = 5_000, 5  # recherche du meilleur modèle
SVM_LIGNES_MAX = 10_000  # au-delà, le SVM devient trop lent
POLYNOMIALE_VARIABLES_MAX = 10  # au-delà, le nombre de termes explose


def tache_pour_type(type_variable: str) -> str | None:
    """Tâche déduite du type de la variable à prédire (None pour un identifiant)."""
    return {tv.NOMBRE: REGRESSION, tv.CATEGORIE: CLASSIFICATION, tv.CATEGORIE_ORDONNEE: CLASSIFICATION}.get(type_variable)


def algorithmes_adaptes(tache: str, n_variables: int, n_lignes: int) -> list[Algorithme]:
    """Algorithmes de la tâche, sans ceux qui ne conviennent pas à ces données."""
    return [a for a in algorithmes_pour(tache)
            if not (a.cle == "reg_lin_simple" and n_variables != 1)
            and not (a.cle == "reg_polynomiale" and n_variables > POLYNOMIALE_VARIABLES_MAX)
            and not (a.cle == "svm" and n_lignes > SVM_LIGNES_MAX)]


def parametres_par_defaut(algo: Algorithme, implementation: str) -> dict:
    return {p.cle: p.defaut for p in algo.parametres if p.si_implementation in (None, implementation)}


def creer_estimateur(cle: str, tache: str, implementation: str, p: dict, graine: int = 42):
    """Construit l'estimateur (non entraîné) correspondant aux choix de l'utilisateur."""
    manuel = implementation == MANUELLE
    profondeur = p.get("max_depth") or None
    if cle in ("reg_lin_simple", "reg_lin_multiple", "reg_polynomiale"):
        degre = int(p.get("degre", 1)) if cle == "reg_polynomiale" else 1
        if manuel:
            return RegressionLineaireManuelle(degre=degre, methode=p.get("methode", "equation_normale"),
                                              taux_apprentissage=p.get("taux_apprentissage", 0.05),
                                              iterations=p.get("iterations", 2000))
        if degre > 1:
            return make_pipeline(PolynomialFeatures(degre, include_bias=False), StandardScaler(), LinearRegression())
        return LinearRegression()
    if cle == "reg_logistique":
        if manuel:
            return RegressionLogistiqueManuelle(p.get("taux_apprentissage", 0.1), p.get("iterations", 1500), p.get("regularisation", 0.0))
        return LogisticRegression(C=p.get("C", 1.0), max_iter=int(p.get("iterations", 1500)))
    if cle == "arbre_decision":
        commun = dict(max_depth=profondeur, min_samples_split=p.get("min_samples_split", 2),
                      min_samples_leaf=p.get("min_samples_leaf", 1), random_state=graine)
        if tache == CLASSIFICATION:
            return DecisionTreeClassifier(criterion=p.get("criterion", "gini"), **commun)
        return DecisionTreeRegressor(**commun)
    if cle == "naive_bayes":
        lissage = p.get("lissage_variance", 1e-9)
        return NaiveBayesGaussienManuel(lissage) if manuel else GaussianNB(var_smoothing=lissage)
    if cle == "svm":
        commun = dict(kernel=p.get("kernel", "rbf"), C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), degree=p.get("degree", 3))
        if tache == CLASSIFICATION:
            # Calibration des scores du SVM en probabilités (nécessaires à la courbe ROC).
            return CalibratedClassifierCV(SVC(random_state=graine, **commun), ensemble=False, cv=3)
        return TransformedTargetRegressor(SVR(**commun), transformer=StandardScaler())
    if cle == "foret_aleatoire":
        max_features = p.get("max_features", "sqrt")
        commun = dict(n_estimators=p.get("n_estimators", 100), max_depth=profondeur,
                      min_samples_leaf=p.get("min_samples_leaf", 1),
                      max_features=None if max_features == "toutes" else max_features, random_state=graine, n_jobs=-1)
        return RandomForestClassifier(**commun) if tache == CLASSIFICATION else RandomForestRegressor(**commun)
    if cle == "knn":
        k = int(p.get("k", 5))
        if manuel:
            classe = KNNClassifieurManuel if tache == CLASSIFICATION else KNNRegresseurManuel
            return classe(k, p.get("distance", "euclidienne"), p.get("ponderation", "uniforme"))
        commun = dict(n_neighbors=k, metric="euclidean" if p.get("distance", "euclidienne") == "euclidienne" else "manhattan",
                      weights="uniform" if p.get("ponderation", "uniforme") == "uniforme" else "distance")
        return KNeighborsClassifier(**commun) if tache == CLASSIFICATION else KNeighborsRegressor(**commun)
    if cle == "reseau_neurones":
        commun = dict(hidden_layer_sizes=_couches(p.get("couches", "64, 32")), activation=p.get("activation", "relu"),
                      learning_rate_init=p.get("learning_rate_init", 0.001), alpha=p.get("alpha", 0.0001),
                      max_iter=int(p.get("max_iter", 500)), random_state=graine)
        if tache == CLASSIFICATION:
            return MLPClassifier(**commun)
        return TransformedTargetRegressor(MLPRegressor(**commun), transformer=StandardScaler())
    if cle == "kmeans":
        if manuel:
            return KMeansManuel(p.get("k", 3), p.get("iterations_max", 300), p.get("n_initialisations", 10), graine=graine)
        return KMeans(n_clusters=int(p.get("k", 3)), max_iter=int(p.get("iterations_max", 300)),
                      n_init=int(p.get("n_initialisations", 10)), random_state=graine)
    raise ValueError(f"Algorithme inconnu : {cle}")


def preparer_X(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Vérifie que les variables explicatives sont numériques et complètes."""
    if not variables:
        raise ValueError("Sélectionnez au moins une variable explicative.")
    X = df[variables]
    non_numeriques = [c for c in variables if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
    if non_numeriques:
        raise ValueError("Variables non numériques : " + ", ".join(non_numeriques)
                         + ". Transformez-les dans la page « Préparation » ou retirez-les.")
    manquantes = [c for c in variables if X[c].isna().any()]
    if manquantes:
        raise ValueError("Valeurs manquantes dans : " + ", ".join(manquantes)
                         + ". Traitez-les dans la page « Préparation ».")
    return X.astype(float)


def modele_final(resultat: dict):
    """Renvoie l'estimateur sans l'éventuelle étape de standardisation."""
    modele = resultat["modele"]
    return modele.named_steps["modele"] if isinstance(modele, Pipeline) and "modele" in modele.named_steps else modele


def entrainer(df, tache, algo_cle, implementation, params, variables, cible=None, taille_test=0.2,
              graine=42, standardiser=True, plis_cv=0, nom_dataset="") -> dict:
    """Entraîne un modèle et renvoie un dictionnaire de résultats complet."""
    algo = CATALOGUE[algo_cle]
    if tache not in algo.taches:
        raise ValueError(f"{algo.nom} ne traite pas la tâche « {tache} ».")
    if algo_cle == "reg_lin_simple" and len(variables) != 1:
        raise ValueError("La régression linéaire simple utilise exactement une variable explicative.")
    X = preparer_X(df, variables)
    estimateur = creer_estimateur(algo_cle, tache, implementation, params, graine)
    modele = Pipeline([("standardisation", StandardScaler()), ("modele", estimateur)]) if standardiser else estimateur

    resultat = {
        "algo_cle": algo_cle, "algorithme": algo.nom, "implementation": implementation, "tache": tache,
        "params": dict(params), "variables": list(variables), "cible": cible, "standardiser": standardiser,
        "dataset": nom_dataset, "graine": graine, "cv": None, "encodeur": None, "classes": None,
    }
    debut = time.perf_counter()

    if tache == CLUSTERING:
        if len(X) < 3:
            raise ValueError("Il faut au moins 3 lignes pour un clustering.")
        etiquettes = modele.fit_predict(X)
        resultat.update(modele=modele, X=X, etiquettes=np.asarray(etiquettes), n_train=len(X), n_test=0,
                        duree=time.perf_counter() - debut)
        Xs = modele.named_steps["standardisation"].transform(X) if standardiser else X.to_numpy()
        resultat["X_modele"] = Xs
        resultat["metriques"] = evaluation.metriques_clustering(Xs, etiquettes, modele_final(resultat))
        return resultat

    if cible is None or cible in variables:
        raise ValueError("Choisissez une variable cible distincte des variables explicatives.")
    y = df[cible]
    if y.isna().any():
        raise ValueError(f"La cible « {cible} » contient des valeurs manquantes : traitez-les d'abord.")
    stratifier = None
    if tache == CLASSIFICATION:
        n_classes = y.nunique()
        if n_classes < 2:
            raise ValueError("La cible ne contient qu'une seule classe.")
        if n_classes > 50:
            raise ValueError(f"La cible contient {n_classes} valeurs distinctes : est-ce plutôt une régression ?")
        encodeur = LabelEncoder().fit(y.astype(str) if not pd.api.types.is_numeric_dtype(y) else y)
        y = pd.Series(encodeur.transform(y.astype(str) if not pd.api.types.is_numeric_dtype(y) else y), index=y.index)
        resultat.update(encodeur=encodeur, classes=[str(c) for c in encodeur.classes_])
        if y.value_counts().min() >= 2:
            stratifier = y
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError(f"La cible « {cible} » doit être numérique pour une régression.")
        y = y.astype(float)
    if len(X) < 10:
        raise ValueError("Il faut au moins 10 lignes pour séparer entraînement et test.")

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=taille_test, random_state=graine, stratify=stratifier)
    except ValueError:  # classes trop rares pour stratifier avec cette taille de test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=taille_test, random_state=graine)
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)
    resultat.update(modele=modele, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                    y_pred=np.asarray(y_pred), y_pred_train=np.asarray(modele.predict(X_train)),
                    n_train=len(X_train), n_test=len(X_test), duree=time.perf_counter() - debut)

    if tache == CLASSIFICATION:
        resultat["y_proba"] = modele.predict_proba(X_test) if hasattr(modele, "predict_proba") else None
        resultat["metriques"] = evaluation.metriques_classification(y_test, y_pred, resultat["y_proba"])
        resultat["metriques_train"] = evaluation.metriques_classification(y_train, resultat["y_pred_train"])
    else:
        resultat["metriques"] = evaluation.metriques_regression(y_test, y_pred)
        resultat["metriques_train"] = evaluation.metriques_regression(y_train, resultat["y_pred_train"])
    if plis_cv and plis_cv >= 2:
        resultat["cv"] = evaluation.validation_croisee(modele, X, y, tache, plis_cv, graine)
    return resultat


def predire(resultat: dict, X_nouveau: pd.DataFrame) -> np.ndarray:
    """Applique un modèle entraîné à de nouvelles lignes (classes d'origine restituées)."""
    y = resultat["modele"].predict(X_nouveau[resultat["variables"]].astype(float))
    if resultat.get("encodeur") is not None:
        y = resultat["encodeur"].inverse_transform(np.asarray(y).astype(int))
    return y


def trouver_meilleur(df, tache, variables, cible, nom_dataset="", progression=None):
    """Entraîne chaque algorithme adapté avec ses réglages par défaut et les classe du meilleur au moins bon.

    Jusqu'à 5 000 lignes, le classement repose sur la moyenne d'une validation croisée à 5 plis (plus fiable
    qu'un seul découpage) ; au-delà, sur le score de test (plus rapide).
    Renvoie (liste de résultats triée, liste d'erreurs). ``progression(i, n, nom)`` est appelée avant chaque algorithme.
    """
    preparer_X(df, variables)  # un problème de données arrête tout de suite, avec un message clair
    algos = algorithmes_adaptes(tache, len(variables), len(df))
    plis = PLIS_RECHERCHE if len(df) <= LIGNES_MAX_VALIDATION_CROISEE else 0
    resultats, erreurs = [], []
    for i, algo in enumerate(algos):
        if progression:
            progression(i, len(algos), algo.nom)
        implementation = algo.implementations[0]
        try:
            resultats.append(entrainer(df, tache, algo.cle, implementation, parametres_par_defaut(algo, implementation),
                                       variables, cible, 0.2, 42, algo.standardiser, plis, nom_dataset))
        except Exception as erreur:
            erreurs.append(f"{algo.nom} : {erreur}")
    resultats.sort(key=lambda r: score_de_classement(r), reverse=True)
    return resultats, erreurs


def score_de_classement(r: dict) -> float:
    """Score principal : moyenne de la validation croisée si elle a été faite, sinon score de test."""
    metrique = evaluation.METRIQUE_PRINCIPALE[r["tache"]][0]
    return r["cv"]["moyennes"][metrique] if r.get("cv") else r["metriques"][metrique]
