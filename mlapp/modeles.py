"""Catalogue des algorithmes et entraînement des modèles (tous fournis par scikit-learn)."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from math import ceil, comb

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import evaluation
from . import types_variables as tv
from .donnees import ErreurDonnees, texte_erreur

REGRESSION, CLASSIFICATION, CLUSTERING = "Régression", "Classification", "Clustering"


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


@dataclass
class Algorithme:
    cle: str
    nom: str
    taches: tuple
    parametres: list = field(default_factory=list)
    standardiser: bool = False  # standardisation recommandée par défaut
    resume: str = ""
    quand_utiliser: str = ""  # phrase simple affichée à côté du nom


def _couches(texte) -> tuple:
    """« 64, 32 » -> (64, 32)."""
    try:
        couches = tuple(int(v) for v in str(texte).replace(";", ",").split(",") if v.strip())
    except ValueError as erreur:
        raise ErreurDonnees("Couches cachées : entiers séparés par des virgules, ex. « 64, 32 ».") from erreur
    if not couches or min(couches) < 1:
        raise ErreurDonnees("Indiquez au moins une couche cachée d'au moins 1 neurone.")
    return couches


_P_PROFONDEUR = Parametre("max_depth", "Profondeur maximale (0 = illimitée)", "entier", 0, 0, 50,
                          aide="Limiter la profondeur réduit le sur-apprentissage.")

CATALOGUE: dict[str, Algorithme] = {a.cle: a for a in [
    Algorithme("reg_lin_simple", "Régression linéaire simple", (REGRESSION,),
               resume="Une seule variable explicative : y = a·x + b.",
               quand_utiliser="Une seule variable explique la valeur à prédire, en ligne droite."),
    Algorithme("reg_lin_multiple", "Régression linéaire multiple", (REGRESSION,),
               resume="Plusieurs variables explicatives : y = b + Σ wᵢ·xᵢ.",
               quand_utiliser="Premier essai pour prédire un nombre : simple, rapide et facile à expliquer."),
    Algorithme("reg_polynomiale", "Régression polynomiale", (REGRESSION,),
               [Parametre("degre", "Degré du polynôme", "entier", 2, 2, 6, aide="Un degré élevé peut sur-apprendre.")],
               resume="Ajoute les puissances et produits des variables.",
               quand_utiliser="Le lien entre les variables et la valeur à prédire est courbe plutôt que droit."),
    Algorithme("reg_logistique", "Régression logistique", (CLASSIFICATION,),
               [Parametre("iterations", "Itérations", "entier", 1500, 50, 20000),
                Parametre("C", "C (inverse de la régularisation)", "reel", 1.0, 0.001, 1000.0)],
               standardiser=True, resume="Classification par probabilités (sigmoïde / softmax).",
               quand_utiliser="Premier essai pour prédire une catégorie : simple, rapide, et donne la probabilité de chaque réponse."),
    Algorithme("arbre_decision", "Arbre de décision", (CLASSIFICATION, REGRESSION),
               [_P_PROFONDEUR,
                Parametre("min_samples_split", "Exemples minimum pour diviser", "entier", 2, 2, 100),
                Parametre("min_samples_leaf", "Exemples minimum par feuille", "entier", 1, 1, 100),
                Parametre("criterion", "Critère (classification)", "choix", "gini", choix=["gini", "entropy"])],
               resume="Suite de questions sur les variables, lisible comme un organigramme.",
               quand_utiliser="Vous voulez des règles lisibles, du type « si âge < 10 alors… »."),
    Algorithme("naive_bayes", "Naïf bayésien (gaussien)", (CLASSIFICATION,),
               [Parametre("lissage_variance", "Lissage de la variance", "reel", 1e-9, 0.0, 1.0)],
               resume="Théorème de Bayes avec variables supposées indépendantes.",
               quand_utiliser="Peu de lignes ou besoin d'une réponse très rapide ; souvent un peu moins précis."),
    Algorithme("svm", "Support Vector Machine (SVM)", (CLASSIFICATION, REGRESSION),
               [Parametre("kernel", "Noyau", "choix", "rbf", choix=["rbf", "linear", "poly", "sigmoid"]),
                Parametre("C", "C (pénalité des erreurs)", "reel", 1.0, 0.001, 1000.0),
                Parametre("gamma", "Gamma", "choix", "scale", choix=["scale", "auto"]),
                Parametre("degree", "Degré (noyau poly)", "entier", 3, 2, 6)],
               standardiser=True, resume="Cherche la frontière de marge maximale entre les classes.",
               quand_utiliser="Jeu de taille moyenne aux liens complexes, difficiles à tracer ; plus lent sur de gros volumes."),
    Algorithme("foret_aleatoire", "Random Forest", (CLASSIFICATION, REGRESSION),
               [Parametre("n_estimators", "Nombre d'arbres", "entier", 100, 10, 1000), _P_PROFONDEUR,
                Parametre("min_samples_leaf", "Exemples minimum par feuille", "entier", 1, 1, 100),
                Parametre("max_features", "Variables testées par division", "choix", "sqrt", choix=["sqrt", "log2", "toutes"])],
               resume="Vote de nombreux arbres entraînés sur des échantillons aléatoires.",
               quand_utiliser="Souvent le plus précis sans réglage : un bon choix par défaut."),
    Algorithme("knn", "K plus proches voisins (KNN)", (CLASSIFICATION, REGRESSION),
               [Parametre("k", "Nombre de voisins k", "entier", 5, 1, 100),
                Parametre("distance", "Distance", "choix", "euclidienne", choix=["euclidienne", "manhattan"]),
                Parametre("ponderation", "Pondération des voisins", "choix", "uniforme", choix=["uniforme", "distance"])],
               standardiser=True, resume="Prédit comme les k exemples les plus ressemblants.",
               quand_utiliser="Des cas qui se ressemblent ont la même réponse ; marche mieux avec peu de variables."),
    Algorithme("reseau_neurones", "Réseau de neurones (MLP)", (CLASSIFICATION, REGRESSION),
               [Parametre("couches", "Couches cachées (neurones)", "texte", "64, 32", aide="Ex. « 64, 32 » = 2 couches."),
                Parametre("activation", "Fonction d'activation", "choix", "relu", choix=["relu", "tanh", "logistic"]),
                Parametre("learning_rate_init", "Taux d'apprentissage", "reel", 0.001, 0.00001, 1.0),
                Parametre("alpha", "Régularisation L2 (alpha)", "reel", 0.0001, 0.0, 10.0),
                Parametre("max_iter", "Époques maximum", "entier", 500, 50, 5000)],
               standardiser=True, resume="Couches de neurones entraînées par rétropropagation.",
               quand_utiliser="Beaucoup de lignes et des liens complexes ; plus long à entraîner et moins lisible."),
    Algorithme("kmeans", "K-means", (CLUSTERING,),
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
K_AUTO, K_MAX_AUTO = "auto", 10  # K-means : nombre de groupes choisi automatiquement, entre 2 et 10
POLYNOMIALE_TERMES_MAX = 1_000  # degré choisi dans les options avancées : 10 variables au degré 4 au plus
ITERATIVES = ("reg_logistique", "reseau_neurones")  # méthodes qui peuvent s'arrêter avant d'avoir fini d'apprendre
PART_VALIDATION_MLP = 0.1  # part des lignes d'entraînement gardée par le réseau de neurones pour son arrêt anticipé
VALIDATION_MIN_MLP = 30  # lignes de validation nécessaires à l'arrêt anticipé (environ 300 lignes d'entraînement)
# Message montré quand scikit-learn échoue pour une raison imprévue (son texte, en anglais, n'est pas montré).
ERREUR_ENTRAINEMENT = "la méthode n'a pas pu s'entraîner sur ces données. Essayez d'autres réglages ou une autre méthode."


def tache_pour_type(type_variable: str) -> str | None:
    """Tâche déduite du type de la variable à prédire (None pour un identifiant)."""
    return {tv.NOMBRE: REGRESSION, tv.CATEGORIE: CLASSIFICATION, tv.CATEGORIE_ORDONNEE: CLASSIFICATION}.get(type_variable)


def algorithmes_adaptes(tache: str, n_variables: int, n_lignes: int, selection_auto: bool = False) -> list[Algorithme]:
    """Algorithmes de la tâche, sans ceux qui ne conviennent pas à ces données.

    Avec ``selection_auto``, chaque méthode choisit ses variables : la régression linéaire simple en garde une,
    la polynomiale au plus 10 ; elles restent donc proposées quel que soit le nombre de variables.
    """
    return [a for a in algorithmes_pour(tache)
            if not (a.cle == "reg_lin_simple" and n_variables != 1 and not selection_auto)
            and not (a.cle == "reg_polynomiale" and n_variables > POLYNOMIALE_VARIABLES_MAX and not selection_auto)
            and not (a.cle == "svm" and n_lignes > SVM_LIGNES_MAX)]


def parametres_par_defaut(algo: Algorithme) -> dict:
    return {p.cle: p.defaut for p in algo.parametres}


def creer_estimateur(cle: str, tache: str, p: dict, graine: int = 42, plis_calibration: int = 3,
                     arret_anticipe: bool = True):
    """Construit l'estimateur scikit-learn (non entraîné) correspondant aux choix de l'utilisateur.

    ``plis_calibration`` : plus petit nombre d'exemples d'une classe parmi les données d'entraînement (SVM
    seulement). La calibration du SVM fait autant de plis que cela, 3 au plus ; sans calibration en dessous de 2.
    ``arret_anticipe`` (réseau de neurones) : l'entraînement s'arrête quand le score sur une part de validation
    (10 % des lignes d'entraînement) ne progresse plus.
    """
    profondeur = p.get("max_depth") or None
    if cle in ("reg_lin_simple", "reg_lin_multiple", "reg_polynomiale"):
        degre = int(p.get("degre", 1)) if cle == "reg_polynomiale" else 1
        if degre > 1:
            return make_pipeline(PolynomialFeatures(degre, include_bias=False), StandardScaler(), LinearRegression())
        return LinearRegression()
    if cle == "reg_logistique":
        return LogisticRegression(C=p.get("C", 1.0), max_iter=int(p.get("iterations", 1500)))
    if cle == "arbre_decision":
        commun = dict(max_depth=profondeur, min_samples_split=p.get("min_samples_split", 2),
                      min_samples_leaf=p.get("min_samples_leaf", 1), random_state=graine)
        if tache == CLASSIFICATION:
            return DecisionTreeClassifier(criterion=p.get("criterion", "gini"), **commun)
        return DecisionTreeRegressor(**commun)
    if cle == "naive_bayes":
        return GaussianNB(var_smoothing=p.get("lissage_variance", 1e-9))
    if cle == "svm":
        commun = dict(kernel=p.get("kernel", "rbf"), C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), degree=p.get("degree", 3))
        if tache == CLASSIFICATION:
            if plis_calibration < 2:  # une classe n'a qu'un exemple d'entraînement : pas de probabilités
                return SVC(random_state=graine, **commun)
            # Calibration des scores du SVM en probabilités (nécessaires à la courbe ROC).
            return CalibratedClassifierCV(SVC(random_state=graine, **commun), ensemble=False, cv=min(3, plis_calibration))
        return TransformedTargetRegressor(SVR(**commun), transformer=StandardScaler())
    if cle == "foret_aleatoire":
        max_features = p.get("max_features", "sqrt")
        commun = dict(n_estimators=p.get("n_estimators", 100), max_depth=profondeur,
                      min_samples_leaf=p.get("min_samples_leaf", 1),
                      max_features=None if max_features == "toutes" else max_features, random_state=graine, n_jobs=-1)
        return RandomForestClassifier(**commun) if tache == CLASSIFICATION else RandomForestRegressor(**commun)
    if cle == "knn":
        commun = dict(n_neighbors=int(p.get("k", 5)), metric="euclidean" if p.get("distance", "euclidienne") == "euclidienne" else "manhattan",
                      weights="uniform" if p.get("ponderation", "uniforme") == "uniforme" else "distance")
        return KNeighborsClassifier(**commun) if tache == CLASSIFICATION else KNeighborsRegressor(**commun)
    if cle == "reseau_neurones":
        commun = dict(hidden_layer_sizes=_couches(p.get("couches", "64, 32")), activation=p.get("activation", "relu"),
                      learning_rate_init=p.get("learning_rate_init", 0.001), alpha=p.get("alpha", 0.0001),
                      max_iter=int(p.get("max_iter", 500)), early_stopping=arret_anticipe,
                      validation_fraction=PART_VALIDATION_MLP, random_state=graine)
        if tache == CLASSIFICATION:
            return MLPClassifier(**commun)
        return TransformedTargetRegressor(MLPRegressor(**commun), transformer=StandardScaler())
    if cle == "kmeans":
        return KMeans(n_clusters=int(p.get("k", 3)), max_iter=int(p.get("iterations_max", 300)),
                      n_init=int(p.get("n_initialisations", 10)), random_state=graine)
    raise ValueError(f"Algorithme inconnu : {cle}")


def preparer_X(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Vérifie que les variables explicatives sont numériques et complètes."""
    if not variables:
        raise ErreurDonnees("Sélectionnez au moins une variable explicative.")
    X = df[variables]
    non_numeriques = [c for c in variables if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
    if non_numeriques:
        raise ErreurDonnees("Variables non numériques : " + ", ".join(non_numeriques)
                            + ". Transformez-les dans la page « Préparation » ou retirez-les.")
    manquantes = [c for c in variables if X[c].isna().any()]
    if manquantes:
        raise ErreurDonnees("Valeurs manquantes dans : " + ", ".join(manquantes)
                            + ". Traitez-les dans la page « Préparation ».")
    return X.astype(float)


def preparer_y(df: pd.DataFrame, tache: str, cible: str | None, variables: list[str]):
    """Vérifie la variable à prédire ; renvoie (y, encodeur). En classification, les classes deviennent 0, 1, 2…"""
    if cible is None or cible in variables:
        raise ErreurDonnees("Choisissez une variable cible distincte des variables explicatives.")
    if len(df) < 10:
        raise ErreurDonnees("Il faut au moins 10 lignes pour séparer entraînement et test.")
    y = df[cible]
    if y.isna().any():
        raise ErreurDonnees(f"La cible « {cible} » contient des valeurs manquantes : traitez-les d'abord.")
    if tache != CLASSIFICATION:
        if not pd.api.types.is_numeric_dtype(y):
            raise ErreurDonnees(f"La cible « {cible} » doit être numérique pour une régression.")
        return y.astype(float), None
    effectifs = y.value_counts()
    if len(effectifs) < 2:
        raise ErreurDonnees("La cible ne contient qu'une seule classe.")
    if len(effectifs) > 50:
        raise ErreurDonnees(f"La cible contient {len(effectifs)} valeurs distinctes : est-ce plutôt une régression ?")
    if effectifs.min() < 2:
        raise ErreurDonnees(f"La valeur « {effectifs.idxmin()} » de « {cible} » n'apparaît que sur une ligne : il faut au "
                            "moins 2 lignes par valeur pour apprendre puis vérifier le modèle. Choisissez une autre "
                            "variable à prédire, ou complétez vos données.")
    valeurs = y if pd.api.types.is_numeric_dtype(y) else y.astype(str)
    encodeur = LabelEncoder().fit(valeurs)
    return pd.Series(encodeur.transform(valeurs), index=y.index), encodeur


def modele_final(resultat: dict):
    """Renvoie l'estimateur sans l'éventuelle étape de standardisation."""
    modele = resultat["modele"]
    return modele.named_steps["modele"] if isinstance(modele, Pipeline) and "modele" in modele.named_steps else modele


def _verifier_reglages(algo: Algorithme, params: dict, n_variables: int, lignes_min: int) -> None:
    """Refuse, avec un message clair, des réglages impossibles sur ces données.

    ``lignes_min`` : nombre de lignes du plus petit ensemble sur lequel le modèle sera entraîné.
    """
    if algo.cle == "reg_polynomiale":
        degre = int(params.get("degre", 2))
        termes = comb(n_variables + degre, degre) - 1
        if termes > POLYNOMIALE_TERMES_MAX:
            raise ErreurDonnees(f"Au degré {degre}, {n_variables} variables donnent {termes} termes : c'est trop. "
                                "Baissez le degré ou retirez des variables.")
    if algo.cle == "knn" and int(params.get("k", 5)) > lignes_min:
        raise ErreurDonnees(f"Le nombre de voisins k ({int(params.get('k', 5))}) dépasse le nombre de lignes "
                            f"d'entraînement ({lignes_min}) : choisissez un k plus petit dans les options avancées.")
    if algo.cle == "kmeans" and int(params.get("k", 3)) > lignes_min:
        raise ErreurDonnees(f"Il y a moins de lignes ({lignes_min}) que de groupes demandés ({int(params.get('k', 3))}) : "
                            "choisissez moins de groupes.")


def _arret_anticipe_possible(tache: str, y, lignes_min: int, classe_min: int) -> bool:
    """La part de validation du réseau de neurones est-elle assez grande, dans le plus petit ensemble d'entraînement ?

    Il lui faut au moins 30 lignes : sur une douzaine, le score ne bouge que par à-coups et le réseau s'arrête bien
    trop tôt (Iris : 14 époques au lieu de 300, exactitude 0,64 au lieu de 0,96). En classification, chaque classe
    doit aussi être des deux côtés du découpage. Sinon (petits jeux), le réseau apprend jusqu'à ce qu'il ne
    progresse plus, dans la limite du nombre d'époques maximum.
    """
    validation = ceil(PART_VALIDATION_MLP * lignes_min)
    if validation < VALIDATION_MIN_MLP:
        return False
    if tache != CLASSIFICATION:
        return True
    classes = y.nunique()
    return classe_min >= 2 and validation >= classes and lignes_min - validation >= classes


def _ajuster(modele, algo_cle: str, X, y=None) -> bool:
    """Entraîne le modèle ; renvoie True s'il s'est arrêté avant d'avoir fini d'apprendre (limite d'itérations)."""
    with warnings.catch_warnings(record=True) as alertes:
        warnings.simplefilter("always", ConvergenceWarning)
        modele.fit(X, y)
    return algo_cle in ITERATIVES and any(issubclass(a.category, ConvergenceWarning) for a in alertes)


def choisir_nombre_groupes(X: pd.DataFrame, params: dict, standardiser: bool = True, graine: int = 42,
                           k_max: int = K_MAX_AUTO) -> dict:
    """Nombre de groupes de K-means choisi automatiquement : on essaie k = 2 à 10 et on garde celui dont la
    silhouette est la plus élevée. Renvoie le choix (``evaluation.choisir_k``) et le tableau des essais."""
    Xs = StandardScaler().fit_transform(X) if standardiser else X.to_numpy()
    inertie_un_groupe = float(((Xs - Xs.mean(axis=0)) ** 2).sum())  # un seul groupe : dispersion totale
    fabrique = lambda n: creer_estimateur("kmeans", CLUSTERING, {**params, "k": n}, graine)
    tableau = evaluation.methode_coude(fabrique, Xs, k_max)
    if tableau.empty:
        raise ErreurDonnees("Il faut au moins 3 lignes pour choisir le nombre de groupes.")
    return {**evaluation.choisir_k(tableau, inertie_un_groupe), "tableau": tableau}


# ------------------------------------------------- choix automatique des variables
TOUTES, CORRELATION, PAS_A_PAS, INFORMATION = "toutes", "correlation", "pas_a_pas", "information"
# Règle par méthode ; les autres (régressions linéaire multiple, polynomiale et logistique, naïf bayésien, KNN)
# font une sélection pas à pas, assez rapide pour elles.
REGLE_SELECTION = {"reg_lin_simple": CORRELATION, "arbre_decision": TOUTES, "foret_aleatoire": TOUTES,
                   "svm": INFORMATION, "reseau_neurones": INFORMATION}
SELECTION_LIGNES_MAX = 2_000     # au-delà, la sélection se fait sur un échantillon du jeu d'entraînement
SELECTION_VARIABLES_MAX = 15     # pas à pas : au-delà, on ne garde d'abord que les 15 plus informatives
SELECTION_GAIN_MIN = 0.002       # pas à pas : une variable doit faire gagner au moins 0,2 point
SELECTION_PART_INFORMATION = 0.1  # information : une variable doit apporter au moins 10 % de la meilleure


def _echantillon(X: pd.DataFrame, y: pd.Series, tache: str, graine: int):
    if len(X) <= SELECTION_LIGNES_MAX:
        return X, y
    try:
        X, _, y, _ = train_test_split(X, y, train_size=SELECTION_LIGNES_MAX, random_state=graine,
                                      stratify=y if tache == CLASSIFICATION else None)
    except ValueError:  # une classe trop rare pour être stratifiée
        X, _, y, _ = train_test_split(X, y, train_size=SELECTION_LIGNES_MAX, random_state=graine)
    return X, y


def information_mutuelle(X: pd.DataFrame, y: pd.Series, tache: str, graine: int = 42) -> pd.Series:
    """Information que chaque variable apporte sur la cible (0 = aucune), de la plus forte à la plus faible."""
    mesure = mutual_info_classif if tache == CLASSIFICATION else mutual_info_regression
    return pd.Series(mesure(X, y, random_state=graine), index=X.columns).sort_values(ascending=False, kind="stable")


def _pas_a_pas(algo_cle, tache, X, y, params, standardiser, graine, maximum) -> tuple[list, float]:
    """Sélection en avant : on part de zéro et on ajoute à chaque étape la variable qui améliore le plus le
    score moyen d'une validation croisée à 3 plis ; on s'arrête quand aucune ne fait gagner 0,2 point."""
    plis = evaluation.plis_effectifs(y, tache, 3)
    decoupage = (StratifiedKFold if tache == CLASSIFICATION else KFold)(plis, shuffle=True, random_state=graine)
    score = "accuracy" if tache == CLASSIFICATION else "r2"
    estimateur = creer_estimateur(algo_cle, tache, params, graine)
    if standardiser:
        estimateur = Pipeline([("standardisation", StandardScaler()), ("modele", estimateur)])

    def evaluer(colonnes):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence, score indéfini sur un pli...
            scores = cross_val_score(clone(estimateur), X[colonnes], y, cv=decoupage, scoring=score, error_score=np.nan)
        return -np.inf if np.isnan(scores).all() else float(np.nanmean(scores))

    retenues, meilleur = [], -np.inf
    restantes = list(X.columns)
    while restantes and len(retenues) < maximum:
        essais = {v: evaluer(retenues + [v]) for v in restantes}
        variable = max(essais, key=essais.get)
        if retenues and essais[variable] < meilleur + SELECTION_GAIN_MIN:
            break
        retenues.append(variable)
        restantes.remove(variable)
        meilleur = essais[variable]
    return retenues, meilleur


def selectionner_variables(algo_cle, tache, X_train, y_train, params=None, standardiser=True, graine=42,
                           nom_cible: str | None = None) -> dict:
    """Variables gardées par une méthode, choisies sur le seul jeu d'entraînement.

    Règle selon la méthode :
    - régression linéaire simple : la variable la plus corrélée à la cible ;
    - arbre de décision, forêt aléatoire : toutes (ils choisissent eux-mêmes leurs variables à chaque division) ;
    - SVM, réseau de neurones (trop lents pour essayer les combinaisons) : celles qui apportent de l'information
      sur la cible, au moins 10 % de la meilleure (information mutuelle) ;
    - autres méthodes : sélection pas à pas (voir ``_pas_a_pas``), 10 variables au plus pour la polynomiale.
    Renvoie {"regle", "variables", "retirees", "explication"}.
    """
    params = params or parametres_par_defaut(CATALOGUE[algo_cle])
    candidates = list(X_train.columns)
    regle = REGLE_SELECTION.get(algo_cle, PAS_A_PAS)
    cible = nom_cible or "la variable à prédire"
    X, y = _echantillon(X_train, y_train, tache, graine)

    if len(candidates) == 1 and regle != TOUTES:
        retenues, explication = candidates, "Une seule variable était proposée : elle est gardée."
    elif regle == TOUTES:
        retenues = candidates
        explication = ("Cette méthode choisit elle-même, à chaque division, la variable la plus utile : elle reçoit "
                       "toutes les variables proposées.")
    elif regle == CORRELATION:
        correlations = X.corrwith(pd.Series(np.asarray(y, dtype=float), index=X.index)).abs().fillna(0)
        meilleure = correlations.idxmax()
        retenues = [meilleure]
        explication = (f"La régression linéaire simple n'utilise qu'une variable : « {meilleure} », la plus corrélée "
                       f"à « {cible} » sur les données d'entraînement (corrélation de {correlations[meilleure]:.2f}).")
    elif regle == INFORMATION:
        information = information_mutuelle(X, y, tache, graine)
        seuil = max(SELECTION_PART_INFORMATION * information.iloc[0], 1e-3)
        retenues = [v for v in information.index if information[v] >= seuil] or [information.index[0]]
        explication = (f"Sont gardées les variables qui apportent de l'information sur « {cible} » ; celles qui en "
                       "apportent moins de 10 % de la plus informative sont retirées. (Cette méthode est trop lente "
                       "pour essayer les combinaisons de variables une à une.)")
    else:
        if len(candidates) > SELECTION_VARIABLES_MAX:
            X = X[list(information_mutuelle(X, y, tache, graine).index[:SELECTION_VARIABLES_MAX])]
        maximum = POLYNOMIALE_VARIABLES_MAX if algo_cle == "reg_polynomiale" else len(candidates)
        retenues, score = _pas_a_pas(algo_cle, tache, X, y, params, standardiser, graine, maximum)
        nom_score = "exactitude" if tache == CLASSIFICATION else "R²"
        explication = ("Sélection pas à pas : en partant de zéro, on ajoute à chaque étape la variable qui améliore "
                       f"le plus le score ({nom_score} en validation croisée sur les données d'entraînement), et on "
                       "s'arrête quand plus aucune ne le fait gagner d'au moins 0,2 point"
                       + (f" (score atteint : {score:.2f})." if np.isfinite(score) else "."))
    retenues = [v for v in candidates if v in retenues] if regle != CORRELATION else retenues  # ordre d'origine
    return {"regle": regle, "variables": retenues, "retirees": [v for v in candidates if v not in retenues],
            "explication": explication}


def entrainer(df, tache, algo_cle, params, variables, cible=None, taille_test=0.2,
              graine=42, standardiser=True, plis_cv=0, nom_dataset="", selection_auto=False) -> dict:
    """Entraîne un modèle et renvoie un dictionnaire de résultats complet.

    ``selection_auto`` (prédiction) : la méthode garde, parmi ``variables``, celles qui lui sont utiles
    (voir ``selectionner_variables``), en ne regardant que le jeu d'entraînement.
    Les erreurs dues aux données ou aux réglages sont des ``ErreurDonnees``, au message lisible.
    """
    algo = CATALOGUE[algo_cle]
    if tache not in algo.taches:
        raise ErreurDonnees(f"{algo.nom} ne traite pas la tâche « {tache} ».")
    if algo_cle == "reg_lin_simple" and len(variables) != 1 and not (selection_auto and tache != CLUSTERING):
        raise ErreurDonnees("La régression linéaire simple utilise exactement une variable explicative.")
    X = preparer_X(df, variables)

    def envelopper(estimateur):
        return Pipeline([("standardisation", StandardScaler()), ("modele", estimateur)]) if standardiser else estimateur

    resultat = {
        "algo_cle": algo_cle, "algorithme": algo.nom, "tache": tache,
        "params": dict(params), "variables": list(variables), "cible": cible, "standardiser": standardiser,
        "dataset": nom_dataset, "graine": graine, "cv": None, "encodeur": None, "classes": None,
    }
    debut = time.perf_counter()

    if tache == CLUSTERING:
        if len(X) < 3:
            raise ErreurDonnees("Il faut au moins 3 lignes pour un clustering.")
        if algo_cle == "kmeans" and params.get("k") == K_AUTO:
            choix = choisir_nombre_groupes(X, params, standardiser, graine)
            params = {**params, "k": choix["k"]}
            resultat.update(params=dict(params), choix_k=choix)
        _verifier_reglages(algo, params, len(variables), len(X))
        modele = envelopper(creer_estimateur(algo_cle, tache, params, graine))
        etiquettes = modele.fit_predict(X)
        resultat.update(modele=modele, X=X, etiquettes=np.asarray(etiquettes), n_train=len(X), n_test=0,
                        duree=time.perf_counter() - debut, non_converge=False)
        Xs = modele.named_steps["standardisation"].transform(X) if standardiser else X.to_numpy()
        resultat["X_modele"] = Xs
        resultat["metriques"] = evaluation.metriques_clustering(Xs, etiquettes, modele_final(resultat))
        return resultat

    y, encodeur = preparer_y(df, tache, cible, variables)
    stratifier = None
    if encodeur is not None:
        resultat.update(encodeur=encodeur, classes=[str(c) for c in encodeur.classes_])
        stratifier = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=taille_test, random_state=graine, stratify=stratifier)
    except ValueError:  # jeu de test trop petit pour contenir chaque classe
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=taille_test, random_state=graine)
    if selection_auto:
        # Choix fait sur le seul jeu d'entraînement : le jeu de test reste inconnu du modèle.
        choix = selectionner_variables(algo_cle, tache, X_train, y_train, params, standardiser, graine, cible)
        variables = choix["variables"]
        X, X_train, X_test = X[variables], X_train[variables], X_test[variables]
        resultat.update(variables=list(variables), selection=choix)

    # Plus petits ensembles sur lesquels le modèle sera entraîné : le jeu d'entraînement et, avec la
    # validation croisée, chaque part d'entraînement (une part de test compte au plus ⌈n / plis⌉ lignes).
    lignes_min = len(y_train)
    classe_min = int(y_train.value_counts().min()) if tache == CLASSIFICATION else 0
    plis = evaluation.plis_effectifs(y, tache, plis_cv) if plis_cv and plis_cv >= 2 else 0
    if plis:
        lignes_min = min(lignes_min, len(y) - ceil(len(y) / plis))
        if tache == CLASSIFICATION:
            classe_min = min(classe_min, min(n - ceil(n / plis) for n in y.value_counts()))
    _verifier_reglages(algo, params, len(variables), lignes_min)
    modele = envelopper(creer_estimateur(algo_cle, tache, params, graine, plis_calibration=classe_min,
                                         arret_anticipe=_arret_anticipe_possible(tache, y, lignes_min, classe_min)))

    non_converge = _ajuster(modele, algo_cle, X_train, y_train)
    y_pred = modele.predict(X_test)
    resultat.update(modele=modele, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                    y_pred=np.asarray(y_pred), y_pred_train=np.asarray(modele.predict(X_train)),
                    n_train=len(X_train), n_test=len(X_test), duree=time.perf_counter() - debut, non_converge=non_converge)

    if tache == CLASSIFICATION:
        proba = modele.predict_proba(X_test) if hasattr(modele, "predict_proba") else None
        if proba is not None and proba.shape[1] < len(encodeur.classes_):  # une classe absente de l'entraînement
            complet = np.zeros((len(proba), len(encodeur.classes_)))
            complet[:, modele.classes_] = proba
            proba = complet
        resultat["y_proba"] = proba
        resultat["metriques"] = evaluation.metriques_classification(y_test, y_pred, proba)
        resultat["metriques_train"] = evaluation.metriques_classification(y_train, resultat["y_pred_train"])
    else:
        resultat["metriques"] = evaluation.metriques_regression(y_test, y_pred)
        resultat["metriques_train"] = evaluation.metriques_regression(y_train, resultat["y_pred_train"])
    if plis:
        resultat["cv"] = evaluation.validation_croisee(modele, X, y, tache, plis, graine)
    return resultat


def predire(resultat: dict, X_nouveau: pd.DataFrame) -> np.ndarray:
    """Applique un modèle entraîné à de nouvelles lignes (classes d'origine restituées)."""
    y = resultat["modele"].predict(X_nouveau[resultat["variables"]].astype(float))
    if resultat.get("encodeur") is not None:
        y = resultat["encodeur"].inverse_transform(np.asarray(y).astype(int))
    return y


def trouver_meilleur(df, tache, variables, cible, nom_dataset="", progression=None, selection_auto=False):
    """Entraîne chaque algorithme adapté avec ses réglages par défaut et les classe du meilleur au moins bon.

    Jusqu'à 5 000 lignes, le classement repose sur la moyenne d'une validation croisée à 5 plis (plus fiable
    qu'un seul découpage) ; au-delà, sur le score de test (plus rapide).
    Renvoie (liste de résultats triée, liste d'erreurs). ``progression(i, n, nom)`` est appelée avant chaque algorithme.
    """
    # Un problème de données arrête tout de suite, avec un seul message clair.
    preparer_X(df, variables)
    preparer_y(df, tache, cible, variables)
    algos = algorithmes_adaptes(tache, len(variables), len(df), selection_auto)
    plis = PLIS_RECHERCHE if len(df) <= LIGNES_MAX_VALIDATION_CROISEE else 0
    resultats, erreurs = [], []
    for i, algo in enumerate(algos):
        if progression:
            progression(i, len(algos), algo.nom)
        try:
            resultats.append(entrainer(df, tache, algo.cle, parametres_par_defaut(algo), variables, cible, 0.2, 42,
                                       algo.standardiser, plis, nom_dataset, selection_auto))
        except Exception as erreur:
            erreurs.append(f"{algo.nom} : {texte_erreur(erreur, ERREUR_ENTRAINEMENT)}")
    resultats.sort(key=score_de_classement, reverse=True)
    return resultats, erreurs


def score_de_classement(r: dict) -> float:
    """Score principal : moyenne de la validation croisée si elle a été faite, sinon score de test.
    Un score impossible à calculer est classé en dernier."""
    metrique = evaluation.METRIQUE_PRINCIPALE[r["tache"]][0]
    score = r["cv"]["moyennes"][metrique] if r.get("cv") else r["metriques"][metrique]
    return -np.inf if pd.isna(score) else score
