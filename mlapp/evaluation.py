"""Métriques et méthodes de validation des modèles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

# Métrique principale par tâche et sens d'optimisation (True = plus grand est meilleur).
METRIQUE_PRINCIPALE = {"Régression": ("R²", True), "Classification": ("Exactitude", True), "Clustering": ("Silhouette", True)}


def metriques_regression(y_vrai, y_pred) -> dict:
    eqm = metrics.mean_squared_error(y_vrai, y_pred)
    return {
        "R²": metrics.r2_score(y_vrai, y_pred),
        "MAE": metrics.mean_absolute_error(y_vrai, y_pred),
        "MSE": eqm,
        "RMSE": float(np.sqrt(eqm)),
    }


def metriques_classification(y_vrai, y_pred, y_proba=None) -> dict:
    resultat = {
        "Exactitude": metrics.accuracy_score(y_vrai, y_pred),
        "Précision": metrics.precision_score(y_vrai, y_pred, average="weighted", zero_division=0),
        "Rappel": metrics.recall_score(y_vrai, y_pred, average="weighted", zero_division=0),
        "F1": metrics.f1_score(y_vrai, y_pred, average="weighted", zero_division=0),
    }
    if y_proba is not None:
        try:
            if y_proba.shape[1] == 2:
                resultat["AUC"] = metrics.roc_auc_score(y_vrai, y_proba[:, 1])
            else:
                resultat["AUC"] = metrics.roc_auc_score(y_vrai, y_proba, multi_class="ovr", average="weighted",
                                                        labels=np.arange(y_proba.shape[1]))
        except ValueError:  # une classe absente du jeu de test
            pass
    return resultat


def metriques_clustering(X, etiquettes, modele=None) -> dict:
    resultat = {"Groupes": int(len(np.unique(etiquettes)))}
    if hasattr(modele, "inertia_"):
        resultat["Inertie"] = float(modele.inertia_)
    if 1 < resultat["Groupes"] < len(X):
        echantillon = min(len(X), 5000)  # la silhouette est quadratique en nombre de lignes
        resultat["Silhouette"] = metrics.silhouette_score(X, etiquettes, sample_size=echantillon, random_state=0)
        resultat["Davies-Bouldin"] = metrics.davies_bouldin_score(X, etiquettes)
        resultat["Calinski-Harabasz"] = metrics.calinski_harabasz_score(X, etiquettes)
    return resultat


def validation_croisee(modele, X, y, tache, plis=5, graine=42) -> dict:
    """Validation croisée k-fold : moyenne et écart-type de chaque métrique."""
    if tache == "Classification":
        plis = max(2, min(plis, int(pd.Series(y).value_counts().min())))
        decoupage = StratifiedKFold(plis, shuffle=True, random_state=graine)
        scores = {"Exactitude": "accuracy", "F1": "f1_weighted"}
    else:
        decoupage = KFold(plis, shuffle=True, random_state=graine)
        scores = {"R²": "r2", "MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error"}
    brut = cross_validate(clone(modele), X, y, cv=decoupage, scoring=scores)
    details = {}
    for nom in scores:
        valeurs = brut[f"test_{nom}"]
        details[nom] = -valeurs if nom in ("MAE", "RMSE") else valeurs
    return {
        "plis": plis,
        "details": pd.DataFrame(details, index=[f"Pli {i + 1}" for i in range(plis)]),
        "moyennes": {nom: float(np.mean(v)) for nom, v in details.items()},
        "ecarts": {nom: float(np.std(v)) for nom, v in details.items()},
    }


def matrice_confusion(resultat: dict) -> pd.DataFrame:
    etiquettes = np.arange(len(resultat["classes"]))
    matrice = metrics.confusion_matrix(resultat["y_test"], resultat["y_pred"], labels=etiquettes)
    return pd.DataFrame(matrice, index=resultat["classes"], columns=resultat["classes"])


def rapport_classification(resultat: dict) -> pd.DataFrame:
    etiquettes = np.arange(len(resultat["classes"]))
    rapport = metrics.classification_report(resultat["y_test"], resultat["y_pred"], labels=etiquettes,
                                            target_names=resultat["classes"], output_dict=True, zero_division=0)
    tableau = pd.DataFrame(rapport).T.rename(columns={"precision": "Précision", "recall": "Rappel", "f1-score": "F1", "support": "Effectif"})
    return tableau.drop(index="accuracy", errors="ignore").rename(index={"macro avg": "Moyenne macro", "weighted avg": "Moyenne pondérée"})


def methode_coude(fabrique, X, k_max=10) -> pd.DataFrame:
    """Inertie et silhouette pour k = 2..k_max (aide au choix de k pour K-means)."""
    lignes = []
    for k in range(2, min(k_max, len(X) - 1) + 1):
        modele = fabrique(k).fit(X)
        echantillon = min(len(X), 3000)
        lignes.append({"k": k, "Inertie": float(modele.inertia_),
                       "Silhouette": metrics.silhouette_score(X, modele.labels_, sample_size=echantillon, random_state=0)})
    return pd.DataFrame(lignes)


def tableau_comparatif(resultats: dict) -> pd.DataFrame:
    """Une ligne par modèle entraîné, avec ses métriques de test."""
    lignes = []
    for nom, r in resultats.items():
        ligne = {"Modèle": nom, "Tâche": r["tache"], "Algorithme": r["algorithme"], "Implémentation": r["implementation"],
                 "Jeu de données": r["dataset"], "Cible": r["cible"] or "—", "Variables": len(r["variables"])}
        ligne.update(r["metriques"])
        if r.get("cv"):
            for cle, valeur in r["cv"]["moyennes"].items():
                ligne[f"{cle} (CV)"] = valeur
        ligne["Durée (s)"] = round(r["duree"], 3)
        lignes.append(ligne)
    return pd.DataFrame(lignes)
