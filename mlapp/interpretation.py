"""Résultats d'un modèle expliqués en phrases simples, pour un public non spécialiste."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import types_variables as tv
from .pretraitement import meme_information

BON, MOYEN, FAIBLE = "bon", "moyen", "faible"

SEUIL_SUR_APPRENTISSAGE = 0.10  # écart entre score d'entraînement et score de test
SEUIL_DESEQUILIBRE = 0.10       # part de la classe la plus rare

# « Comment lire ce graphique », par titre d'onglet (voir graphiques.figures_resultat).
LECTURE = {
    "Courbe ajustée": "Chaque point est une ligne de vos données ; la courbe montre ce que prédit le modèle. "
                      "Plus les points sont proches de la courbe, meilleur est le modèle.",
    "Réel et prédit": "Chaque point compare la vraie valeur (horizontal) à la valeur prédite (vertical). "
                      "Un modèle parfait placerait tous les points sur la diagonale.",
    "Résidus": "Un résidu est l'erreur du modèle sur une ligne (vrai − prédit). Les points doivent former un nuage "
               "sans forme autour de zéro ; une courbe ou un entonnoir signale un lien que le modèle a manqué.",
    "Distribution des résidus": "Répartition des erreurs du modèle. Une cloche centrée sur zéro est bon signe : "
                                "le modèle ne se trompe pas plus dans un sens que dans l'autre.",
    "Matrice de confusion": "Chaque ligne est la vraie classe, chaque colonne la classe prédite. La diagonale compte "
                            "les bonnes réponses ; les autres cases montrent quelles classes le modèle confond.",
    "Courbe ROC": "Plus la courbe monte vite vers le coin en haut à gauche, mieux le modèle sépare les classes. "
                  "La diagonale correspond à des réponses au hasard.",
    "Groupes": "Chaque point est une ligne de vos données, colorée selon son groupe ; les croix marquent le centre "
               "de chaque groupe. Avec plus de deux variables, les données sont projetées sur un plan (ACP), "
               "ce qui peut rapprocher en apparence des groupes distincts.",
    "Variables": "Les variables en haut sont celles qui comptent le plus dans les prédictions du modèle.",
    "Apprentissage": "Montre l'erreur du modèle à chaque étape de l'apprentissage : la courbe doit descendre puis "
                     "se stabiliser.",
    "Validation croisée": "Le modèle est entraîné et testé plusieurs fois sur des parts différentes des données. "
                          "Des barres de hauteurs proches montrent un résultat stable.",
}


def pourcentage(x: float) -> str:
    return f"{round(100 * x)} %"


def nombre(x: float) -> str:
    """Nombre lisible en français : 52 300, 3,14, 0,0352."""
    if abs(x) >= 100:
        return f"{x:,.0f}".replace(",", " ")
    if abs(x) >= 1:
        return f"{x:.2f}".replace(".", ",")
    return f"{x:.3g}".replace(".", ",")


def _niveau(valeur: float, bon: float, faible: float) -> str:
    return BON if valeur >= bon else FAIBLE if valeur < faible else MOYEN


def interpreter(r: dict) -> dict:
    """Renvoie {"niveau": bon/moyen/faible, "phrases": [...], "alertes": [...]} pour un résultat de modeles.entrainer."""
    if r["tache"] == "Clustering":
        return _groupes(r)
    phrases, alertes = [], []
    test, train = r["metriques"], r.get("metriques_train", {})
    if r["tache"] == "Classification":
        principal = "Exactitude"
        y_train, y_test = pd.Series(np.asarray(r["y_train"])), pd.Series(np.asarray(r["y_test"]))
        frequente = y_train.mode().iloc[0]
        reference = float((y_test == frequente).mean())
        exactitude = test[principal]
        nom_classe = r["classes"][int(frequente)] if r.get("classes") else frequente
        phrases.append(f"Le modèle prédit correctement {pourcentage(exactitude)} des cas du jeu de test.")
        phrases.append(f"En prédisant toujours la classe la plus fréquente (« {nom_classe} »), on obtiendrait "
                       f"{pourcentage(reference)}.")
        niveau = _niveau(exactitude - reference, 0.15, 0.05)
        phrases.append({BON: "Le modèle fait nettement mieux que cette réponse au hasard.",
                        MOYEN: "Le modèle fait un peu mieux que cette réponse au hasard.",
                        FAIBLE: "Le modèle ne fait presque pas mieux que cette réponse au hasard."}[niveau])
        parts = pd.concat([y_train, y_test]).value_counts(normalize=True)
        if parts.min() < SEUIL_DESEQUILIBRE:
            rare = parts.idxmin()
            nom_rare = r["classes"][int(rare)] if r.get("classes") else rare
            alertes.append(f"La classe « {nom_rare} » ne représente que {pourcentage(parts.min())} des cas : le modèle "
                           "risque de la négliger. Regardez dans la matrice de confusion s'il la reconnaît.")
    else:
        principal = "R²"
        r2, cible = test[principal], r["cible"]
        if r2 > 0:
            phrases.append(f"Le modèle explique {pourcentage(r2)} des variations de « {cible} ».")
        else:
            phrases.append(f"Le modèle ne fait pas mieux que de prédire toujours la moyenne de « {cible} ».")
        phrases.append(f"En moyenne, il se trompe de {nombre(test['MAE'])} (dans l'unité de « {cible} »).")
        niveau = _niveau(r2, 0.7, 0.3)

    # Une forêt aléatoire retient toujours ses données d'entraînement : l'écart n'y signale rien d'anormal.
    if (r.get("algo_cle") != "foret_aleatoire" and principal in train
            and train[principal] - test[principal] > SEUIL_SUR_APPRENTISSAGE):
        alertes.append("Le modèle apprend par cœur : il réussit beaucoup mieux sur les données d'entraînement "
                       f"({pourcentage(train[principal])}) que sur de nouvelles données ({pourcentage(test[principal])}).")
    for variable in _variables_qui_recopient_la_cible(r):
        alertes.append(f"« {variable} » reproduit la variable à prédire : le résultat est faussé. "
                       "Retirez-la dans la page Préparation.")
    return {"niveau": niveau, "phrases": phrases, "alertes": alertes}


def _variables_qui_recopient_la_cible(r: dict) -> list[str]:
    """Variables qui, à elles seules, recopient la variable à prédire (fuite de données)."""
    if r.get("X_train") is None:
        return []
    X = pd.concat([r["X_train"], r["X_test"]])
    y = pd.concat([pd.Series(np.asarray(r["y_train"]), index=r["X_train"].index),
                   pd.Series(np.asarray(r["y_test"]), index=r["X_test"].index)])
    type_y = tv.NOMBRE if r["tache"] == "Régression" else tv.CATEGORIE
    return [v for v in r["variables"] if meme_information(X[v], y, tv.detecter_type(X[v]), type_y)]


def _groupes(r: dict) -> dict:
    tailles = pd.Series(r["etiquettes"]).value_counts().sort_index()
    silhouette = r["metriques"].get("Silhouette")
    if silhouette is None:
        niveau, phrases = FAIBLE, ["Un seul groupe a été trouvé : les données ne se séparent pas."]
    else:
        niveau = _niveau(silhouette, 0.5, 0.25)
        phrases = [{BON: "Les groupes sont nettement séparés.",
                    MOYEN: "Les groupes sont assez séparés, mais certains se chevauchent.",
                    FAIBLE: "Les groupes se chevauchent beaucoup : ils sont peut-être artificiels."}[niveau]
                   + f" (Silhouette : {nombre(silhouette)}. Cette note va de −1 à 1 ; plus elle est proche de 1, "
                     "plus chaque ligne ressemble à son groupe et diffère des autres.)"]
    total = int(tailles.sum())
    phrases.append(f"{len(tailles)} groupes : " + " ; ".join(
        f"groupe {groupe} : {n} lignes ({pourcentage(n / total)})" for groupe, n in tailles.items()) + ".")
    return {"niveau": niveau, "phrases": phrases, "alertes": []}
