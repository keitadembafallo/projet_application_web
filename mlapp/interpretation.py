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
    "Nombre de groupes": "Pour chaque nombre de groupes essayé : l'inertie (en bleu, la dispersion à l'intérieur des "
                         "groupes, qui baisse toujours quand on ajoute des groupes) et la silhouette (en orange, la "
                         "netteté des groupes). Le nombre retenu, en pointillés, est celui où la silhouette est la plus "
                         "haute ; le « coude » est l'endroit où l'inertie cesse de baisser nettement.",
    "Variables": "Les variables en haut sont celles qui comptent le plus dans les prédictions du modèle.",
    "Apprentissage": "Montre l'erreur du modèle à chaque étape de l'apprentissage : la courbe doit descendre puis "
                     "se stabiliser.",
    # Page Exploration
    "Histogramme": "Chaque barre compte les lignes dont la valeur tombe dans un intervalle. Les barres les plus "
                   "hautes montrent les valeurs les plus fréquentes ; des barres isolées loin des autres signalent "
                   "des valeurs extrêmes.",
    "Barres": "Chaque barre compte les lignes d'une catégorie ; le pourcentage est sa part du total.",
    "Nuage de points": "Chaque point est une ligne de vos données. Si les points forment une ligne qui monte ou "
                       "descend, les deux variables sont liées.",
    "Moyenne par catégorie": "Chaque barre donne la moyenne de la variable numérique pour une catégorie. Des barres "
                             "de hauteurs différentes montrent que la catégorie compte.",
    "Barres groupées": "Pour chaque catégorie en abscisse, une barre par catégorie de la seconde variable. "
                       "Des proportions qui changent d'un groupe à l'autre montrent un lien entre les deux.",
    "Validation croisée": "Le modèle est entraîné et testé plusieurs fois sur des parts différentes des données. "
                          "Des barres de hauteurs proches montrent un résultat stable.",
}


def pourcentage(x: float) -> str:
    return f"{round(100 * x)} %"


def nombre(x: float) -> str:
    """Nombre lisible en français : 52 300, 3,14, 80, 0,0352."""
    if abs(x) >= 100:
        return f"{x:,.0f}".replace(",", " ")
    if abs(x) >= 1:
        return f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")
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
        # Gain relatif : part du chemin parcourue entre la réponse « toujours la plus fréquente » et un modèle
        # parfait. Avec 95 % / 5 %, un modèle parfait ne gagne que 5 points, mais tout le chemin possible.
        gain = (exactitude - reference) / (1 - reference) if reference < 1 else 0.0
        niveau = _niveau(gain, 0.5, 0.15)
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
    if r.get("non_converge"):
        alertes.append("La méthode s'est arrêtée avant d'avoir fini d'apprendre : le résultat pourrait encore "
                       "s'améliorer. Augmentez le nombre d'itérations (ou d'époques) dans les options avancées.")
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


def phrase_nombre_groupes(choix: dict) -> str:
    """Explique le nombre de groupes retenu automatiquement (voir modeles.choisir_nombre_groupes)."""
    k, coude = choix["k"], choix.get("k_coude")
    phrase = (f"**{k} groupes retenus automatiquement.** Parmi {choix['k_min']} à {choix['k_max']} groupes essayés, "
              f"c'est avec {k} que les groupes sont les plus nets (silhouette la plus élevée : {nombre(choix['silhouette'])}).")
    if coude == k:
        phrase += " La méthode du coude indique aussi ce nombre."
    elif coude is not None:
        phrase += (f" La méthode du coude indiquerait plutôt {coude} groupes : vous pouvez essayer ce nombre "
                   "en choisissant vous-même le nombre de groupes.")
    return phrase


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
    choix = r.get("choix_k")
    if choix:
        phrases.insert(0, phrase_nombre_groupes(choix))
    total = int(tailles.sum())
    phrases.append(f"{len(tailles)} groupes : " + " ; ".join(
        f"groupe {groupe} : {n} lignes ({pourcentage(n / total)})" for groupe, n in tailles.items()) + ".")
    return {"niveau": niveau, "phrases": phrases, "alertes": []}


# ---------------------------------------------------------------- exploration
def lire_exploration(df: pd.DataFrame, colonnes: list, types: dict) -> str:
    """Phrase de lecture sous le graphique d'exploration d'une ou deux variables."""
    nombres = [c for c in colonnes if (types.get(c) or tv.detecter_type(df[c])) == tv.NOMBRE]
    categories = [c for c in colonnes if c not in nombres]
    donnees = df[colonnes].dropna()
    if donnees.empty:
        return "Aucune ligne n'a de valeur pour ces variables."
    if len(colonnes) == 1 and nombres:
        v = donnees[colonnes[0]]
        phrase = (f"« {colonnes[0]} » va de {nombre(v.min())} à {nombre(v.max())} ; "
                  f"la moitié des valeurs sont sous {nombre(v.median())}.")
    elif len(colonnes) == 1:
        parts = donnees[colonnes[0]].astype(str).value_counts(normalize=True)
        phrase = (f"{pourcentage(parts.iloc[0])} des lignes sont dans la catégorie « {parts.index[0]} », "
                  f"la plus fréquente des {len(parts)} catégories de « {colonnes[0]} ».") if len(parts) > 1             else f"Toutes les lignes ont la même valeur : « {parts.index[0]} »."
    elif len(nombres) == 2:
        phrase = _lien(donnees, *colonnes)
    elif len(categories) == 2:
        phrase = _parts_par_groupe(donnees, *colonnes)
    else:
        groupe, valeur = categories[0], nombres[0]
        moyennes = donnees.groupby(donnees[groupe].astype(str))[valeur].mean().sort_values()
        if len(moyennes) == 1:
            phrase = (f"Toutes les lignes ont « {groupe} » = « {moyennes.index[0]} » : « {valeur} » y vaut "
                      f"{nombre(moyennes.iloc[0])} en moyenne.")
        else:
            phrase = (f"« {valeur} » est le plus élevé quand « {groupe} » vaut « {moyennes.index[-1]} » "
                      f"(moyenne {nombre(moyennes.iloc[-1])}) et le plus bas quand il vaut « {moyennes.index[0]} » "
                      f"(moyenne {nombre(moyennes.iloc[0])}).")
    manquantes = len(df) - len(donnees)
    if manquantes:
        phrase += f" {manquantes} ligne(s) avec une valeur manquante ne sont pas représentées."
    return phrase


def _lien(donnees: pd.DataFrame, x: str, y: str) -> str:
    """Sens et force du lien entre deux nombres, d'après la corrélation."""
    r = donnees[x].corr(donnees[y])
    if pd.isna(r):
        return f"Impossible de mesurer le lien : « {x} » ou « {y} » ne varie pas."
    valeur = f"corrélation : {r:.2f}".replace(".", ",")
    explication = " La corrélation va de −1 à 1 ; plus elle est loin de 0, plus les points suivent une ligne."
    if abs(r) < 0.3:
        return f"Pas de lien net entre « {x} » et « {y} » ({valeur})." + explication
    sens = "augmenter" if r > 0 else "diminuer"
    force = "fort" if abs(r) >= 0.7 else "modéré"
    return f"Quand « {x} » augmente, « {y} » a tendance à {sens} : lien {force} ({valeur})." + explication


def _parts_par_groupe(donnees: pd.DataFrame, a: str, b: str) -> str:
    """Comment la catégorie la plus fréquente de b varie selon les groupes de a."""
    a_texte, b_texte = donnees[a].astype(str), donnees[b].astype(str)
    frequente = b_texte.value_counts().index[0]
    if b_texte.nunique() == 1:
        return f"Toutes les lignes ont « {b} » = « {frequente} »."
    parts = pd.crosstab(a_texte, b_texte, normalize="index")[frequente].sort_values()
    if len(parts) == 1:
        return f"Toutes les lignes ont « {a} » = « {parts.index[0]} »."
    return (f"La part de « {b} » = « {frequente} » va de {pourcentage(parts.iloc[0])} (quand « {a} » vaut "
            f"« {parts.index[0]} ») à {pourcentage(parts.iloc[-1])} (quand « {a} » vaut « {parts.index[-1]} »).")


def enumerer(noms: list) -> str:
    """« a », « a » et « b », « a », « b » et « c »."""
    entre = [f"« {n} »" for n in noms]
    return entre[0] if len(entre) == 1 else ", ".join(entre[:-1]) + " et " + entre[-1]


def liste_courte(noms: list, maximum: int = 8) -> str:
    """« age, fare, sex_male » ; au-delà de ``maximum`` noms : les premiers puis « et N autres »."""
    if len(noms) <= maximum:
        return ", ".join(noms)
    reste = len(noms) - maximum
    return ", ".join(noms[:maximum]) + f" et {reste} autre" + ("s" if reste > 1 else "")


def hors_matrice(exclues: list, avec_cible: bool) -> str:
    """Phrase sous la matrice de corrélation pour les catégories qu'elle ne peut pas montrer."""
    pluriel = len(exclues) > 1
    debut = (f"{enumerer(exclues)} ne figure{'nt' if pluriel else ''} pas dans la matrice "
             f"({'catégories' if pluriel else 'catégorie'} à plus de deux valeurs, sans ordre) : ")
    if avec_cible:
        return debut + f"{'leur' if pluriel else 'son'} lien avec la variable à prédire est mesuré dans le tableau ci-dessus."
    return debut + f"choisissez une variable à prédire pour mesurer {'leur' if pluriel else 'son'} lien avec elle."
