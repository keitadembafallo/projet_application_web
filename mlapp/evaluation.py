"""Métriques et méthodes de validation des modèles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from . import types_variables as tv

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


def plis_effectifs(y, tache, plis) -> int:
    """Nombre de plis réellement utilisé : chaque part de test doit contenir chaque classe (classification),
    ou au moins 2 lignes (régression : le R² d'une seule ligne n'existe pas)."""
    if tache == "Classification":
        return max(2, min(plis, int(pd.Series(y).value_counts().min())))
    return max(2, min(plis, len(y) // 2))


def validation_croisee(modele, X, y, tache, plis=5, graine=42) -> dict:
    """Validation croisée k-fold : moyenne et écart-type de chaque métrique."""
    plis = plis_effectifs(y, tache, plis)
    if tache == "Classification":
        decoupage = StratifiedKFold(plis, shuffle=True, random_state=graine)
        scores = {"Exactitude": "accuracy", "F1": "f1_weighted"}
    else:
        decoupage = KFold(plis, shuffle=True, random_state=graine)
        scores = {"R²": "r2", "MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error"}
    # Un pli qui échoue arrête tout : sinon il donnerait un score « nan » sans explication.
    brut = cross_validate(clone(modele), X, y, cv=decoupage, scoring=scores, error_score="raise")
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


def k_du_coude(tableau: pd.DataFrame, inertie_un_groupe: float | None = None) -> int | None:
    """Nombre de groupes au « coude » de la courbe d'inertie : le point le plus éloigné de la droite qui joint
    le premier et le dernier point, les deux axes ramenés entre 0 et 1. ``inertie_un_groupe`` (dispersion totale
    des données) ajoute le point k = 1, d'où part la courbe. None s'il y a moins de 3 points."""
    k, inertie = tableau["k"].to_numpy(float), tableau["Inertie"].to_numpy(float)
    if inertie_un_groupe is not None:
        k, inertie = np.r_[1.0, k], np.r_[float(inertie_un_groupe), inertie]
    etendue = inertie.max() - inertie.min()
    if len(k) < 3 or not etendue:
        return None
    x, y = (k - k[0]) / (k[-1] - k[0]), (inertie - inertie.min()) / etendue
    # Distance à la droite qui va de (0, y[0]) à (1, y[-1]).
    distances = np.abs((y[-1] - y[0]) * x - y + y[0]) / np.hypot(y[-1] - y[0], 1)
    return int(k[int(np.argmax(distances))])


def choisir_k(tableau: pd.DataFrame, inertie_un_groupe: float | None = None) -> dict:
    """Nombre de groupes retenu : celui dont la silhouette est la plus élevée (les groupes les plus nets).
    Le coude de l'inertie est donné à titre de comparaison."""
    meilleure = tableau.loc[tableau["Silhouette"].idxmax()]
    return {"k": int(meilleure["k"]), "silhouette": float(meilleure["Silhouette"]),
            "k_coude": k_du_coude(tableau, inertie_un_groupe), "k_min": int(tableau["k"].min()), "k_max": int(tableau["k"].max())}


def tableau_comparatif(resultats: dict) -> pd.DataFrame:
    """Une ligne par modèle entraîné, avec ses métriques de test."""
    lignes = []
    for nom, r in resultats.items():
        ligne = {"Modèle": nom, "Tâche": r["tache"], "Algorithme": r["algorithme"],
                 "Jeu de données": r["dataset"], "Cible": r["cible"] or "—", "Variables": ", ".join(r["variables"])}
        ligne.update(r["metriques"])
        if r.get("cv"):
            for cle, valeur in r["cv"]["moyennes"].items():
                ligne[f"{cle} (CV)"] = valeur
        ligne["Durée (s)"] = round(r["duree"], 3)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def _format_pourcentage(x) -> str:
    return "—" if pd.isna(x) else f"{round(100 * x)} %"


def _format_decimal(x) -> str:
    return "—" if pd.isna(x) else f"{x:.2f}".replace(".", ",")


# Colonnes du tableau simple, par tâche : (métrique, mise en forme). La première est la métrique principale.
COLONNES_RESUME = {
    "Classification": [("Exactitude", _format_pourcentage), ("F1", _format_pourcentage), ("AUC", _format_pourcentage)],
    "Régression": [("R²", _format_pourcentage), ("MAE", _format_decimal), ("RMSE", _format_decimal)],
    "Clustering": [("Silhouette", _format_decimal), ("Groupes", lambda x: "—" if pd.isna(x) else str(int(x)))],
}


def _tous_avec_cv(resultats: dict) -> bool:
    return all(r.get("cv") for r in resultats.values())


def tableau_resume(resultats: dict) -> pd.DataFrame:
    """Tableau lisible de modèles d'une même tâche, trié du meilleur au moins bon (valeurs mises en forme).

    Colonnes : « Modèle », la métrique principale, 1 ou 2 autres métriques utiles, « Variables ».
    Si tous les modèles ont une validation croisée, chaque métrique qu'elle calcule est sa moyenne (voir
    ``phrase_resume``) ; les autres viennent du jeu de test et portent « (test) » dans leur nom (AUC).
    """
    colonnes = COLONNES_RESUME[next(iter(resultats.values()))["tache"]]
    avec_cv = _tous_avec_cv(resultats)
    noms, lignes = {}, []
    for metrique, _ in colonnes:
        dans_cv = avec_cv and all(metrique in r["cv"]["moyennes"] for r in resultats.values())
        noms[metrique] = (metrique if dans_cv or not avec_cv else f"{metrique} (test)", dans_cv)
    for nom, r in resultats.items():
        ligne = {"Modèle": nom}
        for metrique, (colonne, dans_cv) in noms.items():
            ligne[colonne] = r["cv"]["moyennes"][metrique] if dans_cv else r["metriques"].get(metrique)
        ligne["Variables"] = ", ".join(r["variables"])
        lignes.append(ligne)
    principale = noms[colonnes[0][0]][0]
    tableau = pd.DataFrame(lignes).sort_values(principale, ascending=False, na_position="last")
    tableau = tableau.dropna(axis=1, how="all")  # AUC absente de tous les modèles
    for metrique, mise_en_forme in colonnes:
        colonne = noms[metrique][0]
        if colonne in tableau:
            tableau[colonne] = tableau[colonne].map(mise_en_forme)
    return tableau.reset_index(drop=True)


def phrase_resume(resultats: dict) -> str | None:
    """Phrase au-dessus de ``tableau_resume`` quand ses scores viennent de la validation croisée."""
    if not _tous_avec_cv(resultats):
        return None
    plis = sorted({r["cv"]["plis"] for r in resultats.values()})
    essais = f"{plis[0]}" if len(plis) == 1 else f"{plis[0]} à {plis[-1]}"
    return f"Scores moyens sur {essais} essais (validation croisée)."


# ------------------------------------------------------- liens entre variables
def _est_nombre(serie: pd.Series, type_variable: str) -> bool:
    return type_variable == tv.NOMBRE and tv.est_numerique(serie)


def _eta(groupes: pd.Series, valeurs: pd.Series) -> float:
    """Rapport de corrélation η : racine de la variance entre groupes divisée par la variance totale."""
    total = ((valeurs - valeurs.mean()) ** 2).sum()
    entre = ((valeurs.groupby(groupes.astype(str)).transform("mean") - valeurs.mean()) ** 2).sum()
    return float(np.sqrt(entre / total)) if total else 0.0


def _v_de_cramer(a: pd.Series, b: pd.Series) -> float:
    """V de Cramér : khi-deux du tableau croisé, ramené entre 0 et 1."""
    observe = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(dtype=float)
    if min(observe.shape) < 2:
        return 0.0
    n = observe.sum()
    attendu = observe.sum(axis=1, keepdims=True) @ observe.sum(axis=0, keepdims=True) / n
    khi2 = ((observe - attendu) ** 2 / attendu).sum()
    return float(np.sqrt(khi2 / (n * (min(observe.shape) - 1))))


def niveau_lien(force: float) -> str:
    return "fort" if force >= 0.5 else "modéré" if force >= 0.3 else "faible" if force >= 0.1 else "très faible"


def force_des_liens(df: pd.DataFrame, types: dict, cible: str) -> pd.DataFrame:
    """Force du lien (de 0 à 1) entre chaque variable et la cible, avec la mesure adaptée aux types.

    Nombre et nombre : |corrélation de Pearson|. Catégorie et nombre : rapport de corrélation η.
    Catégorie et catégorie : V de Cramér. Les lignes où l'une des deux valeurs manque sont ignorées.
    Renvoie les colonnes « Variable », « Force du lien » (2 décimales), « Niveau », de la plus forte à la plus faible.
    """
    def type_de(c):
        return types.get(c) or tv.detecter_type(df[c])

    lignes = []
    for c in df.columns:
        if c == cible or type_de(c) == tv.IDENTIFIANT:
            continue
        paire = df[[c, cible]].dropna()
        x, y = paire[c], paire[cible]
        x_nombre, y_nombre = _est_nombre(x, type_de(c)), _est_nombre(y, type_de(cible))
        if len(paire) < 2:
            force = 0.0
        elif x_nombre and y_nombre:
            force = abs(x.corr(y)) if x.std() and y.std() else 0.0
        elif x_nombre or y_nombre:
            force = _eta(y, x) if x_nombre else _eta(x, y)
        else:
            force = _v_de_cramer(x, y)
        lignes.append({"Variable": c, "Force du lien": float(force)})
    tableau = pd.DataFrame(lignes, columns=["Variable", "Force du lien"])
    tableau = tableau.sort_values("Force du lien", ascending=False, kind="stable").reset_index(drop=True)
    tableau["Force du lien"] = tableau["Force du lien"].round(2)
    tableau["Niveau"] = tableau["Force du lien"].map(niveau_lien)
    return tableau


def donnees_correlation(df: pd.DataFrame, types: dict, cible: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Colonnes de la matrice de corrélation, et catégories laissées de côté.

    Gardées : les nombres ; les catégories à 2 valeurs, en 0/1 (renommées « sex (male = 1) » sauf si elles
    valent déjà 0 et 1) ; les catégories ordonnées, en codes 0, 1, 2… dans l'ordre.
    Laissées de côté : les catégories sans ordre à plus de 2 valeurs (un seul nombre ne peut pas les résumer).
    Les identifiants sont exclus. La variable à prédire ``cible`` n'est jamais citée parmi les laissées de côté.
    """
    colonnes, exclues = {}, []
    for c in df.columns:
        serie, type_variable = df[c], types.get(c) or tv.detecter_type(df[c])
        valeurs = serie.dropna().unique()
        if _est_nombre(serie, type_variable):
            colonnes[c] = serie.astype(float)
        elif type_variable == tv.CATEGORIE_ORDONNEE:
            ordre = sorted(valeurs, key=float) if tv.est_numerique(serie) else sorted(valeurs, key=str)
            colonnes[c] = serie.map({v: i for i, v in enumerate(ordre)}).astype(float)
        elif type_variable == tv.CATEGORIE and len(valeurs) == 2:
            zero, un = sorted(valeurs, key=str)
            nom = c if set(valeurs) <= {0, 1} else f"{c} ({un} = 1)"  # vrai/faux et 0/1 se lisent déjà ainsi
            colonnes[nom] = serie.map({zero: 0.0, un: 1.0})
        elif type_variable == tv.CATEGORIE and len(valeurs) > 2 and c != cible:
            exclues.append(c)
    return pd.DataFrame(colonnes, index=df.index), exclues
