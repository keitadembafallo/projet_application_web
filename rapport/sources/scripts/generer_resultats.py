"""Expériences du rapport : préparation automatique et recherche du meilleur modèle sur les 6 jeux d'exemple.

Produit, dans rapport/sources :
  - tableaux/*.tex : tableaux LaTeX (booktabs) inclus par rapport.tex ;
  - figures/*.pdf  : figures vectorielles (matplotlib) ;
  - resultats.json : chiffres bruts.

Lancement, depuis la racine du projet :  python rapport/sources/scripts/generer_resultats.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.decomposition import PCA

RACINE = Path(__file__).resolve().parents[3]
SOURCES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from mlapp import donnees, evaluation, interpretation, modeles  # noqa: E402
from mlapp import pretraitement as pt  # noqa: E402
from mlapp import types_variables as tv  # noqa: E402

warnings.filterwarnings("ignore")
FIG, TAB = SOURCES / "figures", SOURCES / "tableaux"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Palette sobre, cohérente avec la couleur principale de l'application (#2563eb).
BLEU, ORANGE, GRIS, VERT, ROUGE = "#2563eb", "#ea580c", "#6b7280", "#16a34a", "#dc2626"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

COURTS = {"Iris (classification, propre)": "Iris", "Wine (classification / clustering, propre)": "Wine",
          "Diabetes (régression, propre)": "Diabetes", "California Housing (régression, propre)": "California",
          "Iris perturbé (à nettoyer)": "Iris perturbé", "Titanic (à nettoyer)": "Titanic"}
ABREGES = {"Régression linéaire simple": "Rég. lin. simple", "Régression linéaire multiple": "Rég. lin. multiple",
           "Régression polynomiale": "Rég. polynomiale", "Régression logistique": "Rég. logistique",
           "Arbre de décision": "Arbre de décision", "Naïf bayésien (gaussien)": "Naïf bayésien",
           "Support Vector Machine (SVM)": "SVM", "Random Forest": "Random Forest",
           "K plus proches voisins (KNN)": "KNN", "Réseau de neurones (MLP)": "Réseau de neurones"}


def tex(texte) -> str:
    """Échappe le texte pour LaTeX."""
    texte = str(texte)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        texte = texte.replace(a, b)
    return texte.replace("\\textbackslash\\{\\}", r"\textbackslash{}")


def virgule(x, d=3) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", "{,}")


def preparer(nom: str):
    """Charge un jeu d'exemple et applique la préparation automatique (« Préparer mes données »)."""
    infos = donnees.EXEMPLES[nom]
    df = donnees.charger_exemple(nom)
    types = tv.detecter_types(df)
    cible = infos["cible"]
    recos = pt.diagnostiquer(df, types, cible)
    choisies = [r for r in recos if r.cochee_par_defaut]
    if choisies:
        prepare, messages = pt.appliquer_recommandations(df, types, choisies)
    else:
        prepare, messages = df, []
    types_prep = tv.detecter_types(prepare)
    types_prep[cible] = types[cible]
    return df, types, prepare, types_prep, recos, choisies, messages


def main() -> None:
    debut_total = time.perf_counter()
    bilan, classements, details = {}, {}, {}

    for nom in donnees.EXEMPLES:
        court = COURTS[nom]
        infos = donnees.EXEMPLES[nom]
        brut, types, df, types_prep, recos, choisies, messages = preparer(nom)
        cible, tache = infos["cible"], modeles.tache_pour_type(types[infos["cible"]])
        codes = pd.Series([r.code for r in choisies]).value_counts().to_dict()
        bilan[court] = {"lignes_avant": len(brut), "colonnes_avant": brut.shape[1],
                        "manquantes_avant": int(brut.isna().sum().sum()), "doublons_avant": int(brut.duplicated().sum()),
                        "lignes_apres": len(df), "colonnes_apres": df.shape[1], "corrections": len(messages),
                        "codes": codes, "tache": tache, "cible": cible,
                        "messages": messages, "recommandations": [r.message for r in recos]}
        variables = [c for c in df.columns if c != cible and (tv.est_numerique(df[c]) or df[c].dtype == bool)
                     and types_prep.get(c) != tv.IDENTIFIANT]
        t0 = time.perf_counter()
        classement, erreurs = modeles.trouver_meilleur(df, tache, variables, cible, court, selection_auto=True)
        print(f"{court}: {len(classement)} méthodes en {time.perf_counter() - t0:.1f} s ; erreurs : {erreurs}")
        principale = evaluation.METRIQUE_PRINCIPALE[tache][0]
        lignes = []
        for r in classement:
            cv = r.get("cv")
            lignes.append({
                "Algorithme": r["algorithme"],
                "cv_moyenne": cv["moyennes"][principale] if cv else None,
                "cv_ecart": cv["ecarts"][principale] if cv else None,
                "test": r["metriques"][principale],
                "train": r["metriques_train"][principale],
                "F1": r["metriques"].get("F1"), "AUC": r["metriques"].get("AUC"),
                "RMSE": r["metriques"].get("RMSE"), "MAE": r["metriques"].get("MAE"),
                "n_variables": len(r["variables"]), "duree": r["duree"],
                "niveau": interpretation.interpreter(r)["niveau"],
            })
        classements[court] = {"tache": tache, "principale": principale, "lignes": lignes,
                              "n_variables_proposees": len(variables), "cv": bool(classement and classement[0].get("cv"))}
        details[court] = {"classement": classement, "df": df, "brut": brut, "types": types, "cible": cible}

    # --------------------------------------------------------------- K-means sur Wine (sans la cible)
    wine = details["Wine"]["df"]
    var_wine = [c for c in wine.columns if c != "target"]
    km = modeles.entrainer(wine, modeles.CLUSTERING, "kmeans", {"k": modeles.K_AUTO, "iterations_max": 300,
                                                                  "n_initialisations": 10}, var_wine, None, nom_dataset="Wine")
    choix = km["choix_k"]
    ari = metrics.adjusted_rand_score(wine["target"], km["etiquettes"])

    # --------------------------------------------------------------- tableaux LaTeX
    ecrire_tableau_jeux(bilan)
    ecrire_tableau_preparation(bilan)
    for court, c in classements.items():
        ecrire_tableau_classement(court, c)
    ecrire_tableau_kmeans(choix, km, ari)

    # --------------------------------------------------------------- figures
    figure_heatmap(classements)
    figure_titanic_manquantes(details["Titanic"]["brut"])
    figure_titanic_exploration(details["Titanic"]["brut"])
    figure_resultats_classification(details["Titanic"]["classement"])
    figure_regression(details["California"]["classement"], "California")
    figure_kmeans(choix, km, wine)
    figure_importance(details["Titanic"]["classement"])
    figure_surapprentissage(classements)
    figure_durees(classements)

    sortie = {"bilan": bilan, "classements": classements,
              "kmeans_wine": {"k": choix["k"], "silhouette": choix["silhouette"], "k_coude": choix["k_coude"], "ari": ari,
                              "metriques": km["metriques"]},
              "duree_totale_s": time.perf_counter() - debut_total}
    (SOURCES / "resultats.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=2, default=float), "utf-8")
    print(f"Terminé en {sortie['duree_totale_s']:.0f} s")


# =================================================================== tableaux
def ecrire(nom: str, contenu: str) -> None:
    (TAB / f"{nom}.tex").write_text(contenu, "utf-8")


def ecrire_tableau_jeux(bilan):
    lignes = []
    for court, b in bilan.items():
        lignes.append(f"{court} & {b['tache']} & \\texttt{{{tex(b['cible'])}}} & {b['lignes_avant']:,} & {b['colonnes_avant']} "
                      f"& {b['manquantes_avant']} & {b['doublons_avant']} \\\\".replace(",", "\\,"))
    ecrire("jeux_donnees", "\n".join(lignes))


def ecrire_tableau_preparation(bilan):
    noms = {"identifiant": "id.", "constante": "const.", "trop_manquantes": "trop manq.", "modalites": "modal.",
            "fuite": "fuite", "redondance": "redond.", "cible_manquante": "cible", "doublons": "doublons",
            "manquantes": "manq.", "extremes": "extrêmes", "encodage": "encodage"}
    lignes = []
    for court, b in bilan.items():
        codes = ", ".join(f"{noms.get(k, k)}~({v})" for k, v in b["codes"].items()) or "aucune"
        lignes.append(f"{court} & {b['lignes_avant']:,} $\\times$ {b['colonnes_avant']} & {b['lignes_apres']:,} $\\times$ "
                      f"{b['colonnes_apres']} & {b['corrections']} & {codes} \\\\".replace(",", "\\,").replace("\\,~", ",~").replace(")\\, ", "), "))
    ecrire("preparation", "\n".join(lignes))


def ecrire_tableau_classement(court, c):
    classif = c["tache"] == modeles.CLASSIFICATION
    lignes = []
    for i, l in enumerate(c["lignes"]):
        nom = ABREGES.get(l["Algorithme"], l["Algorithme"])
        if i == 0:
            nom = f"\\textbf{{{nom}}}"
        cv = f"{virgule(l['cv_moyenne'])} $\\pm$ {virgule(l['cv_ecart'])}" if l["cv_moyenne"] is not None else "--"
        extra = f"{virgule(l['F1'])} & {virgule(l['AUC'])}" if classif else f"{virgule(l['RMSE'], 2)} & {virgule(l['MAE'], 2)}"
        lignes.append(f"{i + 1} & {nom} & {cv} & {virgule(l['test'])} & {virgule(l['train'])} & {extra} & "
                      f"{l['n_variables']} & {virgule(l['duree'], 2)} \\\\")
    ecrire(f"classement_{court.lower().replace(' ', '_').replace('é', 'e')}", "\n".join(lignes))


def ecrire_tableau_kmeans(choix, km, ari):
    t = choix["tableau"]
    lignes = [f"{int(r.k)} & {virgule(r.Inertie, 1)} & {virgule(r.Silhouette)}"
              + (" & $\\leftarrow$ retenu" if int(r.k) == choix["k"] else (" & coude" if int(r.k) == choix["k_coude"] else " & "))
              + " \\\\" for r in t.itertuples()]
    ecrire("kmeans_wine", "\n".join(lignes))
    m = km["metriques"]
    ecrire("kmeans_wine_metriques", f"{choix['k']} & {virgule(m['Silhouette'])} & {virgule(m['Davies-Bouldin'])} & "
                                    f"{virgule(m['Calinski-Harabasz'], 1)} & {virgule(ari)} \\\\")


# =================================================================== figures
def figure_heatmap(classements):
    ordre = list(ABREGES.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [4, 2]})
    for ax, tache, titre in [(axes[0], modeles.CLASSIFICATION, "Classification : exactitude"),
                             (axes[1], modeles.REGRESSION, "Régression : R²")]:
        jeux = [k for k, c in classements.items() if c["tache"] == tache]
        algos = [a for a in ordre if any(ABREGES.get(l["Algorithme"]) == a for k in jeux for l in classements[k]["lignes"])]
        M = np.full((len(algos), len(jeux)), np.nan)
        for j, k in enumerate(jeux):
            for l in classements[k]["lignes"]:
                a = ABREGES.get(l["Algorithme"])
                if a in algos:
                    M[algos.index(a), j] = l["cv_moyenne"] if l["cv_moyenne"] is not None else l["test"]
        bas = 0.5 if tache == modeles.CLASSIFICATION else 0.0
        im = ax.imshow(np.clip(M, bas, 1), cmap="Blues", vmin=bas, vmax=1, aspect="auto")
        ax.set_xticks(range(len(jeux)), jeux, rotation=20, ha="right")
        ax.set_yticks(range(len(algos)), algos if ax is axes[0] else algos)
        ax.grid(False)
        for i in range(len(algos)):
            for j in range(len(jeux)):
                v = M[i, j]
                txt = "—" if np.isnan(v) else f"{v:.2f}".replace(".", ",")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                        color="white" if not np.isnan(v) and v > bas + 0.7 * (1 - bas) else "black")
        ax.set_title(titre)
    fig.tight_layout()
    fig.savefig(FIG / "heatmap_scores.pdf")
    plt.close(fig)


def figure_titanic_manquantes(brut):
    taux = (brut.isna().mean() * 100).sort_values()
    taux = taux[taux > 0]
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    barres = ax.barh(taux.index, taux.values, color=ORANGE)
    ax.axvline(50, color=GRIS, ls="--", lw=1)
    ax.text(50.5, -0.45, "seuil de retrait (50 %)", color=GRIS, fontsize=7.5, va="bottom")
    ax.bar_label(barres, labels=[f"{v:.1f} %".replace(".", ",") for v in taux.values], padding=3, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Part de valeurs manquantes (%)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "titanic_manquantes.pdf")
    plt.close(fig)


def figure_titanic_exploration(brut):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    tab = pd.crosstab(brut["sex"], brut["survived"], normalize="index") * 100
    x = np.arange(len(tab))
    axes[0].bar(x - 0.2, tab[0], 0.4, color=GRIS, label="survived = 0")
    axes[0].bar(x + 0.2, tab[1], 0.4, color=BLEU, label="survived = 1")
    axes[0].set_xticks(x, tab.index)
    axes[0].set_ylabel("% des passagers")
    axes[0].set_title("Barres groupées : sex × survived")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="x", visible=False)
    age = brut["age"].dropna()
    axes[1].hist(age, bins=30, color=BLEU, alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1].set_xlabel("age")
    axes[1].set_ylabel("Nombre de lignes")
    axes[1].set_title("Histogramme : age")
    fig.tight_layout()
    fig.savefig(FIG / "titanic_exploration.pdf")
    plt.close(fig)


def _gagnant(classement, cle=None):
    if cle is None:
        return classement[0]
    return next(r for r in classement if r["algo_cle"] == cle)


def figure_resultats_classification(classement):
    r = _gagnant(classement)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    cm = evaluation.matrice_confusion(r)
    axes[0].imshow(cm.values, cmap="Blues")
    axes[0].grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(j, i, cm.values[i, j], ha="center", va="center",
                         color="white" if cm.values[i, j] > cm.values.max() / 2 else "black", fontsize=10)
    axes[0].set_xticks(range(len(cm)), cm.columns)
    axes[0].set_yticks(range(len(cm)), cm.index)
    axes[0].set_xlabel("Classe prédite")
    axes[0].set_ylabel("Vraie classe")
    axes[0].set_title(f"Matrice de confusion ({ABREGES.get(r['algorithme'], r['algorithme'])})")
    for cle, couleur in [(r["algo_cle"], BLEU), ("arbre_decision", ORANGE), ("naive_bayes", VERT)]:
        try:
            rr = _gagnant(classement, cle)
        except StopIteration:
            continue
        if rr.get("y_proba") is None:
            continue
        fpr, tpr, _ = metrics.roc_curve(rr["y_test"], rr["y_proba"][:, 1])
        auc = metrics.auc(fpr, tpr)
        axes[1].plot(fpr, tpr, color=couleur, lw=1.6,
                     label=f"{ABREGES.get(rr['algorithme'], rr['algorithme'])} (AUC = {auc:.2f})".replace(".", ",").replace("Rég,", "Rég."))
    axes[1].plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1, label="Hasard")
    axes[1].set_xlabel("Taux de faux positifs")
    axes[1].set_ylabel("Taux de vrais positifs")
    axes[1].set_title("Courbes ROC (jeu de test)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "titanic_confusion_roc.pdf")
    plt.close(fig)


def figure_regression(classement, nom):
    r = _gagnant(classement)
    y, p = np.asarray(r["y_test"]), np.asarray(r["y_pred"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    axes[0].scatter(y, p, s=4, alpha=0.35, color=BLEU, edgecolors="none")
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    axes[0].plot(lim, lim, color=ORANGE, lw=1.2, ls="--", label="Prédiction parfaite")
    axes[0].set_xlabel("Valeur réelle")
    axes[0].set_ylabel("Valeur prédite")
    axes[0].set_title(f"Réel et prédit ({ABREGES.get(r['algorithme'], r['algorithme'])})")
    axes[0].legend(fontsize=7)
    residus = y - p
    axes[1].hist(residus, bins=50, color=BLEU, alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].axvline(0, color=ORANGE, lw=1.2, ls="--")
    axes[1].set_xlabel("Résidu (réel − prédit)")
    axes[1].set_ylabel("Nombre de lignes")
    axes[1].set_title("Distribution des résidus")
    fig.tight_layout()
    fig.savefig(FIG / f"{nom.lower()}_regression.pdf")
    plt.close(fig)


def figure_kmeans(choix, km, wine):
    t = choix["tableau"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    ax = axes[0]
    ax.plot(t["k"], t["Inertie"], "o-", color=BLEU, ms=4, label="Inertie")
    ax.set_xlabel("Nombre de groupes k")
    ax.set_ylabel("Inertie", color=BLEU)
    ax2 = ax.twinx()
    ax2.plot(t["k"], t["Silhouette"], "s-", color=ORANGE, ms=4, label="Silhouette")
    ax2.set_ylabel("Silhouette", color=ORANGE)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.axvline(choix["k"], color=GRIS, ls="--", lw=1)
    ax.set_title(f"Choix automatique de k (retenu : {choix['k']})")
    X = km["X_modele"]
    acp = PCA(2).fit(X)
    pts = acp.transform(X)
    centres = acp.transform(modeles.modele_final(km).cluster_centers_)
    couleurs = [BLEU, ORANGE, VERT, ROUGE, GRIS, "#9333ea", "#0891b2", "#ca8a04", "#db2777", "#4b5563"]
    for g in np.unique(km["etiquettes"]):
        m = km["etiquettes"] == g
        axes[1].scatter(pts[m, 0], pts[m, 1], s=9, alpha=0.75, color=couleurs[g % 10], label=f"Groupe {g + 1}", edgecolors="none")
    axes[1].scatter(centres[:, 0], centres[:, 1], marker="X", s=80, color="black", label="Centres")
    v1, v2 = acp.explained_variance_ratio_ * 100
    axes[1].set_xlabel(f"Composante 1 ({v1:.1f} %)".replace(".", ","))
    axes[1].set_ylabel(f"Composante 2 ({v2:.1f} %)".replace(".", ","))
    axes[1].set_title("Groupes trouvés (projection ACP)")
    axes[1].legend(fontsize=7)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG / "wine_kmeans.pdf")
    plt.close(fig)


def figure_importance(classement):
    try:
        r = _gagnant(classement, "foret_aleatoire")
    except StopIteration:
        return
    imp = pd.Series(modeles.modele_final(r).feature_importances_, index=r["variables"]).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.barh(imp.index, imp.values, color=BLEU)
    ax.set_xlabel("Importance (diminution moyenne de l'impureté)")
    ax.set_title("Random Forest sur Titanic : 10 variables les plus importantes")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "titanic_importance.pdf")
    plt.close(fig)


def figure_surapprentissage(classements):
    c = classements["Titanic"]
    lignes = c["lignes"]
    noms = [ABREGES.get(l["Algorithme"], l["Algorithme"]) for l in lignes]
    x = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(7, 2.7))
    ax.bar(x - 0.2, [l["train"] for l in lignes], 0.4, color=GRIS, label="Entraînement")
    ax.bar(x + 0.2, [l["test"] for l in lignes], 0.4, color=BLEU, label="Test")
    ax.set_xticks(x, noms, rotation=25, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Exactitude")
    ax.set_title("Titanic : exactitude sur l'entraînement et sur le test")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "titanic_surapprentissage.pdf")
    plt.close(fig)


def figure_durees(classements):
    jeux = ["Iris", "Titanic", "Diabetes", "California"]
    ordre = list(ABREGES.values())
    fig, ax = plt.subplots(figsize=(7, 2.8))
    largeur = 0.2
    couleurs = [BLEU, ORANGE, VERT, GRIS]
    for j, k in enumerate(jeux):
        d = {ABREGES.get(l["Algorithme"]): l["duree"] for l in classements[k]["lignes"]}
        ax.bar(np.arange(len(ordre)) + (j - 1.5) * largeur, [d.get(a, np.nan) for a in ordre], largeur,
               color=couleurs[j], label=k)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ordre)), ordre, rotation=25, ha="right")
    ax.set_ylabel("Durée (s, échelle log.)")
    ax.set_title("Durée d'entraînement (sélection des variables et validation croisée comprises)")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "durees.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
