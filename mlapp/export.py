"""Exportation des données, résultats, figures et modèles entraînés."""

from __future__ import annotations

import io
import json
import re
import threading
import unicodedata
import warnings
import zipfile
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from . import evaluation


def nom_fichier(texte: str) -> str:
    """Transforme un libellé en nom de fichier sûr (« Forêt à 2 ans » -> « foret_a_2_ans »)."""
    sans_accents = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", sans_accents).strip("_").lower() or "export"


def en_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # BOM : accents corrects dans Excel


def en_excel(feuilles: dict[str, pd.DataFrame]) -> bytes:
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as ecrivain:
        for nom, df in feuilles.items():
            df.to_excel(ecrivain, sheet_name=nom[:31], index=False)
    return tampon.getvalue()


def predictions(r: dict) -> pd.DataFrame:
    """Jeu de test avec valeur réelle et prédite (ou données avec leur groupe)."""
    if r["tache"] == "Clustering":
        return r["X"].assign(groupe=r["etiquettes"])
    tableau = r["X_test"].copy()
    reel, predit = np.asarray(r["y_test"]), np.asarray(r["y_pred"])
    if r.get("encodeur") is not None:
        reel, predit = r["encodeur"].inverse_transform(reel), r["encodeur"].inverse_transform(predit.astype(int))
    tableau[f"{r['cible']} (réel)"] = reel
    tableau[f"{r['cible']} (prédit)"] = predit
    if r["tache"] == "Régression":
        tableau["résidu"] = reel - predit
    else:
        tableau["correct"] = reel == predit
    return tableau


def fiche(nom: str, r: dict) -> dict:
    """Description sérialisable d'un modèle (sans les objets Python)."""
    return {
        "nom": nom, "algorithme": r["algorithme"], "tache": r["tache"],
        "jeu_de_donnees": r["dataset"], "cible": r["cible"], "variables": r["variables"], "classes": r.get("classes"),
        "variables_choisies_automatiquement": bool(r.get("selection")),
        "hyperparametres": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in r["params"].items()},
        "standardisation": r["standardiser"], "lignes_entrainement": r["n_train"], "lignes_test": r["n_test"],
        "metriques_test": {k: float(v) for k, v in r["metriques"].items()},
        "validation_croisee": r["cv"]["moyennes"] if r.get("cv") else None,
        "duree_secondes": round(r["duree"], 4),
    }


def modele_en_joblib(nom: str, r: dict) -> bytes:
    """Sauvegarde le modèle et tout ce qu'il faut pour le réutiliser.

    Relecture : ``paquet = joblib.load("modele.joblib")`` puis
    ``paquet["modele"].predict(df[paquet["variables"]])``.
    """
    paquet = {"modele": r["modele"], "variables": r["variables"], "cible": r["cible"], "classes": r.get("classes"),
              "encodeur": r.get("encodeur"), "tache": r["tache"], "fiche": fiche(nom, r)}
    tampon = io.BytesIO()
    joblib.dump(paquet, tampon)
    return tampon.getvalue()


# Rendu des images : plotly passe par kaleido, qui pilote Google Chrome. Chrome est lancé une seule fois puis gardé
# ouvert (une image prend alors une fraction de seconde au lieu de plusieurs secondes). Ce Chrome partagé ne traite
# qu'une demande à la fois : le verrou les met en file.
_verrou_image = threading.Lock()
_images: bool | None = None   # None : pas encore essayé


def _png(fig: go.Figure) -> bytes:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fig.to_image(format="png", width=fig.layout.width or 1000, height=fig.layout.height or 600, scale=2)


def _demarrer_rendu() -> bool:
    try:
        import kaleido
    except ImportError:
        return False
    reussi = []

    def essai():
        kaleido.start_sync_server(silence_warnings=True)
        reussi.append(len(_png(go.Figure())) > 0)

    # Sans Chrome, kaleido peut attendre indéfiniment : l'essai se fait dans un thread, avec une limite de temps.
    fil = threading.Thread(target=essai, daemon=True)
    fil.start()
    fil.join(60)
    return bool(reussi and reussi[0])


def images_disponibles() -> bool:
    """Vrai si les figures peuvent être enregistrées en PNG (paquet kaleido et Google Chrome présents).
    Le premier appel démarre Chrome (quelques secondes) ; les suivants répondent tout de suite."""
    global _images
    with _verrou_image:
        if _images is None:
            _images = _demarrer_rendu()
    return _images


def figure_en_png(fig) -> bytes:
    """Image PNG de la figure, sur fond blanc, en haute résolution. Appeler ``images_disponibles()`` avant."""
    fig = go.Figure(fig).update_layout(template="plotly_white")
    with _verrou_image:
        return _png(fig)


def figure_en_html(fig, plotlyjs: str | bool = True) -> bytes:
    """Page HTML de la figure. Par défaut plotly.js est intégré : le fichier s'ouvre seul, sans Internet.
    Avec un chemin (ex. "../plotly.min.js"), la page charge plotly.js depuis ce fichier voisin."""
    fig = go.Figure(fig).update_layout(template="plotly_white")  # fichier exporté : toujours sur fond blanc
    return fig.to_html(include_plotlyjs=plotlyjs, full_html=True).encode("utf-8")


def rapport_markdown(resultats: dict, nom_dataset: str, historique: list[str]) -> str:
    """Compte rendu texte de la session : données, préparation, modèles, métriques."""
    lignes = [f"# Rapport d'analyse — {nom_dataset or 'jeu de données'}", "",
              f"Généré le {datetime.now():%d/%m/%Y à %H:%M}.", "", "## Préparation appliquée", ""]
    lignes += [f"{i}. {etape}" for i, etape in enumerate(historique, 1)] or ["Aucune transformation."]
    lignes += ["", "## Modèles entraînés", ""]
    for nom, r in resultats.items():
        lignes += [f"### {nom}", "",
                   f"- Tâche : {r['tache']} — algorithme : {r['algorithme']}",
                   f"- Cible : {r['cible'] or '—'} ; variables ({len(r['variables'])}) : {', '.join(r['variables'])}",
                   *([f"- Variables choisies automatiquement : {r['selection']['explication']}"] if r.get("selection") else []),
                   *([f"- Nombre de groupes choisi automatiquement : {r['choix_k']['k']} (silhouette la plus élevée)"]
                     if r.get("choix_k") else []),
                   f"- Hyperparamètres : {json.dumps(fiche(nom, r)['hyperparametres'], ensure_ascii=False)}",
                   f"- Lignes : {r['n_train']} en entraînement, {r['n_test']} en test ; durée {r['duree']:.3f} s", "",
                   "| Métrique | Test |" + (" Validation croisée |" if r.get("cv") else ""),
                   "|---|---|" + ("---|" if r.get("cv") else "")]
        for cle, valeur in r["metriques"].items():
            ligne = f"| {cle} | {valeur:.4f} |"
            if r.get("cv"):
                cv = r["cv"]
                ligne += f" {cv['moyennes'][cle]:.4f} ± {cv['ecarts'][cle]:.4f} |" if cle in cv["moyennes"] else " — |"
            lignes.append(ligne)
        lignes.append("")
    return "\n".join(lignes)


def archive_complete(resultats: dict, df: pd.DataFrame, nom_dataset: str, historique: list[str], figures_par_modele: dict,
                     en_image: bool | None = None) -> bytes:
    """Archive ZIP : données préparées, comparatif, puis un dossier par modèle.

    Les figures sont des images PNG ; si l'export en image n'est pas possible (``en_image`` faux, ou par défaut
    ``images_disponibles()`` faux), ce sont des pages HTML qui partagent une seule copie de plotly.js."""
    if en_image is None:
        en_image = images_disponibles()
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("donnees_preparees.csv", en_csv(df))
        if not en_image:
            archive.writestr("plotly.min.js", get_plotlyjs())  # une seule copie, partagée par toutes les figures
        archive.writestr("rapport.md", rapport_markdown(resultats, nom_dataset, historique))
        if resultats:
            archive.writestr("comparaison_modeles.csv", en_csv(evaluation.tableau_comparatif(resultats)))
        dossiers = set()
        for nom, r in resultats.items():
            dossier, n = f"modeles/{nom_fichier(nom)}", 2
            while dossier in dossiers:  # « KNN » et « knn » donneraient le même dossier
                dossier, n = f"modeles/{nom_fichier(nom)}_{n}", n + 1
            dossiers.add(dossier)
            archive.writestr(f"{dossier}/modele.joblib", modele_en_joblib(nom, r))
            archive.writestr(f"{dossier}/fiche.json", json.dumps(fiche(nom, r), ensure_ascii=False, indent=2))
            archive.writestr(f"{dossier}/predictions.csv", en_csv(predictions(r)))
            for titre, fig in figures_par_modele.get(nom, {}).items():
                if en_image:
                    archive.writestr(f"{dossier}/figures/{nom_fichier(titre)}.png", figure_en_png(fig))
                else:
                    archive.writestr(f"{dossier}/figures/{nom_fichier(titre)}.html", figure_en_html(fig, "../../../plotly.min.js"))
    return tampon.getvalue()
