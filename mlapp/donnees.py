"""Création, importation et extraction des jeux de données."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_DATASETS = RACINE / "datasets"

# Jeux d'exemple livrés avec l'application (voir datasets/README.md).
EXEMPLES = {
    "Iris (classification, propre)": {
        "fichier": "clean/iris.csv", "tache": "Classification", "cible": "target",
        "description": "150 fleurs, 4 mesures, 3 espèces. Idéal pour débuter en classification.",
    },
    "Wine (classification / clustering, propre)": {
        "fichier": "clean/wine.csv", "tache": "Classification", "cible": "target",
        "description": "178 vins, 13 mesures chimiques, 3 cépages.",
    },
    "Diabetes (régression, propre)": {
        "fichier": "clean/diabetes.csv", "tache": "Régression", "cible": "target",
        "description": "442 patients, 10 variables, progression de la maladie à un an.",
    },
    "California Housing (régression, propre)": {
        "fichier": "clean/california_housing.csv", "tache": "Régression", "cible": "median_house_value",
        "description": "20 640 quartiers californiens, prix médian des logements.",
    },
    "Iris perturbé (à nettoyer)": {
        "fichier": "raw/iris_dirty.csv", "tache": "Classification", "cible": "target",
        "description": "Iris avec valeurs manquantes, doublons et valeurs aberrantes.",
    },
    "Titanic (à nettoyer)": {
        "fichier": "raw/titanic.csv", "tache": "Classification", "cible": "survived",
        "description": "891 passagers, variables catégorielles et valeurs manquantes.",
    },
}

JEUX_SKLEARN = {
    "Iris": "load_iris",
    "Wine": "load_wine",
    "Breast Cancer Wisconsin": "load_breast_cancer",
    "Diabetes": "load_diabetes",
    "Digits (chiffres manuscrits 8×8)": "load_digits",
}

EXTENSIONS = ["csv", "tsv", "txt", "xlsx", "xls", "json"]


class ErreurDonnees(ValueError):
    """Erreur de données à afficher telle quelle à l'utilisateur."""


def valider(df: pd.DataFrame) -> pd.DataFrame:
    """Contrôle minimal d'un tableau avant de l'accepter dans l'application."""
    if df is None or df.empty or df.shape[1] == 0:
        raise ErreurDonnees("Le jeu de données est vide.")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ErreurDonnees("Le fichier contient des colonnes portant le même nom.")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    if df.empty:
        raise ErreurDonnees("Le jeu de données ne contient que des valeurs vides.")
    return df


def lire_fichier(nom: str, contenu: bytes, separateur: str | None = None) -> pd.DataFrame:
    """Lit un fichier CSV, TSV, TXT, Excel ou JSON envoyé par l'utilisateur."""
    extension = nom.rsplit(".", 1)[-1].lower() if "." in nom else ""
    if extension not in EXTENSIONS:
        raise ErreurDonnees(f"Format « .{extension} » non pris en charge ({', '.join(EXTENSIONS)}).")
    if not contenu:
        raise ErreurDonnees("Le fichier est vide.")
    try:
        if extension in ("xlsx", "xls"):
            df = pd.read_excel(io.BytesIO(contenu))
        elif extension == "json":
            df = pd.read_json(io.BytesIO(contenu))
        else:
            df = None
            for encodage in ("utf-8-sig", "latin-1"):
                try:
                    texte = contenu.decode(encodage)
                except UnicodeDecodeError:
                    continue
                sep = separateur or ("\t" if extension == "tsv" else None)
                # sep=None : pandas détecte automatiquement « , », « ; » ou tabulation.
                df = pd.read_csv(io.StringIO(texte), sep=sep, engine="python")
                break
            if df is None:
                raise ErreurDonnees("Encodage du fichier non reconnu (UTF-8 ou Latin-1 attendus).")
    except ErreurDonnees:
        raise
    except Exception as erreur:  # fichier corrompu, mauvais format...
        raise ErreurDonnees(f"Lecture impossible : {erreur}") from erreur
    return valider(df)


def charger_exemple(nom: str) -> pd.DataFrame:
    chemin = DOSSIER_DATASETS / EXEMPLES[nom]["fichier"]
    if not chemin.exists():
        raise ErreurDonnees(f"Fichier d'exemple introuvable : {chemin}. Lancez scripts/generate_datasets.py.")
    return valider(pd.read_csv(chemin))


def charger_sklearn(nom: str) -> pd.DataFrame:
    """Extrait un jeu de données de la bibliothèque scikit-learn."""
    from sklearn import datasets

    jeu = getattr(datasets, JEUX_SKLEARN[nom])(as_frame=True)
    return valider(jeu.frame)


def charger_openml(identifiant: str) -> pd.DataFrame:
    """Extrait un jeu de données de la plateforme OpenML (nom ou identifiant numérique)."""
    from sklearn.datasets import fetch_openml

    identifiant = identifiant.strip()
    if not identifiant:
        raise ErreurDonnees("Indiquez un nom ou un identifiant OpenML.")
    try:
        if identifiant.isdigit():
            jeu = fetch_openml(data_id=int(identifiant), as_frame=True, parser="auto")
        else:
            jeu = fetch_openml(name=identifiant, as_frame=True, parser="auto")
    except Exception as erreur:
        raise ErreurDonnees(f"Extraction OpenML impossible : {erreur}") from erreur
    return valider(jeu.frame)


def charger_url(url: str) -> pd.DataFrame:
    """Télécharge un fichier de données public (GitHub, Kaggle, UCI, data.gouv...)."""
    from urllib.request import Request, urlopen

    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ErreurDonnees("L'adresse doit commencer par http:// ou https://.")
    # Un lien GitHub « blob » est converti vers le fichier brut.
    if "github.com" in url and "/blob/" in url:
        url = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
    try:
        with urlopen(Request(url, headers={"User-Agent": "mlapp/1.0"}), timeout=30) as reponse:
            contenu = reponse.read(50 * 1024 * 1024)
    except Exception as erreur:
        raise ErreurDonnees(f"Téléchargement impossible : {erreur}") from erreur
    nom = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
    if "." not in nom or nom.rsplit(".", 1)[-1].lower() not in EXTENSIONS:
        nom += ".csv"
    return lire_fichier(nom, contenu)


def generer_synthetique(forme: str, n_lignes: int, n_variables: int, n_groupes: int, bruit: float, graine: int) -> pd.DataFrame:
    """Crée un jeu de données artificiel pour tester un algorithme."""
    from sklearn import datasets

    if forme == "Classification":
        X, y = datasets.make_classification(
            n_samples=n_lignes, n_features=n_variables, n_informative=max(2, n_variables // 2),
            n_redundant=0, n_classes=n_groupes, n_clusters_per_class=1,
            flip_y=min(bruit, 0.5), random_state=graine,
        )
    elif forme == "Régression":
        X, y = datasets.make_regression(n_samples=n_lignes, n_features=n_variables, noise=bruit * 100, random_state=graine)
    elif forme == "Groupes (clustering)":
        X, y = datasets.make_blobs(n_samples=n_lignes, n_features=n_variables, centers=n_groupes, cluster_std=1 + bruit * 3, random_state=graine)
    elif forme == "Deux lunes (non linéaire)":
        X, y = datasets.make_moons(n_samples=n_lignes, noise=bruit, random_state=graine)
    else:
        raise ErreurDonnees(f"Forme inconnue : {forme}")
    df = pd.DataFrame(np.round(X, 4), columns=[f"x{i + 1}" for i in range(X.shape[1])])
    df["cible"] = np.round(y, 4) if forme == "Régression" else y
    return df


def colonnes_numeriques(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def colonnes_categorielles(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude=["number", "datetime", "bool"]).columns.tolist()


def resume_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau descriptif : type, valeurs manquantes et valeurs distinctes par colonne."""
    return pd.DataFrame({
        "Colonne": df.columns,
        "Type": [str(t) for t in df.dtypes],
        "Manquantes": df.isna().sum().to_numpy(),
        "% manquantes": (df.isna().mean() * 100).round(1).to_numpy(),
        "Valeurs distinctes": df.nunique().to_numpy(),
        "Exemple": [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "" for c in df.columns],
    })
