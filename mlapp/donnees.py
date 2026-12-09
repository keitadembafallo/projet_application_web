"""Création, importation et extraction des jeux de données."""

from __future__ import annotations

import csv
import io
import re
import warnings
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

EXTENSIONS = ["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "json"]
EXCEL = ("xlsx", "xlsm", "xls")


class ErreurDonnees(ValueError):
    """Erreur à afficher telle quelle à l'utilisateur : son message est en français et compréhensible."""


def texte_erreur(erreur: Exception, generique: str) -> str:
    """Message à montrer pour une erreur : celui d'une ErreurDonnees, sinon ``generique``.

    Le texte d'une erreur de scikit-learn ou de pandas (en anglais, technique) n'est jamais montré.
    """
    return str(erreur) if isinstance(erreur, ErreurDonnees) else generique


def en_nombres(serie: pd.Series) -> pd.Series:
    """Convertit une colonne en nombres : « 1,5 » (virgule décimale) devient 1.5 ; une valeur qui n'est pas
    un nombre, ou infinie, devient manquante."""
    nombres = pd.to_numeric(serie, errors="coerce")
    reste = nombres.isna() & serie.notna()
    if reste.any():
        nombres = nombres.astype(float)
        nombres[reste] = pd.to_numeric(serie[reste].astype(str).str.strip().str.replace(",", ".", regex=False),
                                       errors="coerce")
    return nombres.replace([np.inf, -np.inf], np.nan)


def _nettoyer_colonne(serie: pd.Series) -> pd.Series:
    """Ramène une colonne à un nombre, un oui/non ou du texte, seules formes que l'application traite."""
    if pd.api.types.is_bool_dtype(serie):
        return serie
    if pd.api.types.is_numeric_dtype(serie):
        return serie.replace([np.inf, -np.inf], np.nan)  # une valeur infinie est traitée comme manquante
    if pd.api.types.is_datetime64_any_dtype(serie) or pd.api.types.is_timedelta64_dtype(serie):
        return serie.astype(str).where(serie.notna())  # une date devient du texte
    if not pd.api.types.is_object_dtype(serie):
        return serie
    serie = serie.map(lambda v: str(v) if isinstance(v, (dict, list, tuple, set)) else v)  # JSON imbriqué
    valeurs = serie.dropna()
    if not valeurs.empty and valeurs.map(lambda v: isinstance(v, str)).all():
        nombres = en_nombres(serie)
        if nombres.notna().sum() == len(valeurs):  # que des nombres écrits en texte, par exemple « 1,5 »
            return nombres
    return serie


def valider(df: pd.DataFrame) -> pd.DataFrame:
    """Contrôle minimal d'un tableau avant de l'accepter dans l'application."""
    if df is None or df.empty or df.shape[1] == 0:
        raise ErreurDonnees("Le jeu de données est vide.")
    df = df.copy()
    noms = [str(c).strip() for c in df.columns]
    # Une colonne sans nom (« Unnamed: 0 » pour pandas) reçoit un nom lisible.
    df.columns = [f"colonne_{i + 1}" if not nom or re.fullmatch(r"Unnamed: \d+", nom) else nom for i, nom in enumerate(noms)]
    if len(set(df.columns)) != len(df.columns):
        raise ErreurDonnees("Le fichier contient des colonnes portant le même nom.")
    for colonne in df.columns:
        df[colonne] = _nettoyer_colonne(df[colonne])
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    if df.empty:
        raise ErreurDonnees("Le jeu de données ne contient que des valeurs vides.")
    return df


def _separateur(texte: str) -> str:
    """Devine le séparateur parmi « , », « ; », tabulation et « | ».

    Si les lignes ne sont pas régulières, on garde le plus fréquent dans la ligne d'en-tête (« , » s'il n'y en a
    aucun : une seule colonne).
    """
    lignes = texte.splitlines()
    try:
        return csv.Sniffer().sniff("\n".join(lignes[:50]), delimiters=",;\t|").delimiter
    except csv.Error:
        entete = lignes[0] if lignes else ""
        return max(",;\t|", key=entete.count) if any(c in entete for c in ";\t|") else ","


def feuilles_excel(nom: str, contenu: bytes) -> list[str]:
    """Noms des feuilles d'un classeur Excel (liste vide si ce n'est pas un classeur lisible)."""
    if nom.rsplit(".", 1)[-1].lower() not in EXCEL or not contenu:
        return []
    try:
        with pd.ExcelFile(io.BytesIO(contenu)) as classeur:
            return [str(f) for f in classeur.sheet_names]
    except Exception:  # l'erreur sera expliquée par lire_fichier
        return []


def lire_fichier(nom: str, contenu: bytes, separateur: str | None = None, feuille: str | int = 0) -> pd.DataFrame:
    """Lit un fichier CSV, TSV, TXT, Excel (.xlsx, .xlsm, .xls) ou JSON envoyé par l'utilisateur.

    ``feuille`` : feuille à lire dans un classeur Excel (la première par défaut).
    """
    extension = nom.rsplit(".", 1)[-1].lower() if "." in nom else ""
    if extension not in EXTENSIONS:
        raise ErreurDonnees(f"Format « .{extension} » non pris en charge ({', '.join(EXTENSIONS)}).")
    if not contenu:
        raise ErreurDonnees("Le fichier est vide.")
    try:
        if extension in EXCEL:
            df = pd.read_excel(io.BytesIO(contenu), sheet_name=feuille)
        elif extension == "json":
            df = pd.read_json(io.BytesIO(contenu))
        else:
            # UTF-8, sinon Windows-1252 (CSV enregistré par Excel en français, avec « € »), sinon Latin-1.
            for encodage in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    texte = contenu.decode(encodage)
                    break
                except UnicodeDecodeError:
                    continue
            sep = separateur or ("\t" if extension == "tsv" else _separateur(texte))
            with warnings.catch_warnings():
                # Une ligne trop longue ne doit être ni tronquée ni lue comme un index : on la refuse.
                warnings.simplefilter("error", pd.errors.ParserWarning)
                df = pd.read_csv(io.StringIO(texte), sep=sep, engine="python", index_col=False)
    except (pd.errors.ParserError, pd.errors.ParserWarning) as erreur:
        raise ErreurDonnees("Lecture impossible : les lignes du fichier n'ont pas toutes le même nombre de valeurs. "
                            "Vérifiez le fichier, ou choisissez le séparateur.") from erreur
    except Exception as erreur:  # fichier corrompu, mauvais format...
        if isinstance(erreur, ImportError):  # bibliothèque de lecture Excel absente de l'installation
            raise ErreurDonnees("Lecture impossible : il manque la bibliothèque de lecture des fichiers Excel. "
                                "Lancez « pip install -r requirements.txt », ou enregistrez le fichier en CSV.") from erreur
        raise ErreurDonnees(f"Lecture impossible : le fichier est abîmé ou n'est pas au format « .{extension} ».") from erreur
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
        raise ErreurDonnees("Extraction OpenML impossible : jeu introuvable, ou pas de connexion à Internet.") from erreur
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
        code = f" (erreur {erreur.code})" if hasattr(erreur, "code") else ""
        raise ErreurDonnees(f"Téléchargement impossible{code} : vérifiez l'adresse, qui doit mener directement à un "
                            "fichier, et votre connexion à Internet.") from erreur
    nom = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
    if "." not in nom or nom.rsplit(".", 1)[-1].lower() not in EXTENSIONS:
        nom += ".csv"
    return lire_fichier(nom, contenu)


def generer_synthetique(forme: str, n_lignes: int, n_variables: int, n_groupes: int, bruit: float, graine: int) -> pd.DataFrame:
    """Crée un jeu de données artificiel pour tester un algorithme."""
    from sklearn import datasets

    if forme == "Classification":
        # Chaque classe occupe un coin d'un hypercube : n variables utiles donnent au plus 2ⁿ classes.
        utiles = min(n_variables, max(2, n_variables // 2, int(np.ceil(np.log2(n_groupes)))))
        if 2 ** utiles < n_groupes:
            raise ErreurDonnees(f"Avec {n_variables} variables, on peut créer au plus {2 ** utiles} classes : "
                                "ajoutez des variables ou réduisez le nombre de classes.")
        X, y = datasets.make_classification(
            n_samples=n_lignes, n_features=n_variables, n_informative=utiles,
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
