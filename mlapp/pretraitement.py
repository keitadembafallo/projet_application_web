"""Nettoyage et transformation des données.

Chaque fonction reçoit un DataFrame et renvoie ``(nouveau_df, message)`` : le
message décrit l'opération et alimente l'historique affiché dans l'interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def supprimer_colonnes(df, colonnes):
    return df.drop(columns=colonnes), f"Suppression de {len(colonnes)} colonne(s) : {', '.join(colonnes)}"


def supprimer_doublons(df):
    resultat = df.drop_duplicates().reset_index(drop=True)
    return resultat, f"Suppression de {len(df) - len(resultat)} ligne(s) en double"


def traiter_manquantes(df, colonnes, strategie, constante=None):
    """Stratégies : supprimer_lignes, moyenne, mediane, mode, constante."""
    df = df.copy()
    n_avant = int(df[colonnes].isna().sum().sum())
    if strategie == "supprimer_lignes":
        resultat = df.dropna(subset=colonnes).reset_index(drop=True)
        return resultat, f"Valeurs manquantes : {len(df) - len(resultat)} ligne(s) supprimée(s)"
    for colonne in colonnes:
        if not df[colonne].isna().any():
            continue
        numerique = pd.api.types.is_numeric_dtype(df[colonne]) and not pd.api.types.is_bool_dtype(df[colonne])
        if strategie in ("moyenne", "mediane") and not numerique:
            valeur = df[colonne].mode(dropna=True).iloc[0]  # repli logique pour du texte
        elif strategie == "moyenne":
            valeur = df[colonne].mean()
        elif strategie == "mediane":
            valeur = df[colonne].median()
        elif strategie == "mode":
            valeur = df[colonne].mode(dropna=True).iloc[0]
        elif strategie == "constante":
            valeur = pd.to_numeric(constante, errors="coerce") if numerique else str(constante)
            if numerique and pd.isna(valeur):
                raise ValueError(f"« {constante} » n'est pas un nombre (colonne {colonne}).")
        else:
            raise ValueError(f"Stratégie inconnue : {strategie}")
        df[colonne] = df[colonne].fillna(valeur)
    return df, f"Valeurs manquantes : {n_avant} valeur(s) remplacée(s) par « {strategie} » dans {len(colonnes)} colonne(s)"


def masque_aberrantes(serie: pd.Series, methode="iqr", seuil=1.5):
    """Renvoie (masque booléen, borne basse, borne haute)."""
    if methode == "iqr":
        q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
        bas, haut = q1 - seuil * (q3 - q1), q3 + seuil * (q3 - q1)
    elif methode == "zscore":
        bas, haut = serie.mean() - seuil * serie.std(), serie.mean() + seuil * serie.std()
    else:
        raise ValueError(f"Méthode inconnue : {methode}")
    return (serie < bas) | (serie > haut), bas, haut


def compter_aberrantes(df, methode="iqr", seuil=1.5) -> pd.DataFrame:
    lignes = []
    for colonne in df.select_dtypes(include="number").columns:
        masque, bas, haut = masque_aberrantes(df[colonne].dropna(), methode, seuil)
        lignes.append({"Colonne": colonne, "Valeurs aberrantes": int(masque.sum()), "Borne basse": bas, "Borne haute": haut})
    return pd.DataFrame(lignes)


def traiter_aberrantes(df, colonnes, methode="iqr", seuil=1.5, action="plafonner"):
    """Action : « supprimer » les lignes ou « plafonner » les valeurs aux bornes."""
    df = df.copy()
    total = 0
    a_supprimer = pd.Series(False, index=df.index)
    for colonne in colonnes:
        masque, bas, haut = masque_aberrantes(df[colonne], methode, seuil)
        masque = masque.fillna(False)
        total += int(masque.sum())
        if action == "plafonner":
            df[colonne] = df[colonne].clip(lower=bas, upper=haut)
        else:
            a_supprimer |= masque
    if action == "supprimer":
        df = df[~a_supprimer].reset_index(drop=True)
    return df, f"Valeurs aberrantes ({methode}, seuil {seuil}) : {total} valeur(s) traitée(s) par « {action} »"


def encoder(df, colonnes, methode="onehot"):
    """Transforme des catégories en nombres (one-hot ou codes entiers)."""
    df = df.copy()
    if methode == "onehot":
        df = pd.get_dummies(df, columns=colonnes, dtype=int)
    elif methode == "etiquettes":
        for colonne in colonnes:
            categories = sorted(df[colonne].dropna().astype(str).unique())
            correspondance = {c: i for i, c in enumerate(categories)}
            df[colonne] = df[colonne].map(lambda v: correspondance.get(str(v), np.nan) if pd.notna(v) else np.nan)
    else:
        raise ValueError(f"Méthode inconnue : {methode}")
    return df, f"Encodage « {methode} » de {len(colonnes)} colonne(s) : {', '.join(colonnes)}"


def normaliser(df, colonnes, methode="standard"):
    """standard : (x-μ)/σ ; minmax : vers [0, 1] ; robuste : (x-médiane)/IQR."""
    df = df.copy()
    for colonne in colonnes:
        x = df[colonne].astype(float)
        if methode == "standard":
            centre, echelle = x.mean(), x.std(ddof=0)
        elif methode == "minmax":
            centre, echelle = x.min(), x.max() - x.min()
        elif methode == "robuste":
            centre, echelle = x.median(), x.quantile(0.75) - x.quantile(0.25)
        else:
            raise ValueError(f"Méthode inconnue : {methode}")
        df[colonne] = (x - centre) / (echelle if echelle else 1.0)
    return df, f"Normalisation « {methode} » de {len(colonnes)} colonne(s)"


def convertir_type(df, colonne, type_cible):
    df = df.copy()
    if type_cible == "nombre":
        df[colonne] = pd.to_numeric(df[colonne], errors="coerce")
    elif type_cible == "texte":
        df[colonne] = df[colonne].astype("string").astype(object).where(df[colonne].notna(), np.nan)
    else:
        raise ValueError(f"Type inconnu : {type_cible}")
    return df, f"Conversion de « {colonne} » en {type_cible}"
