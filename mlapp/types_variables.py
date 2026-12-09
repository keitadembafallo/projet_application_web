"""Type de chaque variable, sur le modèle des niveaux de mesure de SPSS.

Le type décide de ce que l'application propose ensuite (nettoyage, encodage,
algorithmes) : l'utilisateur ne voit jamais un choix inadapté.
"""

from __future__ import annotations

import pandas as pd

NOMBRE, CATEGORIE, CATEGORIE_ORDONNEE, IDENTIFIANT = "nombre", "categorie", "categorie_ordonnee", "identifiant"

LIBELLES = {
    NOMBRE: "Nombre",
    CATEGORIE: "Catégorie",
    CATEGORIE_ORDONNEE: "Catégorie ordonnée",
    IDENTIFIANT: "Identifiant (ignoré)",
}

AIDE = (
    "**Nombre** : une quantité mesurable (âge, prix…). "
    "**Catégorie** : des groupes sans ordre (sexe, ville…). "
    "**Catégorie ordonnée** : des groupes avec un ordre (petit < moyen < grand) ; l'ordre retenu est l'ordre "
    "numérique, ou alphabétique pour du texte. "
    "**Identifiant** : un numéro de ligne (1, 2, 3…) ou un nom unique par ligne, ignoré car il n'aide pas à prédire."
)


def est_texte(serie: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie) \
        or isinstance(serie.dtype, pd.CategoricalDtype)


def est_numerique(serie: pd.Series) -> bool:
    """Nombre au sens strict (les booléens n'en sont pas)."""
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def detecter_type(serie: pd.Series) -> str:
    """Devine le type d'une colonne ; la première règle qui correspond l'emporte."""
    valeurs = serie.dropna()
    if valeurs.empty:
        return CATEGORIE
    entiere = pd.api.types.is_integer_dtype(serie) and not pd.api.types.is_bool_dtype(serie)
    if len(valeurs) > 20 and valeurs.nunique() == len(valeurs):
        # Texte tout différent (un nom), ou entiers qui se suivent de 1 en 1 une fois triés (un numéro de ligne) ;
        # des entiers tout différents mais espacés (une population, un prix) restent des nombres.
        if est_texte(serie) or (entiere and (valeurs.sort_values().diff().dropna() == 1).all()):
            return IDENTIFIANT
    if pd.api.types.is_bool_dtype(serie) or est_texte(serie):
        return CATEGORIE
    if est_numerique(serie) and valeurs.nunique() <= 5 and (valeurs == valeurs.round()).all():
        return CATEGORIE
    return NOMBRE if est_numerique(serie) else CATEGORIE  # autre forme (date…) : jamais un nombre


def detecter_types(df: pd.DataFrame) -> dict:
    return {colonne: detecter_type(df[colonne]) for colonne in df.columns}
