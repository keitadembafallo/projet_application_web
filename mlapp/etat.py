"""Gestion de l'état de la session Streamlit (jeu de données courant, historique, modèles)."""

from __future__ import annotations

import streamlit as st

from . import pretraitement, types_variables

PROFONDEUR_ANNULATION = 10


def initialiser() -> None:
    valeurs = {"df": None, "df_origine": None, "nom_dataset": "", "historique": [], "pile": [],
               "resultats": {}, "types": {}, "cible": None, "tache_suggeree": None, "version": 0, "dernier_modele": None,
               "recherche": None}
    for cle, valeur in valeurs.items():
        st.session_state.setdefault(cle, valeur)


def definir_dataset(df, nom: str, cible: str | None = None, tache: str | None = None) -> None:
    """Remplace le jeu de données courant et repart de zéro : historique, modèles et résultats de l'ancien
    jeu sont effacés, pour qu'on ne les confonde pas avec ceux du nouveau."""
    s = st.session_state
    s.df, s.df_origine, s.nom_dataset = df, df.copy(), nom
    s.historique, s.pile = [], []
    s.tache_suggeree = tache
    s.types = types_variables.detecter_types(df)
    s.cible = cible if cible in df.columns else None
    s.resultats, s.dernier_modele, s.recherche = {}, None, None
    for cle_calcul in ("coude", "archive"):  # calculs faits sur l'ancien jeu
        s.pop(cle_calcul, None)
    s.version += 1  # invalide les widgets liés à l'ancien jeu de données


def nombre_modeles() -> int:
    return len(st.session_state.get("resultats") or {})


def _type_garde(colonne) -> str | None:
    """Type choisi pour une colonne, s'il convient encore à ses valeurs : après « Annuler », une colonne
    convertie en nombre peut redevenir du texte, et « Nombre » ne lui convient plus."""
    s = st.session_state
    type_variable = s.types.get(colonne)
    if type_variable == types_variables.NOMBRE and not types_variables.est_numerique(s.df[colonne]):
        return None
    return type_variable


def _synchroniser_types() -> None:
    """Détecte le type des colonnes nouvelles, oublie les disparues, garde les choix de l'utilisateur."""
    s = st.session_state
    s.types = {c: _type_garde(c) or types_variables.detecter_type(s.df[c]) for c in s.df.columns}
    if s.cible not in s.df.columns:
        s.cible = None


def appliquer(nouveau_df, message: str) -> None:
    """Enregistre une transformation (avec possibilité d'annulation)."""
    s = st.session_state
    s.pile = (s.pile + [s.df])[-PROFONDEUR_ANNULATION:]
    s.df = nouveau_df
    s.historique = s.historique + [message]
    _synchroniser_types()
    s.version += 1


def annuler() -> bool:
    s = st.session_state
    if not s.pile:
        return False
    s.df = s.pile[-1]
    s.pile, s.historique = s.pile[:-1], s.historique[:-1]
    _synchroniser_types()
    s.version += 1
    return True


def reinitialiser() -> None:
    s = st.session_state
    s.df, s.historique, s.pile = s.df_origine.copy(), [], []
    _synchroniser_types()
    s.version += 1


def donnees_pretes() -> bool:
    """Vrai quand il ne reste aucune correction indispensable (résultat gardé tant que rien ne change)."""
    s = st.session_state
    if s.df is None:
        return False
    cle_diagnostic = (s.version, s.cible, tuple(s.types.items()))
    if s.get("_pretes", (None,))[0] != cle_diagnostic:
        try:
            pretes = not pretraitement.indispensables(pretraitement.diagnostiquer(s.df, s.types, s.cible))
        except Exception:  # un diagnostic impossible ne doit pas bloquer la barre latérale
            pretes = False
        s["_pretes"] = (cle_diagnostic, pretes)
    return s["_pretes"][1]


def progression() -> list[tuple[str, bool]]:
    """Étapes du parcours et leur état, pour la barre latérale."""
    s = st.session_state
    modele = s.df is not None and bool(s.resultats)
    return [("Données chargées", s.df is not None), ("Données prêtes", donnees_pretes()),
            ("Au moins un modèle entraîné", modele)]


def exiger_donnees():
    """Arrête la page avec un message clair si aucun jeu de données n'est chargé."""
    if st.session_state.get("df") is None:
        st.info("Aucun jeu de données chargé. Commencez par la page **Données**.")
        st.page_link("vues/donnees.py", label="Aller à la page Données", icon=":material/database:")
        st.stop()
    return st.session_state.df


def cle(nom: str) -> str:
    """Clé de widget liée à la version du jeu de données."""
    return f"{nom}_{st.session_state.version}"


def annoncer(message: str) -> None:
    """Message affiché en notification au prochain rafraîchissement de la page."""
    st.session_state["_annonce"] = message


def afficher_annonce() -> None:
    message = st.session_state.pop("_annonce", None)
    if message:
        st.toast(message, icon=":material/check_circle:")
